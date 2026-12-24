//! A safe AArch64 interpreter: the semantic core for running ARM64 guest
//! code (for example Free Fire's `arm64-v8a` libraries) on an x86_64 host.
//!
//! This is deliberately an interpreter, not a JIT. It defines the exact
//! architectural state and instruction semantics that a later dynamic
//! translator must preserve, and it is useful on its own for bring-up,
//! syscall tracing and differential testing against translated blocks.
//!
//! # Covered subset
//!
//! - State: `x0..x30`, `sp`, `pc`, `NZCV`, `v0..v31` storage (`u128`),
//!   and `TPIDR_EL0` (thread-local storage pointer).
//! - `NOP`/`HINT`, `MOVZ`/`MOVN`/`MOVK`, `ADR`/`ADRP`.
//! - `ADD`/`SUB`/`ADDS`/`SUBS`/`CMP`/`CMN` (immediate and shifted register,
//!   32/64-bit), `AND`/`ORR`/`EOR`/`ANDS`/`TST` (shifted register and
//!   bitmask immediate).
//! - `MUL`/`MADD`/`MSUB`, `UDIV`/`SDIV`, variable shifts
//!   (`LSLV`/`LSRV`/`ASRV`/`RORV`), `UBFM`/`SBFM` bitfields (including the
//!   `LSL`/`LSR`/`ASR`/`UXT*`/`SXT*` aliases) and `EXTR`/`ROR`.
//! - Branches: `B`, `BL`, `BR`, `BLR`, `RET`, `B.cond`, `CBZ`/`CBNZ`,
//!   `TBZ`/`TBNZ`.
//! - Loads/stores: unsigned-immediate, unscaled, pre/post-index and
//!   register-offset forms at 8/16/32/64 bits, including sign-extending
//!   loads; `LDP`/`STP`/`LDPSW` (offset, pre- and post-index).
//! - `SVC` and `BRK` trap to the caller; `MRS`/`MSR` for `TPIDR_EL0` only.
//! - Scalar FP (S/D): `FMOV` (register, GPR<->FP, immediate, top-half),
//!   `FADD`/`FSUB`/`FMUL`/`FDIV`/`FMAX`/`FMIN`/`FMAXNM`/`FMINNM`/`FNMUL`,
//!   `FABS`/`FNEG`/`FSQRT`, `FCMP`/`FCMPE` (register and zero), `FCVT`
//!   S<->D, `FCVTNS/PS/MS/ZS` and unsigned forms (saturating, NaN -> 0),
//!   `SCVTF`/`UCVTF`, `FMADD`/`FMSUB`/`FNMADD`/`FNMSUB` (fused), `FCSEL`.
//! - FP/SIMD loads/stores: B/H/S/D/Q unsigned-immediate, unscaled,
//!   pre/post-index and register-offset; `LDP`/`STP` S/D/Q pairs.
//! - Exclusives (`LDXR`/`STXR` and byte/half/pair forms, acquire/release
//!   variants), `LDAR`/`STLR`, LSE atomics (`CAS`/`CASP`, `SWP`,
//!   `LDADD`/`LDCLR`/`LDEOR`/`LDSET`/`LDSMAX`/`LDSMIN`/`LDUMAX`/`LDUMIN`
//!   and their `ST*` no-return forms), `DMB`/`DSB`/`ISB`/`CLREX`.
//!   Atomics use a single-threaded model: read-modify-write is indivisible
//!   because only one guest thread runs, and the exclusive monitor is one
//!   tagged address in the CPU state. Real guest threads will need host
//!   synchronization and per-thread monitors; ordering bits (acquire /
//!   release) are accepted and are no-ops in this model.
//! - Conditional select/compare: `CSEL`/`CSINC`/`CSINV`/`CSNEG`
//!   (including `CSET`/`CSETM` aliases), `CCMP`/`CCMN` (register and
//!   immediate). `CRC32B/H/W/X` and `CRC32CB/H/W/X`.
//! - NEON basics: `MOVI`/`MVNI`/`ORR`/`BIC` modified immediate (including
//!   MSL and the .2D byte-expansion form), integer `ADD`/`SUB` vector
//!   (8/16/32/64-bit lanes), logical three-same (`AND`/`BIC`/`ORR`/`ORN`/
//!   `EOR`/`BSL`/`BIT`/`BIF`), FP vector `FADD`/`FSUB`/`FMUL`/`FDIV`
//!   (.4S/.2S/.2D), `DUP` (GPR and element), `INS` (GPR and element),
//!   `UMOV`/`SMOV`, `EXT`, and `ZIP`/`UZP`/`TRN` permutes.
//!
//! # Not covered (explicit `Unsupported` outcome, never simulated)
//!
//! - Half-precision FP, FP rounding (`FRINT*`), most NEON (shifts by
//!   immediate, widening/narrowing, reductions, compares, conversions,
//!   load/store structure `LD1`/`ST1`...), and FP exception flags
//!   (`FPCR`/`FPSR` are not modelled; default round-to-nearest assumed).
//! - Cache maintenance, crypto, pointer authentication, SVE.
//! - Exception levels, MMU translation, interrupts. Guest memory is a flat
//!   set of mapped regions with R/W/X permissions.
//! - A JIT translator. That is a later milestone built on these semantics.
//!
//! Unaligned data accesses are permitted (as with `SCTLR_EL1.A` clear);
//! instruction fetch requires a 4-byte-aligned `pc` in an executable region.

#![forbid(unsafe_code)]

use std::fmt;

/// Sentinel return address: branching to it halts execution cleanly. The
/// runtime can place it in `x30` before entering guest code.
pub const HALT_ADDRESS: u64 = u64::MAX;

/// Condition flags.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Nzcv {
    pub n: bool,
    pub z: bool,
    pub c: bool,
    pub v: bool,
}

impl Nzcv {
    /// Pack as the architectural `NZCV` bits 31..28.
    #[must_use]
    pub fn bits(self) -> u32 {
        (u32::from(self.n) << 31)
            | (u32::from(self.z) << 30)
            | (u32::from(self.c) << 29)
            | (u32::from(self.v) << 28)
    }
}

/// Architectural CPU state.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Cpu {
    /// General-purpose registers `x0..x30`. Register 31 is context
    /// dependent (`sp` or the zero register) and is not stored here.
    pub x: [u64; 31],
    pub sp: u64,
    pub pc: u64,
    pub nzcv: Nzcv,
    /// SIMD/FP registers as raw 128-bit storage.
    pub v: [u128; 32],
    /// `TPIDR_EL0`: userspace thread-local storage base.
    pub tpidr_el0: u64,
    /// Exclusive monitor: address tagged by the last `LDXR`-family load.
    /// Single-threaded model (see crate docs); `CLREX` and any `STXR`
    /// clear it.
    pub exclusive_monitor: Option<u64>,
    pub halted: bool,
}

impl Cpu {
    #[must_use]
    pub fn new(pc: u64, sp: u64) -> Self {
        Self {
            sp,
            pc,
            ..Self::default()
        }
    }

    /// Read a general register; index 31 reads as the zero register.
    #[must_use]
    pub fn reg(&self, index: u32) -> u64 {
        if index >= 31 {
            0
        } else {
            self.x[index as usize]
        }
    }

    /// Read a register where index 31 means `sp`.
    #[must_use]
    pub fn reg_or_sp(&self, index: u32) -> u64 {
        if index == 31 {
            self.sp
        } else {
            self.reg(index)
        }
    }

    /// Write a general register; writes to index 31 are discarded.
    /// 32-bit writes zero-extend, as the architecture requires.
    pub fn set_reg(&mut self, index: u32, value: u64, is_64: bool) {
        if index < 31 {
            self.x[index as usize] = if is_64 { value } else { value & 0xffff_ffff };
        }
    }

    /// Write a register where index 31 means `sp`.
    pub fn set_reg_or_sp(&mut self, index: u32, value: u64, is_64: bool) {
        if index == 31 {
            self.sp = if is_64 { value } else { value & 0xffff_ffff };
        } else {
            self.set_reg(index, value, is_64);
        }
    }
}

/// Memory access permissions for a mapped region.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Permissions(pub u8);

impl Permissions {
    pub const READ: Self = Self(0b001);
    pub const WRITE: Self = Self(0b010);
    pub const EXECUTE: Self = Self(0b100);
    pub const RW: Self = Self(0b011);
    pub const RX: Self = Self(0b101);
    pub const RWX: Self = Self(0b111);

    #[must_use]
    pub const fn contains(self, other: Self) -> bool {
        self.0 & other.0 == other.0
    }
}

impl std::ops::BitOr for Permissions {
    type Output = Self;
    fn bitor(self, rhs: Self) -> Self {
        Self(self.0 | rhs.0)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Access {
    Read,
    Write,
    Execute,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MemoryErrorKind {
    Unmapped,
    PermissionDenied,
    MisalignedFetch,
    Overflow,
    Overlap,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemoryError {
    pub address: u64,
    pub access: Access,
    pub kind: MemoryErrorKind,
}

impl fmt::Display for MemoryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "guest memory fault: {:?} on {:?} at {:#018x}",
            self.kind, self.access, self.address
        )
    }
}

impl std::error::Error for MemoryError {}

pub type MemoryResult<T> = Result<T, MemoryError>;

#[derive(Debug, Clone, PartialEq, Eq)]
struct Region {
    base: u64,
    data: Vec<u8>,
    permissions: Permissions,
}

impl Region {
    fn end(&self) -> u64 {
        self.base.saturating_add(self.data.len() as u64)
    }
    fn contains_range(&self, address: u64, len: u64) -> bool {
        address >= self.base
            && address
                .checked_add(len)
                .is_some_and(|end| end <= self.end())
    }
}

/// Flat guest memory: a set of non-overlapping mapped regions.
///
/// This is the interpreter's memory model. A JIT will need a faster
/// translation cache, but must preserve these permission semantics.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Memory {
    regions: Vec<Region>,
}

impl Memory {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Map a zero-filled region.
    pub fn map(&mut self, base: u64, size: usize, permissions: Permissions) -> MemoryResult<()> {
        self.map_bytes(base, vec![0; size], permissions)
    }

    /// Map a region initialised with `bytes` (for example an ELF segment).
    pub fn map_bytes(
        &mut self,
        base: u64,
        bytes: Vec<u8>,
        permissions: Permissions,
    ) -> MemoryResult<()> {
        let end = base.checked_add(bytes.len() as u64).ok_or(MemoryError {
            address: base,
            access: Access::Write,
            kind: MemoryErrorKind::Overflow,
        })?;
        for region in &self.regions {
            if base < region.end() && region.base < end {
                return Err(MemoryError {
                    address: base,
                    access: Access::Write,
                    kind: MemoryErrorKind::Overlap,
                });
            }
        }
        self.regions.push(Region {
            base,
            data: bytes,
            permissions,
        });
        self.regions.sort_by_key(|r| r.base);
        Ok(())
    }

    fn region_for(&self, address: u64, len: u64, access: Access) -> MemoryResult<&Region> {
        let needed = match access {
            Access::Read => Permissions::READ,
            Access::Write => Permissions::WRITE,
            Access::Execute => Permissions::EXECUTE,
        };
        for region in &self.regions {
            if region.contains_range(address, len) {
                if region.permissions.contains(needed) {
                    return Ok(region);
                }
                return Err(MemoryError {
                    address,
                    access,
                    kind: MemoryErrorKind::PermissionDenied,
                });
            }
        }
        Err(MemoryError {
            address,
            access,
            kind: MemoryErrorKind::Unmapped,
        })
    }

    fn region_for_mut(
        &mut self,
        address: u64,
        len: u64,
        access: Access,
    ) -> MemoryResult<&mut Region> {
        let needed = match access {
            Access::Read => Permissions::READ,
            Access::Write => Permissions::WRITE,
            Access::Execute => Permissions::EXECUTE,
        };
        for region in &mut self.regions {
            if region.contains_range(address, len) {
                if region.permissions.contains(needed) {
                    return Ok(region);
                }
                return Err(MemoryError {
                    address,
                    access,
                    kind: MemoryErrorKind::PermissionDenied,
                });
            }
        }
        Err(MemoryError {
            address,
            access,
            kind: MemoryErrorKind::Unmapped,
        })
    }

    pub fn read_bytes(&self, address: u64, out: &mut [u8]) -> MemoryResult<()> {
        let region = self.region_for(address, out.len() as u64, Access::Read)?;
        let start = (address - region.base) as usize;
        out.copy_from_slice(&region.data[start..start + out.len()]);
        Ok(())
    }

    pub fn write_bytes(&mut self, address: u64, bytes: &[u8]) -> MemoryResult<()> {
        let region = self.region_for_mut(address, bytes.len() as u64, Access::Write)?;
        let start = (address - region.base) as usize;
        region.data[start..start + bytes.len()].copy_from_slice(bytes);
        Ok(())
    }

    /// Read a little-endian integer of `size` bytes (1, 2, 4 or 8).
    pub fn read_int(&self, address: u64, size: u32) -> MemoryResult<u64> {
        let mut buf = [0u8; 8];
        self.read_bytes(address, &mut buf[..size as usize])?;
        Ok(u64::from_le_bytes(buf) & mask_for_bytes(size))
    }

    /// Write the low `size` bytes of `value`, little-endian.
    pub fn write_int(&mut self, address: u64, size: u32, value: u64) -> MemoryResult<()> {
        let bytes = value.to_le_bytes();
        self.write_bytes(address, &bytes[..size as usize])
    }

    /// Fetch one 32-bit instruction (little-endian) from executable memory.
    pub fn fetch(&self, pc: u64) -> MemoryResult<u32> {
        if pc % 4 != 0 {
            return Err(MemoryError {
                address: pc,
                access: Access::Execute,
                kind: MemoryErrorKind::MisalignedFetch,
            });
        }
        let region = self.region_for(pc, 4, Access::Execute)?;
        let start = (pc - region.base) as usize;
        let bytes = &region.data[start..start + 4];
        Ok(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
    }
}

fn mask_for_bytes(size: u32) -> u64 {
    match size {
        1 => 0xff,
        2 => 0xffff,
        4 => 0xffff_ffff,
        _ => u64::MAX,
    }
}

/// Why execution stopped after one step.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StepOutcome {
    /// One instruction executed; continue at the new `pc`.
    Executed,
    /// Guest branched to [`HALT_ADDRESS`] (or was already halted).
    Halted,
    /// `SVC #imm` executed. `pc` already points at the next instruction,
    /// so the caller can service the syscall and resume.
    TrapSvc { imm: u16, pc: u64 },
    /// `BRK #imm` executed; `pc` points at the next instruction.
    Breakpoint { imm: u16, pc: u64 },
    /// Encoding outside the implemented subset. `pc` is unchanged.
    Unsupported { pc: u64, encoding: u32 },
    /// Guest memory fault. `pc` is unchanged.
    MemoryFault(MemoryError),
}

/// Result of a bounded run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunOutcome {
    pub outcome: StepOutcome,
    /// Instructions completed (including a trapping `SVC`/`BRK`).
    pub instructions: u64,
    /// True when the instruction budget ran out with the guest still
    /// runnable (`outcome == Executed`).
    pub limit_reached: bool,
}

/// The interpreter: CPU state plus guest memory.
#[derive(Debug, Clone, Default)]
pub struct Interpreter {
    pub cpu: Cpu,
    pub memory: Memory,
}

impl Interpreter {
    #[must_use]
    pub fn new(cpu: Cpu, memory: Memory) -> Self {
        Self { cpu, memory }
    }

    /// Execute until halt/trap/fault or `max_instructions` is exhausted.
    pub fn run(&mut self, max_instructions: u64) -> RunOutcome {
        let mut executed = 0u64;
        loop {
            if executed >= max_instructions {
                return RunOutcome {
                    outcome: StepOutcome::Executed,
                    instructions: executed,
                    limit_reached: true,
                };
            }
            match self.step() {
                StepOutcome::Executed => executed += 1,
                StepOutcome::Halted => {
                    return RunOutcome {
                        outcome: StepOutcome::Halted,
                        instructions: executed,
                        limit_reached: false,
                    };
                }
                other @ (StepOutcome::TrapSvc { .. } | StepOutcome::Breakpoint { .. }) => {
                    return RunOutcome {
                        outcome: other,
                        instructions: executed + 1,
                        limit_reached: false,
                    };
                }
                other => {
                    return RunOutcome {
                        outcome: other,
                        instructions: executed,
                        limit_reached: false,
                    };
                }
            }
        }
    }

    /// Execute exactly one instruction.
    pub fn step(&mut self) -> StepOutcome {
        if self.cpu.halted || self.cpu.pc == HALT_ADDRESS {
            self.cpu.halted = true;
            return StepOutcome::Halted;
        }
        let pc = self.cpu.pc;
        let encoding = match self.memory.fetch(pc) {
            Ok(value) => value,
            Err(error) => return StepOutcome::MemoryFault(error),
        };
        self.execute(pc, encoding)
    }

    fn unsupported(pc: u64, encoding: u32) -> StepOutcome {
        StepOutcome::Unsupported { pc, encoding }
    }

    fn advance(&mut self, pc: u64) -> StepOutcome {
        self.cpu.pc = pc.wrapping_add(4);
        StepOutcome::Executed
    }

    fn branch_to(&mut self, target: u64) -> StepOutcome {
        self.cpu.pc = target;
        if target == HALT_ADDRESS {
            self.cpu.halted = true;
            StepOutcome::Halted
        } else {
            StepOutcome::Executed
        }
    }

    #[allow(clippy::too_many_lines)]
    fn execute(&mut self, pc: u64, insn: u32) -> StepOutcome {
        // HINT space (includes NOP): 1101010100 00 011 0010 imm7 11111.
        if insn & 0xffff_f01f == 0xd503_201f {
            return self.advance(pc);
        }
        // Barriers / CLREX: 1101010100 00 011 0011 CRm op2 11111.
        // Single-threaded model: DMB/DSB/ISB are no-ops, CLREX clears the
        // exclusive monitor.
        if insn & 0xffff_f01f == 0xd503_301f {
            match (insn >> 5) & 0x7 {
                0b010 => self.cpu.exclusive_monitor = None, // CLREX
                0b100..=0b110 => {}                         // DSB / DMB / ISB
                _ => return Self::unsupported(pc, insn),
            }
            return self.advance(pc);
        }
        // SVC / BRK: 11010100 opc imm16 op2 LL.
        if insn & 0xffe0_001f == 0xd400_0001 {
            self.cpu.pc = pc.wrapping_add(4);
            return StepOutcome::TrapSvc {
                imm: ((insn >> 5) & 0xffff) as u16,
                pc,
            };
        }
        if insn & 0xffe0_001f == 0xd420_0000 {
            self.cpu.pc = pc.wrapping_add(4);
            return StepOutcome::Breakpoint {
                imm: ((insn >> 5) & 0xffff) as u16,
                pc,
            };
        }
        // MRS/MSR TPIDR_EL0 only (S3_3_C13_C0_2).
        if insn & 0xffff_ffe0 == 0xd53b_d040 {
            let rt = insn & 0x1f;
            let value = self.cpu.tpidr_el0;
            self.cpu.set_reg(rt, value, true);
            return self.advance(pc);
        }
        if insn & 0xffff_ffe0 == 0xd51b_d040 {
            self.cpu.tpidr_el0 = self.cpu.reg(insn & 0x1f);
            return self.advance(pc);
        }
        // BR / BLR / RET: 1101011 opc 11111 000000 Rn 00000.
        if insn & 0xffff_fc1f == 0xd61f_0000 {
            let target = self.cpu.reg((insn >> 5) & 0x1f);
            return self.branch_to(target);
        }
        if insn & 0xffff_fc1f == 0xd63f_0000 {
            let target = self.cpu.reg((insn >> 5) & 0x1f);
            self.cpu.set_reg(30, pc.wrapping_add(4), true);
            return self.branch_to(target);
        }
        if insn & 0xffff_fc1f == 0xd65f_0000 {
            let target = self.cpu.reg((insn >> 5) & 0x1f);
            return self.branch_to(target);
        }
        // B / BL: op 00101 imm26.
        if insn & 0x7c00_0000 == 0x1400_0000 {
            let offset = sign_extend(u64::from(insn & 0x03ff_ffff), 26) << 2;
            let target = pc.wrapping_add(offset as u64);
            if insn >> 31 == 1 {
                self.cpu.set_reg(30, pc.wrapping_add(4), true);
            }
            return self.branch_to(target);
        }
        // B.cond: 01010100 imm19 0 cond.
        if insn & 0xff00_0010 == 0x5400_0000 {
            if condition_holds(insn & 0xf, self.cpu.nzcv) {
                let offset = sign_extend(u64::from((insn >> 5) & 0x7_ffff), 19) << 2;
                return self.branch_to(pc.wrapping_add(offset as u64));
            }
            return self.advance(pc);
        }
        // CBZ/CBNZ: sf 011010 op imm19 Rt.
        if insn & 0x7f00_0000 == 0x3400_0000 {
            let is_64 = insn >> 31 == 1;
            let value = self.cpu.reg(insn & 0x1f);
            let is_zero = if is_64 { value == 0 } else { value as u32 == 0 };
            let branch_if_nonzero = (insn >> 24) & 1 == 1;
            if is_zero != branch_if_nonzero {
                let offset = sign_extend(u64::from((insn >> 5) & 0x7_ffff), 19) << 2;
                return self.branch_to(pc.wrapping_add(offset as u64));
            }
            return self.advance(pc);
        }
        // TBZ/TBNZ: b5 011011 op b40 imm14 Rt.
        if insn & 0x7f00_0000 == 0x3600_0000 {
            let bit = (((insn >> 31) & 1) << 5) | ((insn >> 19) & 0x1f);
            let value = self.cpu.reg(insn & 0x1f);
            let bit_set = (value >> bit) & 1 == 1;
            let branch_if_set = (insn >> 24) & 1 == 1;
            if bit_set == branch_if_set {
                let offset = sign_extend(u64::from((insn >> 5) & 0x3fff), 14) << 2;
                return self.branch_to(pc.wrapping_add(offset as u64));
            }
            return self.advance(pc);
        }
        // ADR/ADRP: op immlo 10000 immhi Rd.
        if insn & 0x1f00_0000 == 0x1000_0000 {
            let immlo = u64::from((insn >> 29) & 0x3);
            let immhi = u64::from((insn >> 5) & 0x7_ffff);
            let imm = sign_extend((immhi << 2) | immlo, 21);
            let value = if insn >> 31 == 1 {
                (pc & !0xfff).wrapping_add((imm << 12) as u64)
            } else {
                pc.wrapping_add(imm as u64)
            };
            self.cpu.set_reg(insn & 0x1f, value, true);
            return self.advance(pc);
        }
        // MOVZ/MOVN/MOVK: sf opc 100101 hw imm16 Rd.
        if insn & 0x1f80_0000 == 0x1280_0000 {
            return self.exec_move_wide(pc, insn);
        }
        // ADD/SUB immediate: sf op S 100010 sh imm12 Rn Rd.
        if insn & 0x1f80_0000 == 0x1100_0000 {
            return self.exec_add_sub_imm(pc, insn);
        }
        // Logical immediate: sf opc 100100 N immr imms Rn Rd.
        if insn & 0x1f80_0000 == 0x1200_0000 {
            return self.exec_logical_imm(pc, insn);
        }
        // Bitfield SBFM/UBFM: sf opc 100110 N immr imms Rn Rd.
        if insn & 0x1f80_0000 == 0x1300_0000 {
            return self.exec_bitfield(pc, insn);
        }
        // EXTR: sf 00 100111 N 0 Rm imms Rn Rd.
        if insn & 0x7fa0_0000 == 0x1380_0000 {
            return self.exec_extr(pc, insn);
        }
        // Logical shifted register: sf opc 01010 shift N Rm imm6 Rn Rd.
        if insn & 0x1f00_0000 == 0x0a00_0000 {
            return self.exec_logical_reg(pc, insn);
        }
        // ADD/SUB shifted register: sf op S 01011 shift 0 Rm imm6 Rn Rd.
        if insn & 0x1f20_0000 == 0x0b00_0000 {
            return self.exec_add_sub_reg(pc, insn);
        }
        // MADD/MSUB: sf 00 11011 000 Rm o0 Ra Rn Rd.
        if insn & 0x7fe0_0000 == 0x1b00_0000 {
            return self.exec_mul(pc, insn);
        }
        // Conditional select: sf op 0 11010100 Rm cond op2 Rn Rd.
        if insn & 0x1fe0_0000 == 0x1a80_0000 {
            return self.exec_csel(pc, insn);
        }
        // Conditional compare: sf op 1 11010010 Rm/imm5 cond op2 Rn 0 nzcv.
        if insn & 0x1fe0_0000 == 0x1a40_0000 {
            return self.exec_ccmp(pc, insn);
        }
        // Data-processing (2 source): UDIV/SDIV/variable shifts/CRC32.
        if insn & 0x7fe0_0000 == 0x1ac0_0000 {
            return self.exec_two_source(pc, insn);
        }
        // LSE read-modify-write: size 111000 A R Rs o3 opc 00 Rn Rt.
        // Must precede load/store indexed, which shares the top bits.
        if insn & 0x3f20_0c00 == 0x3820_0000 {
            return self.exec_lse_rmw(pc, insn);
        }
        // Exclusives / CAS / LDAR / STLR: size 001000 o2 L o1 Rs o0 Rt2 Rn Rt.
        if insn & 0x3f00_0000 == 0x0800_0000 {
            return self.exec_atomic(pc, insn);
        }
        // Load/store pair: opc 101 V=0 0 mode(bits 24..23) L imm7 Rt2 Rn Rt.
        if insn & 0x3e00_0000 == 0x2800_0000 {
            return self.exec_pair(pc, insn);
        }
        // Load/store unsigned immediate: size 111 V=0 01 opc imm12 Rn Rt.
        if insn & 0x3f00_0000 == 0x3900_0000 {
            let size = 1u32 << (insn >> 30);
            let imm = u64::from((insn >> 10) & 0xfff) * u64::from(size);
            let base = self.cpu.reg_or_sp((insn >> 5) & 0x1f);
            return self.exec_load_store(pc, insn, base.wrapping_add(imm), None);
        }
        // Load/store register offset and unscaled/pre/post:
        // size 111 V=0 00 opc ... Rn Rt.
        if insn & 0x3f00_0000 == 0x3800_0000 {
            return self.exec_load_store_indexed(pc, insn);
        }

        // FP/SIMD load/store pair (V=1): opc 101 1 mode L imm7 Rt2 Rn Rt.
        if insn & 0x3e00_0000 == 0x2c00_0000 {
            return self.exec_fp_pair(pc, insn);
        }
        // FP/SIMD load/store unsigned immediate: size 111 1 01 opc imm12.
        if insn & 0x3f00_0000 == 0x3d00_0000 {
            let Some((bytes, _)) = Self::fp_ls_size(insn) else {
                return Self::unsupported(pc, insn);
            };
            let imm = u64::from((insn >> 10) & 0xfff) * u64::from(bytes);
            let base = self.cpu.reg_or_sp((insn >> 5) & 0x1f);
            return self.exec_fp_load_store(pc, insn, base.wrapping_add(imm), None);
        }
        // FP/SIMD load/store indexed/unscaled: size 111 1 00 opc ...
        if insn & 0x3f00_0000 == 0x3c00_0000 {
            return self.exec_fp_load_store_indexed(pc, insn);
        }
        // Scalar FP: sf 00 11110 type ...; fused multiply-add: 00 11111.
        if insn & 0x7f00_0000 == 0x1e00_0000 {
            return self.exec_fp_scalar(pc, insn);
        }
        if insn & 0x7f00_0000 == 0x1f00_0000 {
            return self.exec_fp_fused(pc, insn);
        }
        // NEON modified immediate: 0 Q op 01111 cmode 1 abc defgh Rd.
        if insn & 0x1f00_0000 == 0x0f00_0000 {
            return self.exec_neon_modified_imm(pc, insn);
        }
        // NEON three-same / copy / permute / EXT: 0 Q U 01110 ...
        if insn & 0x1f00_0000 == 0x0e00_0000 {
            if insn & 0x00e0_0000 == 0 {
                return self.exec_neon_copy_or_permute(pc, insn);
            }
            if (insn >> 21) & 1 == 1 {
                return self.exec_neon_three_same(pc, insn);
            }
            return self.exec_neon_permute(pc, insn);
        }

        Self::unsupported(pc, insn)
    }

    fn exec_move_wide(&mut self, pc: u64, insn: u32) -> StepOutcome {
        let is_64 = insn >> 31 == 1;
        let opc = (insn >> 29) & 0x3;
        let hw = (insn >> 21) & 0x3;
        if !is_64 && hw > 1 {
            return Self::unsupported(pc, insn);
        }
        let shift = hw * 16;
        let imm = u64::from((insn >> 5) & 0xffff) << shift;
        let rd = insn & 0x1f;
        let value = match opc {
            0b00 => !imm, // MOVN
            0b10 => imm,  // MOVZ
            0b11 => {
                // MOVK: replace one 16-bit chunk, keep the rest.
                let old = self.cpu.reg(rd);
                (old & !(0xffffu64 << shift)) | imm
            }
            _ => return Self::unsupported(pc, insn),
        };
        self.cpu.set_reg(rd, value, is_64);
        self.advance(pc)
    }

    fn exec_add_sub_imm(&mut self, pc: u64, insn: u32) -> StepOutcome {
        let is_64 = insn >> 31 == 1;
        let subtract = (insn >> 30) & 1 == 1;
        let set_flags = (insn >> 29) & 1 == 1;
        let shift = if (insn >> 22) & 1 == 1 { 12 } else { 0 };
        let imm = u64::from((insn >> 10) & 0xfff) << shift;
        let rn = (insn >> 5) & 0x1f;
        let rd = insn & 0x1f;
        let lhs = self.cpu.reg_or_sp(rn);
        let (result, nzcv) = add_sub(lhs, imm, subtract, is_64);
        if set_flags {
            self.cpu.nzcv = nzcv;
            self.cpu.set_reg(rd, result, is_64);
        } else {
            self.cpu.set_reg_or_sp(rd, result, is_64);
        }
        self.advance(pc)
    }

    fn exec_logical_imm(&mut self, pc: u64, insn: u32) -> StepOutcome {
        let is_64 = insn >> 31 == 1;
        let opc = (insn >> 29) & 0x3;
        let n = (insn >> 22) & 1 == 1;
        let immr = (insn >> 16) & 0x3f;
        let imms = (insn >> 10) & 0x3f;
        let Some(imm) = decode_bitmask_imm(is_64, n, immr, imms) else {
            return Self::unsupported(pc, insn);
        };
        let lhs = self.cpu.reg_or_sp((insn >> 5) & 0x1f);
        let rd = insn & 0x1f;
        let result = logical_op(opc, lhs, imm);
        if opc == 0b11 {
            // ANDS/TST: flags set, C and V cleared, rd is the zero register.
            self.cpu.nzcv = logical_flags(result, is_64);
            self.cpu.set_reg(rd, result, is_64);
        } else {
            self.cpu.set_reg_or_sp(rd, result, is_64);
        }
        self.advance(pc)
    }

    fn exec_bitfield(&mut self, pc: u64, insn: u32) -> StepOutcome {
        let is_64 = insn >> 31 == 1;
        let opc = (insn >> 29) & 0x3;
        let n = (insn >> 22) & 1 == 1;
        if is_64 != n {
            return Self::unsupported(pc, insn);
        }
        let immr = (insn >> 16) & 0x3f;
        let imms = (insn >> 10) & 0x3f;
        let width = if is_64 { 64 } else { 32 };
        if immr >= width || imms >= width {
            return Self::unsupported(pc, insn);
        }
        let src = self.cpu.reg((insn >> 5) & 0x1f);
        let result = match opc {
            0b10 => bitfield_move(src, immr, imms, width, false), // UBFM
            0b00 => bitfield_move(src, immr, imms, width, true),  // SBFM
            _ => return Self::unsupported(pc, insn),              // BFM: later
        };
        self.cpu.set_reg(insn & 0x1f, result, is_64);
        self.advance(pc)
    }

    fn exec_extr(&mut self, pc: u64, insn: u32) -> StepOutcome {
        let is_64 = insn >> 31 == 1;
        let n = (insn >> 22) & 1 == 1;
        if is_64 != n {
            return Self::unsupported(pc, insn);
        }
        let rm = (insn >> 16) & 0x1f;
        let imms = (insn >> 10) & 0x3f;
        let rn = (insn >> 5) & 0x1f;
        let width = if is_64 { 64 } else { 32 };
        if imms >= width {
            return Self::unsupported(pc, insn);
        }
        let high = self.cpu.reg(rn);
        let low = self.cpu.reg(rm);
        let result = if imms == 0 {
            low
        } else if is_64 {
            (high << (64 - imms)) | (low >> imms)
        } else {
            u64::from(((high as u32) << (32 - imms)) | ((low as u32) >> imms))
        };
        self.cpu.set_reg(insn & 0x1f, result, is_64);
        self.advance(pc)
    }

    fn exec_logical_reg(&mut self, pc: u64, insn: u32) -> StepOutcome {
        let is_64 = insn >> 31 == 1;
        let opc = (insn >> 29) & 0x3;
        let shift_type = (insn >> 22) & 0x3;
        let negate = (insn >> 21) & 1 == 1;
        let rm = (insn >> 16) & 0x1f;
        let imm6 = (insn >> 10) & 0x3f;
        if !is_64 && imm6 >= 32 {
            return Self::unsupported(pc, insn);
        }
        let lhs = self.cpu.reg((insn >> 5) & 0x1f);
        let mut rhs = shift_value(self.cpu.reg(rm), shift_type, imm6, is_64);
        if negate {
            rhs = !rhs;
        }
        let result = logical_op(opc, lhs, rhs);
        let rd = insn & 0x1f;
        if opc == 0b11 {
            self.cpu.nzcv = logical_flags(result, is_64);
        }
        self.cpu.set_reg(rd, result, is_64);
        self.advance(pc)
    }

    fn exec_add_sub_reg(&mut self, pc: u64, insn: u32) -> StepOutcome {
        let is_64 = insn >> 31 == 1;
        let subtract = (insn >> 30) & 1 == 1;
        let set_flags = (insn >> 29) & 1 == 1;
        let shift_type = (insn >> 22) & 0x3;
        if shift_type == 0b11 {
            return Self::unsupported(pc, insn); // ROR is not valid here.
        }
        let rm = (insn >> 16) & 0x1f;
        let imm6 = (insn >> 10) & 0x3f;
        if !is_64 && imm6 >= 32 {
            return Self::unsupported(pc, insn);
        }
        let lhs = self.cpu.reg((insn >> 5) & 0x1f);
        let rhs = shift_value(self.cpu.reg(rm), shift_type, imm6, is_64);
        let (result, nzcv) = add_sub(lhs, rhs, subtract, is_64);
        if set_flags {
            self.cpu.nzcv = nzcv;
        }
        self.cpu.set_reg(insn & 0x1f, result, is_64);
        self.advance(pc)
    }

    fn exec_mul(&mut self, pc: u64, insn: u32) -> StepOutcome {
        let is_64 = insn >> 31 == 1;
        let rm = (insn >> 16) & 0x1f;
        let subtract = (insn >> 15) & 1 == 1;
        let ra = (insn >> 10) & 0x1f;
        let rn = (insn >> 5) & 0x1f;
        let product = self.cpu.reg(rn).wrapping_mul(self.cpu.reg(rm));
        let acc = self.cpu.reg(ra);
        let result = if subtract {
            acc.wrapping_sub(product)
        } else {
            acc.wrapping_add(product)
        };
        self.cpu.set_reg(insn & 0x1f, result, is_64);
        self.advance(pc)
    }

    fn exec_two_source(&mut self, pc: u64, insn: u32) -> StepOutcome {
        let is_64 = insn >> 31 == 1;
        if (insn >> 29) & 1 == 1 {
            return Self::unsupported(pc, insn); // S bit must be zero.
        }
        let rm = (insn >> 16) & 0x1f;
        let opcode = (insn >> 10) & 0x3f;
        let rn = (insn >> 5) & 0x1f;
        let lhs = self.cpu.reg(rn);
        let rhs = self.cpu.reg(rm);
        let width = if is_64 { 64 } else { 32 };
        let result = match opcode {
            0b000010 => {
                // UDIV; division by zero yields zero architecturally.
                if is_64 {
                    lhs.checked_div(rhs).unwrap_or(0)
                } else {
                    u64::from((lhs as u32).checked_div(rhs as u32).unwrap_or(0))
                }
            }
            0b000011 => {
                // SDIV; overflow (INT_MIN / -1) wraps to INT_MIN.
                if is_64 {
                    (lhs as i64).checked_div(rhs as i64).unwrap_or(0) as u64
                } else {
                    u64::from((lhs as i32).checked_div(rhs as i32).unwrap_or(0) as u32)
                }
            }
            0b001000 => shift_value(lhs, 0, rhs as u32 % width, is_64), // LSLV
            0b001001 => shift_value(lhs, 1, rhs as u32 % width, is_64), // LSRV
            0b001010 => shift_value(lhs, 2, rhs as u32 % width, is_64), // ASRV
            0b001011 => shift_value(lhs, 3, rhs as u32 % width, is_64), // RORV
            // CRC32B/H/W/X (0x10..=0x13) and CRC32CB/H/W/X (0x14..=0x17);
            // only the X forms are 64-bit (sf=1), the rest sf=0.
            0b010000..=0b010111 => {
                let castagnoli = opcode >= 0b010100;
                let data_bytes = 1u32 << (opcode & 0x3);
                if is_64 != (data_bytes == 8) {
                    return Self::unsupported(pc, insn);
                }
                u64::from(crc32(lhs as u32, rhs, data_bytes, castagnoli))
            }
            _ => return Self::unsupported(pc, insn),
        };
        self.cpu.set_reg(insn & 0x1f, result, is_64);
        self.advance(pc)
    }

    /// Conditional select family. The false operand is `Rm`, `Rm + 1`
    /// (CSINC), `!Rm` (CSINV) or `-Rm` (CSNEG) by (op, op2); `CSET` and
    /// `CSETM` are the Rn=Rm=XZR aliases and fall out naturally.
    fn exec_csel(&mut self, pc: u64, insn: u32) -> StepOutcome {
        let is_64 = insn >> 31 == 1;
        let op = (insn >> 30) & 1;
        let rm = (insn >> 16) & 0x1f;
        let cond = (insn >> 12) & 0xf;
        let op2 = (insn >> 10) & 0x3;
        let rn = (insn >> 5) & 0x1f;
        if op2 > 1 {
            return Self::unsupported(pc, insn);
        }
        let result = if condition_holds(cond, self.cpu.nzcv) {
            self.cpu.reg(rn)
        } else {
            let value = self.cpu.reg(rm);
            match (op, op2) {
                (0, 0) => value,
                (0, _) => value.wrapping_add(1),
                (1, 0) => !value,
                _ => value.wrapping_neg(),
            }
        };
        self.cpu.set_reg(insn & 0x1f, result, is_64);
        self.advance(pc)
    }

    /// Conditional compare: if the condition holds, set flags as CMP
    /// (op=1, subtract) or CMN (op=0, add) would; otherwise load NZCV
    /// from the immediate field.
    fn exec_ccmp(&mut self, pc: u64, insn: u32) -> StepOutcome {
        let is_64 = insn >> 31 == 1;
        let subtract = (insn >> 30) & 1 == 1;
        let cond = (insn >> 12) & 0xf;
        let rn = (insn >> 5) & 0x1f;
        if (insn >> 4) & 1 == 1 || (insn >> 10) & 1 == 1 {
            return Self::unsupported(pc, insn);
        }
        // Bit 11 selects the immediate form (imm5) over register (Rm).
        let operand = if (insn >> 11) & 1 == 1 {
            u64::from((insn >> 16) & 0x1f)
        } else {
            self.cpu.reg((insn >> 16) & 0x1f)
        };
        self.cpu.nzcv = if condition_holds(cond, self.cpu.nzcv) {
            add_sub(self.cpu.reg(rn), operand, subtract, is_64).1
        } else {
            let imm = insn & 0xf;
            Nzcv {
                n: imm & 0b1000 != 0,
                z: imm & 0b0100 != 0,
                c: imm & 0b0010 != 0,
                v: imm & 0b0001 != 0,
            }
        };
        self.advance(pc)
    }

    /// Exclusives, CAS/CASP and LDAR/STLR:
    /// `size 001000 o2 L o1 Rs o0 Rt2 Rn Rt`. Acquire/release bits (o0,
    /// and L for CASP) are accepted; in the single-threaded model they
    /// have no ordering effect. See the crate docs for the monitor model.
    #[allow(clippy::too_many_lines)]
    fn exec_atomic(&mut self, pc: u64, insn: u32) -> StepOutcome {
        let size_code = insn >> 30;
        let bytes = 1u32 << size_code;
        let o2 = (insn >> 23) & 1;
        let load = (insn >> 22) & 1 == 1;
        let pair = (insn >> 21) & 1 == 1;
        let rs = (insn >> 16) & 0x1f;
        let rt2 = (insn >> 10) & 0x1f;
        let rn = (insn >> 5) & 0x1f;
        let rt = insn & 0x1f;
        let address = self.cpu.reg_or_sp(rn);
        let mask = mask_for_bytes(bytes);
        let outcome = match (o2, pair) {
            // CAS (single): Rs = expected (updated with the old value),
            // Rt = desired.
            (1, true) => match self.memory.read_int(address, bytes) {
                Ok(old) => {
                    let expected = self.cpu.reg(rs) & mask;
                    let result = if old == expected {
                        let desired = self.cpu.reg(rt) & mask;
                        self.memory.write_int(address, bytes, desired)
                    } else {
                        Ok(())
                    };
                    if result.is_ok() {
                        self.cpu.set_reg(rs, old, size_code == 3);
                    }
                    result
                }
                Err(error) => Err(error),
            },
            // LDAR/STLR (and byte/half forms): o0=1, Rs=Rt2=31.
            (1, false) => {
                if (insn >> 15) & 1 == 0 || rs != 31 || rt2 != 31 {
                    return Self::unsupported(pc, insn);
                }
                if load {
                    match self.memory.read_int(address, bytes) {
                        Ok(value) => {
                            self.cpu.set_reg(rt, value, size_code == 3);
                            Ok(())
                        }
                        Err(error) => Err(error),
                    }
                } else {
                    let value = self.cpu.reg(rt);
                    self.memory.write_int(address, bytes, value)
                }
            }
            // LDXR/STXR single (byte/half/word/doubleword).
            (0, false) => {
                if rt2 != 31 {
                    return Self::unsupported(pc, insn);
                }
                if load {
                    match self.memory.read_int(address, bytes) {
                        Ok(value) => {
                            self.cpu.exclusive_monitor = Some(address);
                            self.cpu.set_reg(rt, value, size_code == 3);
                            Ok(())
                        }
                        Err(error) => Err(error),
                    }
                } else if self.cpu.exclusive_monitor == Some(address) {
                    let value = self.cpu.reg(rt);
                    match self.memory.write_int(address, bytes, value) {
                        Ok(()) => {
                            self.cpu.exclusive_monitor = None;
                            self.cpu.set_reg(rs, 0, false);
                            Ok(())
                        }
                        Err(error) => Err(error),
                    }
                } else {
                    self.cpu.exclusive_monitor = None;
                    self.cpu.set_reg(rs, 1, false);
                    Ok(())
                }
            }
            // Pair forms: bit31=1 is LDXP/STXP, bit31=0 is CASP.
            (0, true) if insn >> 31 == 1 => {
                if size_code < 2 {
                    return Self::unsupported(pc, insn);
                }
                let each = bytes;
                let is_64 = size_code == 3;
                if load {
                    match (
                        self.memory.read_int(address, each),
                        self.memory
                            .read_int(address.wrapping_add(u64::from(each)), each),
                    ) {
                        (Ok(first), Ok(second)) => {
                            self.cpu.exclusive_monitor = Some(address);
                            self.cpu.set_reg(rt, first, is_64);
                            self.cpu.set_reg(rt2, second, is_64);
                            Ok(())
                        }
                        (Err(error), _) | (_, Err(error)) => Err(error),
                    }
                } else if self.cpu.exclusive_monitor == Some(address) {
                    let first = self.cpu.reg(rt);
                    let second = self.cpu.reg(rt2);
                    match self.memory.write_int(address, each, first).and_then(|()| {
                        self.memory
                            .write_int(address.wrapping_add(u64::from(each)), each, second)
                    }) {
                        Ok(()) => {
                            self.cpu.exclusive_monitor = None;
                            self.cpu.set_reg(rs, 0, false);
                            Ok(())
                        }
                        Err(error) => Err(error),
                    }
                } else {
                    self.cpu.exclusive_monitor = None;
                    self.cpu.set_reg(rs, 1, false);
                    Ok(())
                }
            }
            // CASP: Rs/Rs+1 expected (updated with old pair), Rt/Rt+1
            // desired; bit30 selects 64-bit elements. Rs and Rt must be
            // even (odd is unpredictable architecturally).
            (0, true) => {
                let each = if size_code & 1 == 1 { 8 } else { 4 };
                if rs % 2 == 1 || rt % 2 == 1 || rs >= 30 || rt >= 30 {
                    return Self::unsupported(pc, insn);
                }
                let each_mask = mask_for_bytes(each);
                match (
                    self.memory.read_int(address, each),
                    self.memory
                        .read_int(address.wrapping_add(u64::from(each)), each),
                ) {
                    (Ok(old_first), Ok(old_second)) => {
                        let matches = old_first == self.cpu.reg(rs) & each_mask
                            && old_second == self.cpu.reg(rs + 1) & each_mask;
                        let result = if matches {
                            let first = self.cpu.reg(rt) & each_mask;
                            let second = self.cpu.reg(rt + 1) & each_mask;
                            self.memory.write_int(address, each, first).and_then(|()| {
                                self.memory.write_int(
                                    address.wrapping_add(u64::from(each)),
                                    each,
                                    second,
                                )
                            })
                        } else {
                            Ok(())
                        };
                        if result.is_ok() {
                            self.cpu.set_reg(rs, old_first, each == 8);
                            self.cpu.set_reg(rs + 1, old_second, each == 8);
                        }
                        result
                    }
                    (Err(error), _) | (_, Err(error)) => Err(error),
                }
            }
            _ => return Self::unsupported(pc, insn),
        };
        match outcome {
            Ok(()) => self.advance(pc),
            Err(error) => StepOutcome::MemoryFault(error),
        }
    }

    /// LSE read-modify-write: `size 111000 A R Rs o3 opc 00 Rn Rt`.
    /// `Rt = 31` is the `ST*` no-return form. A/R ordering bits are
    /// accepted and are no-ops in the single-threaded model.
    fn exec_lse_rmw(&mut self, pc: u64, insn: u32) -> StepOutcome {
        let size_code = insn >> 30;
        let bytes = 1u32 << size_code;
        let rs = (insn >> 16) & 0x1f;
        let op = (((insn >> 15) & 1) << 3) | ((insn >> 12) & 0x7);
        let rn = (insn >> 5) & 0x1f;
        let rt = insn & 0x1f;
        if op > 8 {
            // Includes LDAPR-family encodings sharing these top bits.
            return Self::unsupported(pc, insn);
        }
        let address = self.cpu.reg_or_sp(rn);
        let mask = mask_for_bytes(bytes);
        let old = match self.memory.read_int(address, bytes) {
            Ok(value) => value,
            Err(error) => return StepOutcome::MemoryFault(error),
        };
        let operand = self.cpu.reg(rs) & mask;
        let signed = |value: u64| sign_extend(value, bytes * 8);
        let new = match op {
            0 => old.wrapping_add(operand) & mask, // LDADD
            1 => old & !operand,                   // LDCLR
            2 => old ^ operand,                    // LDEOR
            3 => old | operand,                    // LDSET
            4 => {
                if signed(old) >= signed(operand) {
                    old
                } else {
                    operand
                }
            } // LDSMAX
            5 => {
                if signed(old) <= signed(operand) {
                    old
                } else {
                    operand
                }
            } // LDSMIN
            6 => old.max(operand),                 // LDUMAX
            7 => old.min(operand),                 // LDUMIN
            _ => operand,                          // SWP
        };
        if let Err(error) = self.memory.write_int(address, bytes, new) {
            return StepOutcome::MemoryFault(error);
        }
        if rt != 31 {
            self.cpu.set_reg(rt, old, size_code == 3);
        }
        self.advance(pc)
    }

    /// Shared load/store completion. `writeback` is `Some((rn, new_base))`
    /// for pre/post-index forms; it is applied only on success.
    fn exec_load_store(
        &mut self,
        pc: u64,
        insn: u32,
        address: u64,
        writeback: Option<(u32, u64)>,
    ) -> StepOutcome {
        let size = 1u32 << (insn >> 30);
        let opc = (insn >> 22) & 0x3;
        let rt = insn & 0x1f;
        let outcome = match opc {
            0b00 => {
                // STR: store low `size` bytes of Rt (zero register = 0).
                let value = self.cpu.reg(rt);
                self.memory.write_int(address, size, value)
            }
            0b01 => {
                // LDR: zero-extend; 64-bit when size == 8.
                match self.memory.read_int(address, size) {
                    Ok(value) => {
                        self.cpu.set_reg(rt, value, size == 8);
                        Ok(())
                    }
                    Err(error) => Err(error),
                }
            }
            0b10 | 0b11 => {
                // LDRS: sign-extend to 64 bits (opc 10) or 32 bits (11).
                if size == 8 {
                    return Self::unsupported(pc, insn);
                }
                match self.memory.read_int(address, size) {
                    Ok(value) => {
                        let extended = sign_extend(value, size * 8) as u64;
                        self.cpu.set_reg(rt, extended, opc == 0b10);
                        Ok(())
                    }
                    Err(error) => Err(error),
                }
            }
            _ => unreachable!(),
        };
        match outcome {
            Ok(()) => {
                if let Some((rn, new_base)) = writeback {
                    self.cpu.set_reg_or_sp(rn, new_base, true);
                }
                self.advance(pc)
            }
            Err(error) => StepOutcome::MemoryFault(error),
        }
    }

    fn exec_load_store_indexed(&mut self, pc: u64, insn: u32) -> StepOutcome {
        let rn = (insn >> 5) & 0x1f;
        let base = self.cpu.reg_or_sp(rn);
        if (insn >> 21) & 1 == 1 {
            // Register offset: size 111 0 00 opc 1 Rm option S 10 Rn Rt.
            if (insn >> 10) & 0x3 != 0b10 {
                return Self::unsupported(pc, insn);
            }
            let size = 1u32 << (insn >> 30);
            let rm = (insn >> 16) & 0x1f;
            let option = (insn >> 13) & 0x7;
            let scaled = (insn >> 12) & 1 == 1;
            let raw = self.cpu.reg(rm);
            let extended = extend_register(raw, option);
            let shift = if scaled { size.trailing_zeros() } else { 0 };
            let offset = extended << shift;
            return self.exec_load_store(pc, insn, base.wrapping_add(offset), None);
        }
        // Unscaled / post-index / pre-index: imm9 with mode in bits 11..10.
        let imm = sign_extend(u64::from((insn >> 12) & 0x1ff), 9) as u64;
        match (insn >> 10) & 0x3 {
            0b00 => self.exec_load_store(pc, insn, base.wrapping_add(imm), None),
            0b01 => {
                let address = base;
                self.exec_load_store(pc, insn, address, Some((rn, base.wrapping_add(imm))))
            }
            0b11 => {
                let address = base.wrapping_add(imm);
                self.exec_load_store(pc, insn, address, Some((rn, address)))
            }
            _ => Self::unsupported(pc, insn),
        }
    }

    fn exec_pair(&mut self, pc: u64, insn: u32) -> StepOutcome {
        let opc = (insn >> 30) & 0x3;
        let mode = (insn >> 23) & 0x3;
        let load = (insn >> 22) & 1 == 1;
        let imm7 = sign_extend(u64::from((insn >> 15) & 0x7f), 7);
        let rt2 = (insn >> 10) & 0x1f;
        let rn = (insn >> 5) & 0x1f;
        let rt = insn & 0x1f;
        // opc: 00 = 32-bit pair, 10 = 64-bit pair, 01 = LDPSW.
        let (size, is_64) = match opc {
            0b00 => (4u32, false),
            0b10 => (8u32, true),
            0b01 if load => (4u32, true),
            _ => return Self::unsupported(pc, insn),
        };
        let offset = (imm7 * i64::from(size)) as u64;
        let base = self.cpu.reg_or_sp(rn);
        let (address, writeback) = match mode {
            0b01 => (base, Some((rn, base.wrapping_add(offset)))), // post
            0b10 => (base.wrapping_add(offset), None),             // offset
            0b11 => {
                let address = base.wrapping_add(offset);
                (address, Some((rn, address))) // pre
            }
            _ => return Self::unsupported(pc, insn), // non-temporal pair
        };
        let second = address.wrapping_add(u64::from(size));
        let result = if load {
            match (
                self.memory.read_int(address, size),
                self.memory.read_int(second, size),
            ) {
                (Ok(first), Ok(second_value)) => {
                    let extend = |value: u64| {
                        if opc == 0b01 {
                            sign_extend(value, 32) as u64
                        } else {
                            value
                        }
                    };
                    self.cpu.set_reg(rt, extend(first), is_64);
                    self.cpu.set_reg(rt2, extend(second_value), is_64);
                    Ok(())
                }
                (Err(error), _) | (_, Err(error)) => Err(error),
            }
        } else {
            let first = self.cpu.reg(rt);
            let second_value = self.cpu.reg(rt2);
            self.memory
                .write_int(address, size, first)
                .and_then(|()| self.memory.write_int(second, size, second_value))
        };
        match result {
            Ok(()) => {
                if let Some((rn, new_base)) = writeback {
                    self.cpu.set_reg_or_sp(rn, new_base, true);
                }
                self.advance(pc)
            }
            Err(error) => StepOutcome::MemoryFault(error),
        }
    }

    // ---- Floating-point / SIMD helpers --------------------------------

    fn get_f32(&self, reg: u32) -> f32 {
        f32::from_bits(self.cpu.v[reg as usize] as u32)
    }

    fn get_f64(&self, reg: u32) -> f64 {
        f64::from_bits(self.cpu.v[reg as usize] as u64)
    }

    /// Write an S register; the upper 96 bits are zeroed architecturally.
    fn set_f32(&mut self, reg: u32, value: f32) {
        self.cpu.v[reg as usize] = u128::from(value.to_bits());
    }

    /// Write a D register; the upper 64 bits are zeroed architecturally.
    fn set_f64(&mut self, reg: u32, value: f64) {
        self.cpu.v[reg as usize] = u128::from(value.to_bits());
    }

    /// Scalar FP group: `sf 00 11110 type ...` (conversions when bits
    /// 15..10 are zero, otherwise 1/2-source, compare, select, immediate).
    fn exec_fp_scalar(&mut self, pc: u64, insn: u32) -> StepOutcome {
        let sf = insn >> 31 == 1;
        let ftype = (insn >> 22) & 0x3; // 00 = S, 01 = D, 11 = H
        let rn = (insn >> 5) & 0x1f;
        let rd = insn & 0x1f;
        // FMOV between GPR and the top half of a vector register uses
        // type=10, rmode=01, opcode 110/111.
        if ftype == 0b10 {
            if sf && insn & 0x0000_fc00 == 0 && (insn >> 19) & 0x3 == 0b01 {
                return match (insn >> 16) & 0x7 {
                    0b111 => {
                        let value = self.cpu.reg(rn);
                        let low = self.cpu.v[rd as usize] & u128::from(u64::MAX);
                        self.cpu.v[rd as usize] = low | (u128::from(value) << 64);
                        self.advance(pc)
                    }
                    0b110 => {
                        let value = (self.cpu.v[rn as usize] >> 64) as u64;
                        self.cpu.set_reg(rd, value, true);
                        self.advance(pc)
                    }
                    _ => Self::unsupported(pc, insn),
                };
            }
            return Self::unsupported(pc, insn);
        }
        if ftype > 1 {
            return Self::unsupported(pc, insn); // Half precision: not yet.
        }
        let is_double = ftype == 1;
        if insn & 0x0000_fc00 == 0 {
            // FP <-> integer conversions and FMOV GPR<->FP:
            // sf 00 11110 type 1 rmode opcode 000000 Rn Rd.
            if (insn >> 21) & 1 == 0 {
                return Self::unsupported(pc, insn);
            }
            let rmode = (insn >> 19) & 0x3;
            let opcode = (insn >> 16) & 0x7;
            return self.exec_fp_convert(pc, insn, sf, is_double, rmode, opcode, rn, rd);
        }
        if sf || (insn >> 21) & 1 == 0 {
            return Self::unsupported(pc, insn);
        }
        let rm = (insn >> 16) & 0x1f;
        // FMOV immediate: bits 12..10 = 100, imm8 in bits 20..13.
        if (insn >> 10) & 0x7 == 0b100 {
            let value = fp_expand_imm(((insn >> 13) & 0xff) as u8);
            if is_double {
                self.set_f64(rd, value);
            } else {
                self.set_f32(rd, value as f32);
            }
            return self.advance(pc);
        }
        match (insn >> 10) & 0x3 {
            0b10 => {
                // FP data-processing (2 source): opcode in bits 15..12.
                let opcode = (insn >> 12) & 0xf;
                if is_double {
                    let (a, b) = (self.get_f64(rn), self.get_f64(rm));
                    let result = match opcode {
                        0b0000 => a * b,          // FMUL
                        0b0001 => a / b,          // FDIV
                        0b0010 => a + b,          // FADD
                        0b0011 => a - b,          // FSUB
                        0b0100 => fp_max(a, b),   // FMAX
                        0b0101 => fp_min(a, b),   // FMIN
                        0b0110 => fp_maxnm(a, b), // FMAXNM
                        0b0111 => fp_minnm(a, b), // FMINNM
                        0b1000 => -(a * b),       // FNMUL
                        _ => return Self::unsupported(pc, insn),
                    };
                    self.set_f64(rd, result);
                } else {
                    let (a, b) = (self.get_f32(rn), self.get_f32(rm));
                    let result = match opcode {
                        0b0000 => a * b,
                        0b0001 => a / b,
                        0b0010 => a + b,
                        0b0011 => a - b,
                        0b0100 => fp_max(a, b),
                        0b0101 => fp_min(a, b),
                        0b0110 => fp_maxnm(a, b),
                        0b0111 => fp_minnm(a, b),
                        0b1000 => -(a * b),
                        _ => return Self::unsupported(pc, insn),
                    };
                    self.set_f32(rd, result);
                }
                self.advance(pc)
            }
            0b11 => {
                // FCSEL: cond in bits 15..12.
                let cond = (insn >> 12) & 0xf;
                let src = if condition_holds(cond, self.cpu.nzcv) {
                    rn
                } else {
                    rm
                };
                if is_double {
                    let value = self.get_f64(src);
                    self.set_f64(rd, value);
                } else {
                    let value = self.get_f32(src);
                    self.set_f32(rd, value);
                }
                self.advance(pc)
            }
            0b00 if (insn >> 10) & 0x1f == 0b1_0000 => {
                // FP data-processing (1 source): rmode bits 20..19,
                // opcode bits 18..15.
                let rmode = (insn >> 19) & 0x3;
                let opcode = (insn >> 15) & 0xf;
                self.exec_fp_one_source(pc, insn, is_double, rmode, opcode, rn, rd)
            }
            0b00 if (insn >> 10) & 0xf == 0b1000 => {
                // FCMP/FCMPE: bits 15..14 = 00, opcode2 bits 4..3
                // (bit 3 set compares against zero; bit 4 = signaling).
                if (insn >> 14) & 0x3 != 0 {
                    return Self::unsupported(pc, insn);
                }
                let against_zero = (insn >> 3) & 1 == 1;
                if (insn >> 5) & 0x1f != rn {
                    return Self::unsupported(pc, insn);
                }
                let ordering = if is_double {
                    let a = self.get_f64(rn);
                    let b = if against_zero { 0.0 } else { self.get_f64(rm) };
                    a.partial_cmp(&b)
                } else {
                    let a = self.get_f32(rn);
                    let b = if against_zero { 0.0 } else { self.get_f32(rm) };
                    a.partial_cmp(&b)
                };
                self.cpu.nzcv = match ordering {
                    Some(std::cmp::Ordering::Less) => Nzcv {
                        n: true,
                        z: false,
                        c: false,
                        v: false,
                    },
                    Some(std::cmp::Ordering::Equal) => Nzcv {
                        n: false,
                        z: true,
                        c: true,
                        v: false,
                    },
                    Some(std::cmp::Ordering::Greater) => Nzcv {
                        n: false,
                        z: false,
                        c: true,
                        v: false,
                    },
                    None => Nzcv {
                        n: false,
                        z: false,
                        c: true,
                        v: true,
                    },
                };
                self.advance(pc)
            }
            _ => Self::unsupported(pc, insn),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn exec_fp_one_source(
        &mut self,
        pc: u64,
        insn: u32,
        is_double: bool,
        rmode: u32,
        opcode: u32,
        rn: u32,
        rd: u32,
    ) -> StepOutcome {
        match opcode {
            // FMOV register, FABS, FNEG, FSQRT (rmode must be 00).
            0b0000..=0b0011 if rmode == 0 => {
                if is_double {
                    let a = self.get_f64(rn);
                    let result = match opcode {
                        0 => a,
                        1 => a.abs(),
                        2 => -a,
                        _ => a.sqrt(),
                    };
                    self.set_f64(rd, result);
                } else {
                    let a = self.get_f32(rn);
                    let result = match opcode {
                        0 => a,
                        1 => a.abs(),
                        2 => -a,
                        _ => a.sqrt(),
                    };
                    self.set_f32(rd, result);
                }
                self.advance(pc)
            }
            // FCVT between S and D: opcode 0100 = to S, 0101 = to D.
            0b0100 | 0b0101 if rmode == 0 => {
                match (is_double, opcode) {
                    (false, 0b0101) => {
                        let value = f64::from(self.get_f32(rn));
                        self.set_f64(rd, value);
                    }
                    (true, 0b0100) => {
                        let value = self.get_f64(rn) as f32;
                        self.set_f32(rd, value);
                    }
                    _ => return Self::unsupported(pc, insn),
                }
                self.advance(pc)
            }
            _ => Self::unsupported(pc, insn),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn exec_fp_convert(
        &mut self,
        pc: u64,
        insn: u32,
        sf: bool,
        is_double: bool,
        rmode: u32,
        opcode: u32,
        rn: u32,
        rd: u32,
    ) -> StepOutcome {
        match opcode {
            // FCVT*S / FCVT*U: FP -> integer, saturating, NaN -> 0.
            // rmode: 00 nearest-even, 01 +inf, 10 -inf, 11 truncate.
            0b000 | 0b001 => {
                let signed = opcode == 0;
                if is_double {
                    let value = round_fp(self.get_f64(rn), rmode);
                    let bits = fp_to_int_bits(value, sf, signed);
                    self.cpu.set_reg(rd, bits, sf);
                } else {
                    let value = round_fp(f64::from(self.get_f32(rn)), rmode);
                    let bits = fp_to_int_bits(value, sf, signed);
                    self.cpu.set_reg(rd, bits, sf);
                }
                self.advance(pc)
            }
            // SCVTF / UCVTF: integer -> FP (rmode 00, round to nearest).
            0b010 | 0b011 if rmode == 0 => {
                let signed = opcode == 0b010;
                let raw = self.cpu.reg(rn);
                if is_double {
                    let value = match (sf, signed) {
                        (true, true) => raw as i64 as f64,
                        (true, false) => raw as f64,
                        (false, true) => f64::from(raw as i32),
                        (false, false) => f64::from(raw as u32),
                    };
                    self.set_f64(rd, value);
                } else {
                    let value = match (sf, signed) {
                        (true, true) => raw as i64 as f32,
                        (true, false) => raw as f32,
                        (false, true) => raw as i32 as f32,
                        (false, false) => raw as u32 as f32,
                    };
                    self.set_f32(rd, value);
                }
                self.advance(pc)
            }
            // FMOV GPR -> FP (111) and FP -> GPR (110); widths must match.
            0b111 if rmode == 0 && sf == is_double => {
                let raw = self.cpu.reg(rn);
                if is_double {
                    self.set_f64(rd, f64::from_bits(raw));
                } else {
                    self.set_f32(rd, f32::from_bits(raw as u32));
                }
                self.advance(pc)
            }
            0b110 if rmode == 0 && sf == is_double => {
                let bits = if is_double {
                    self.get_f64(rn).to_bits()
                } else {
                    u64::from(self.get_f32(rn).to_bits())
                };
                self.cpu.set_reg(rd, bits, sf);
                self.advance(pc)
            }
            _ => Self::unsupported(pc, insn),
        }
    }

    /// FMADD/FMSUB/FNMADD/FNMSUB: `0 0 11111 type o1 Rm o0 Ra Rn Rd`.
    fn exec_fp_fused(&mut self, pc: u64, insn: u32) -> StepOutcome {
        if insn >> 31 == 1 {
            return Self::unsupported(pc, insn);
        }
        let ftype = (insn >> 22) & 0x3;
        if ftype > 1 {
            return Self::unsupported(pc, insn);
        }
        let negate_product = (insn >> 21) & 1 == 1;
        let subtract = (insn >> 15) & 1 == 1;
        let rm = (insn >> 16) & 0x1f;
        let ra = (insn >> 10) & 0x1f;
        let rn = (insn >> 5) & 0x1f;
        let rd = insn & 0x1f;
        if ftype == 1 {
            let product = self.get_f64(rn);
            let factor = self.get_f64(rm);
            let addend = self.get_f64(ra);
            let signed_factor = if negate_product ^ subtract {
                -factor
            } else {
                factor
            };
            let signed_addend = if negate_product { -addend } else { addend };
            self.set_f64(rd, product.mul_add(signed_factor, signed_addend));
        } else {
            let product = self.get_f32(rn);
            let factor = self.get_f32(rm);
            let addend = self.get_f32(ra);
            let signed_factor = if negate_product ^ subtract {
                -factor
            } else {
                factor
            };
            let signed_addend = if negate_product { -addend } else { addend };
            self.set_f32(rd, product.mul_add(signed_factor, signed_addend));
        }
        self.advance(pc)
    }

    /// FP/SIMD load/store size from `size:opc`: B/H/S/D at opc 00/01,
    /// Q (128-bit) at size=00, opc 10/11. Returns (bytes, load).
    fn fp_ls_size(insn: u32) -> Option<(u32, bool)> {
        let size = insn >> 30;
        let opc = (insn >> 22) & 0x3;
        match opc {
            0b00 => Some((1 << size, false)),
            0b01 => Some((1 << size, true)),
            0b10 if size == 0 => Some((16, false)),
            0b11 if size == 0 => Some((16, true)),
            _ => None,
        }
    }

    fn exec_fp_load_store(
        &mut self,
        pc: u64,
        insn: u32,
        address: u64,
        writeback: Option<(u32, u64)>,
    ) -> StepOutcome {
        let Some((bytes, load)) = Self::fp_ls_size(insn) else {
            return Self::unsupported(pc, insn);
        };
        let rt = insn & 0x1f;
        let result = if load {
            let mut buf = [0u8; 16];
            match self.memory.read_bytes(address, &mut buf[..bytes as usize]) {
                Ok(()) => {
                    self.cpu.v[rt as usize] = u128::from_le_bytes(buf);
                    Ok(())
                }
                Err(error) => Err(error),
            }
        } else {
            let buf = self.cpu.v[rt as usize].to_le_bytes();
            self.memory.write_bytes(address, &buf[..bytes as usize])
        };
        match result {
            Ok(()) => {
                if let Some((rn, new_base)) = writeback {
                    self.cpu.set_reg_or_sp(rn, new_base, true);
                }
                self.advance(pc)
            }
            Err(error) => StepOutcome::MemoryFault(error),
        }
    }

    fn exec_fp_load_store_indexed(&mut self, pc: u64, insn: u32) -> StepOutcome {
        let Some((bytes, _)) = Self::fp_ls_size(insn) else {
            return Self::unsupported(pc, insn);
        };
        let rn = (insn >> 5) & 0x1f;
        let base = self.cpu.reg_or_sp(rn);
        if (insn >> 21) & 1 == 1 {
            // Register offset.
            if (insn >> 10) & 0x3 != 0b10 {
                return Self::unsupported(pc, insn);
            }
            let rm = (insn >> 16) & 0x1f;
            let option = (insn >> 13) & 0x7;
            let scaled = (insn >> 12) & 1 == 1;
            let extended = extend_register(self.cpu.reg(rm), option);
            let shift = if scaled { bytes.trailing_zeros() } else { 0 };
            let address = base.wrapping_add(extended << shift);
            return self.exec_fp_load_store(pc, insn, address, None);
        }
        let imm = sign_extend(u64::from((insn >> 12) & 0x1ff), 9) as u64;
        match (insn >> 10) & 0x3 {
            0b00 => self.exec_fp_load_store(pc, insn, base.wrapping_add(imm), None),
            0b01 => self.exec_fp_load_store(pc, insn, base, Some((rn, base.wrapping_add(imm)))),
            0b11 => {
                let address = base.wrapping_add(imm);
                self.exec_fp_load_store(pc, insn, address, Some((rn, address)))
            }
            _ => Self::unsupported(pc, insn),
        }
    }

    /// LDP/STP for S/D/Q register pairs.
    fn exec_fp_pair(&mut self, pc: u64, insn: u32) -> StepOutcome {
        let opc = (insn >> 30) & 0x3;
        let bytes: u32 = match opc {
            0b00 => 4,
            0b01 => 8,
            0b10 => 16,
            _ => return Self::unsupported(pc, insn),
        };
        let mode = (insn >> 23) & 0x3;
        let load = (insn >> 22) & 1 == 1;
        let imm7 = sign_extend(u64::from((insn >> 15) & 0x7f), 7);
        let rt2 = (insn >> 10) & 0x1f;
        let rn = (insn >> 5) & 0x1f;
        let rt = insn & 0x1f;
        let offset = (imm7 * i64::from(bytes)) as u64;
        let base = self.cpu.reg_or_sp(rn);
        let (address, writeback) = match mode {
            0b01 => (base, Some((rn, base.wrapping_add(offset)))),
            0b10 => (base.wrapping_add(offset), None),
            0b11 => {
                let address = base.wrapping_add(offset);
                (address, Some((rn, address)))
            }
            _ => return Self::unsupported(pc, insn),
        };
        let second = address.wrapping_add(u64::from(bytes));
        let result = if load {
            let mut first = [0u8; 16];
            let mut second_buf = [0u8; 16];
            match self
                .memory
                .read_bytes(address, &mut first[..bytes as usize])
                .and_then(|()| {
                    self.memory
                        .read_bytes(second, &mut second_buf[..bytes as usize])
                }) {
                Ok(()) => {
                    self.cpu.v[rt as usize] = u128::from_le_bytes(first);
                    self.cpu.v[rt2 as usize] = u128::from_le_bytes(second_buf);
                    Ok(())
                }
                Err(error) => Err(error),
            }
        } else {
            let first = self.cpu.v[rt as usize].to_le_bytes();
            let second_buf = self.cpu.v[rt2 as usize].to_le_bytes();
            self.memory
                .write_bytes(address, &first[..bytes as usize])
                .and_then(|()| {
                    self.memory
                        .write_bytes(second, &second_buf[..bytes as usize])
                })
        };
        match result {
            Ok(()) => {
                if let Some((rn, new_base)) = writeback {
                    self.cpu.set_reg_or_sp(rn, new_base, true);
                }
                self.advance(pc)
            }
            Err(error) => StepOutcome::MemoryFault(error),
        }
    }

    // ---- NEON ----------------------------------------------------------

    /// NEON modified immediate: MOVI/MVNI/ORR/BIC (bit 10 set).
    fn exec_neon_modified_imm(&mut self, pc: u64, insn: u32) -> StepOutcome {
        if (insn >> 10) & 1 == 0 {
            return Self::unsupported(pc, insn); // Shift-by-immediate group.
        }
        let q = (insn >> 30) & 1 == 1;
        let op = (insn >> 29) & 1 == 1;
        let cmode = (insn >> 12) & 0xf;
        let imm8 = u64::from((((insn >> 16) & 0x7) << 5) | ((insn >> 5) & 0x1f));
        let rd = insn & 0x1f;
        // cmode 1101 is MOVI MSL #16, not an ORR/BIC immediate.
        let pattern_cmode = if cmode == 0b1101 { cmode } else { cmode & !1 };
        let Some(pattern) = movi_pattern(pattern_cmode, op && cmode & 1 == 0, imm8) else {
            return Self::unsupported(pc, insn);
        };
        let old = self.cpu.v[rd as usize];
        let value = match (op, cmode & 1) {
            (false, _) if cmode == 0b1101 => pattern,
            (false, 0) => pattern,                   // MOVI
            (true, 0) if cmode == 0b1110 => pattern, // MOVI .2D
            (true, 0) => !pattern,                   // MVNI
            (false, _) => old | pattern,             // ORR immediate
            (true, _) => old & !pattern,             // BIC immediate
        };
        self.cpu.v[rd as usize] = if q {
            value
        } else {
            value & u128::from(u64::MAX)
        };
        self.advance(pc)
    }

    /// NEON three-same: integer ADD/SUB, logical, FP FADD/FSUB/FMUL/FDIV.
    fn exec_neon_three_same(&mut self, pc: u64, insn: u32) -> StepOutcome {
        let is_128 = (insn >> 30) & 1 == 1;
        let u_bit = (insn >> 29) & 1 == 1;
        let size = (insn >> 22) & 0x3;
        let rm = (insn >> 16) & 0x1f;
        let opcode = (insn >> 12) & 0xf;
        let bit11 = (insn >> 11) & 1 == 1;
        let rn = (insn >> 5) & 0x1f;
        let rd = insn & 0x1f;
        let width: u32 = if is_128 { 128 } else { 64 };
        let lhs = self.cpu.v[rn as usize];
        let rhs = self.cpu.v[rm as usize];
        let old = self.cpu.v[rd as usize];
        // FP three-same: opcode bits 15..11 = 11010/11011/11111, with
        // size reinterpreted as a(bit 23):sz(bit 22).
        let fp_opcode = (insn >> 11) & 0x1f;
        if matches!(fp_opcode, 0b1_1010 | 0b1_1011 | 0b1_1111) {
            let a_bit = (insn >> 23) & 1 == 1;
            let sz = (insn >> 22) & 1 == 1;
            if sz && !is_128 {
                return Self::unsupported(pc, insn); // No .1D FP arithmetic.
            }
            let result = neon_fp_op(lhs, rhs, width, sz, u_bit, a_bit, fp_opcode);
            self.cpu.v[rd as usize] = result;
            return self.advance(pc);
        }
        if bit11 && (insn >> 11) & 0x1f != 0b0_0011 {
            return Self::unsupported(pc, insn);
        }
        let result = if opcode == 0b1000 && !bit11 {
            // Integer ADD (U=0) / SUB (U=1) per lane.
            let lane_bits = 8u32 << size;
            let mut out = 0u128;
            let mut shift = 0;
            while shift < width {
                let mask = lane_mask(lane_bits);
                let x = (lhs >> shift) & mask;
                let y = (rhs >> shift) & mask;
                let lane = if u_bit {
                    x.wrapping_sub(y)
                } else {
                    x.wrapping_add(y)
                } & mask;
                out |= lane << shift;
                shift += lane_bits;
            }
            out
        } else if (insn >> 11) & 0x1f == 0b0_0011 {
            // Logical three-same; size and U select the operation.
            match (u_bit, size) {
                (false, 0) => lhs & rhs,                 // AND
                (false, 1) => lhs & !rhs,                // BIC
                (false, 2) => lhs | rhs,                 // ORR
                (false, _) => lhs | !rhs,                // ORN
                (true, 0) => lhs ^ rhs,                  // EOR
                (true, 1) => (lhs & rhs) | (!lhs & old), // BSL
                (true, 2) => (rhs & old) | (!rhs & lhs), // BIT
                (true, _) => (rhs & lhs) | (!rhs & old), // BIF
            }
        } else {
            return Self::unsupported(pc, insn);
        };
        self.cpu.v[rd as usize] = if is_128 {
            result
        } else {
            result & u128::from(u64::MAX)
        };
        self.advance(pc)
    }

    /// NEON copy group (bits 23..21 = 000): DUP/INS/UMOV/SMOV, plus EXT
    /// and the permute group when the copy patterns do not match.
    fn exec_neon_copy_or_permute(&mut self, pc: u64, insn: u32) -> StepOutcome {
        let q = (insn >> 30) & 1 == 1;
        let u = (insn >> 29) & 1 == 1;
        let imm5 = (insn >> 16) & 0x1f;
        let pattern = (insn >> 10) & 0x3f;
        let rn = (insn >> 5) & 0x1f;
        let rd = insn & 0x1f;
        if !u {
            match pattern {
                0b000_001 => {
                    // DUP (element): replicate one lane of Vn.
                    let Some((lane_bits, index)) = decode_imm5(imm5) else {
                        return Self::unsupported(pc, insn);
                    };
                    let lane = get_lane(self.cpu.v[rn as usize], lane_bits, index);
                    let width = if q { 128 } else { 64 };
                    let mut out = 0u128;
                    let mut shift = 0;
                    while shift < width {
                        out |= lane << shift;
                        shift += lane_bits;
                    }
                    self.cpu.v[rd as usize] = out;
                    return self.advance(pc);
                }
                0b000_011 => {
                    // DUP (general register).
                    let Some((lane_bits, _)) = decode_imm5(imm5) else {
                        return Self::unsupported(pc, insn);
                    };
                    let lane = u128::from(self.cpu.reg(rn)) & lane_mask(lane_bits);
                    let width = if q { 128 } else { 64 };
                    let mut out = 0u128;
                    let mut shift = 0;
                    while shift < width {
                        out |= lane << shift;
                        shift += lane_bits;
                    }
                    self.cpu.v[rd as usize] = out;
                    return self.advance(pc);
                }
                0b000_111 => {
                    // INS (general register): insert GPR into one lane.
                    let Some((lane_bits, index)) = decode_imm5(imm5) else {
                        return Self::unsupported(pc, insn);
                    };
                    let value = u128::from(self.cpu.reg(rn));
                    self.cpu.v[rd as usize] =
                        set_lane(self.cpu.v[rd as usize], lane_bits, index, value);
                    return self.advance(pc);
                }
                0b001_111 | 0b001_011 => {
                    // UMOV / SMOV: move one lane to a GPR.
                    let Some((lane_bits, index)) = decode_imm5(imm5) else {
                        return Self::unsupported(pc, insn);
                    };
                    let lane = get_lane(self.cpu.v[rn as usize], lane_bits, index) as u64;
                    let value = if pattern == 0b001_011 {
                        sign_extend(lane, lane_bits) as u64
                    } else {
                        lane
                    };
                    self.cpu.set_reg(rd, value, q);
                    return self.advance(pc);
                }
                _ => {}
            }
        } else if (insn >> 10) & 1 == 1 && (insn >> 15) & 1 == 0 {
            // INS (element): imm5 = dest lane, imm4 (bits 14..11) = src.
            let Some((lane_bits, dest_index)) = decode_imm5(imm5) else {
                return Self::unsupported(pc, insn);
            };
            let imm4 = (insn >> 11) & 0xf;
            let shift = lane_bits.trailing_zeros() - 3;
            if imm4 & ((1 << shift) - 1) != 0 {
                return Self::unsupported(pc, insn);
            }
            let src_index = imm4 >> shift;
            let lane = get_lane(self.cpu.v[rn as usize], lane_bits, src_index);
            self.cpu.v[rd as usize] =
                set_lane(self.cpu.v[rd as usize], lane_bits, dest_index, lane);
            return self.advance(pc);
        }
        // EXT: U=1, bit 10 = 0, imm4 in bits 14..11.
        if u && (insn >> 10) & 1 == 0 {
            let rm = (insn >> 16) & 0x1f;
            let imm4 = (insn >> 11) & 0xf;
            let width_bytes: u32 = if q { 16 } else { 8 };
            if imm4 >= width_bytes {
                return Self::unsupported(pc, insn);
            }
            let a = self.cpu.v[rn as usize].to_le_bytes();
            let b = self.cpu.v[rm as usize].to_le_bytes();
            let mut out = [0u8; 16];
            for i in 0..width_bytes {
                let pos = imm4 + i;
                out[i as usize] = if pos < width_bytes {
                    a[pos as usize]
                } else {
                    b[(pos - width_bytes) as usize]
                };
            }
            self.cpu.v[rd as usize] = u128::from_le_bytes(out);
            return self.advance(pc);
        }
        self.exec_neon_permute(pc, insn)
    }

    /// ZIP1/ZIP2/UZP1/UZP2/TRN1/TRN2.
    fn exec_neon_permute(&mut self, pc: u64, insn: u32) -> StepOutcome {
        if (insn >> 10) & 0x3 != 0b10 || (insn >> 21) & 1 == 1 {
            return Self::unsupported(pc, insn);
        }
        let q = (insn >> 30) & 1 == 1;
        let size = (insn >> 22) & 0x3;
        let opcode = (insn >> 12) & 0xf;
        if !matches!(opcode, 0b0001 | 0b0010 | 0b0011 | 0b0101 | 0b0110 | 0b0111) {
            return Self::unsupported(pc, insn);
        }
        let lane_bits = 8u32 << size;
        let width: u32 = if q { 128 } else { 64 };
        if lane_bits > width {
            return Self::unsupported(pc, insn);
        }
        let rm = (insn >> 16) & 0x1f;
        let rn = (insn >> 5) & 0x1f;
        let rd = insn & 0x1f;
        let count = width / lane_bits;
        let a: Vec<u128> = (0..count)
            .map(|i| get_lane(self.cpu.v[rn as usize], lane_bits, i))
            .collect();
        let b: Vec<u128> = (0..count)
            .map(|i| get_lane(self.cpu.v[rm as usize], lane_bits, i))
            .collect();
        let half = count / 2;
        let mut out = 0u128;
        for i in 0..count {
            let lane = match opcode {
                // UZP1: even lanes of Vn then Vm; UZP2: odd lanes.
                0b0001 => {
                    if i < half {
                        a[(i * 2) as usize]
                    } else {
                        b[((i - half) * 2) as usize]
                    }
                }
                0b0101 => {
                    if i < half {
                        a[(i * 2 + 1) as usize]
                    } else {
                        b[((i - half) * 2 + 1) as usize]
                    }
                }
                // TRN1: transpose even lanes; TRN2: odd lanes.
                0b0010 => {
                    if i % 2 == 0 {
                        a[i as usize]
                    } else {
                        b[(i - 1) as usize]
                    }
                }
                0b0110 => {
                    if i % 2 == 0 {
                        a[(i + 1) as usize]
                    } else {
                        b[i as usize]
                    }
                }
                // ZIP1: interleave low halves; ZIP2: high halves.
                0b0011 => {
                    if i % 2 == 0 {
                        a[(i / 2) as usize]
                    } else {
                        b[(i / 2) as usize]
                    }
                }
                _ => {
                    if i % 2 == 0 {
                        a[(half + i / 2) as usize]
                    } else {
                        b[(half + i / 2) as usize]
                    }
                }
            };
            out = set_lane(out, lane_bits, i, lane);
        }
        self.cpu.v[rd as usize] = out;
        self.advance(pc)
    }
}

/// Sign-extend the low `bits` of `value` to an `i64`.
fn sign_extend(value: u64, bits: u32) -> i64 {
    let shift = 64 - bits;
    ((value << shift) as i64) >> shift
}

/// Raw CRC-32 update as the `CRC32*` instructions define it: reflected
/// polynomial (IEEE `0xEDB88320`, Castagnoli `0x82F63B78`), data bytes
/// consumed least-significant first, no final XOR.
fn crc32(mut crc: u32, data: u64, data_bytes: u32, castagnoli: bool) -> u32 {
    let poly = if castagnoli { 0x82f6_3b78 } else { 0xedb8_8320 };
    for index in 0..data_bytes {
        crc ^= ((data >> (8 * index)) & 0xff) as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (poly & mask);
        }
    }
    crc
}

/// ADD/SUB with architectural NZCV. Subtraction is `lhs + !rhs + 1`, so C
/// is the carry-out (1 means no borrow), as AArch64 defines it.
fn add_sub(lhs: u64, rhs: u64, subtract: bool, is_64: bool) -> (u64, Nzcv) {
    let width = if is_64 { 64 } else { 32 };
    let mask = if is_64 { u64::MAX } else { 0xffff_ffff };
    let lhs = lhs & mask;
    let rhs = rhs & mask;
    let (result, carry, overflow) = if subtract {
        let full = u128::from(lhs) + u128::from(!rhs & mask) + 1;
        let result = (full as u64) & mask;
        let carry = (full >> width) & 1 == 1;
        let sign = 1u64 << (width - 1);
        let overflow = ((lhs ^ rhs) & (lhs ^ result) & sign) != 0;
        (result, carry, overflow)
    } else {
        let full = u128::from(lhs) + u128::from(rhs);
        let result = (full as u64) & mask;
        let carry = (full >> width) & 1 == 1;
        let sign = 1u64 << (width - 1);
        let overflow = ((!(lhs ^ rhs)) & (lhs ^ result) & sign) != 0;
        (result, carry, overflow)
    };
    let nzcv = Nzcv {
        n: (result >> (width - 1)) & 1 == 1,
        z: result == 0,
        c: carry,
        v: overflow,
    };
    (result, nzcv)
}

fn logical_op(opc: u32, lhs: u64, rhs: u64) -> u64 {
    match opc {
        0b00 | 0b11 => lhs & rhs, // AND / ANDS
        0b01 => lhs | rhs,        // ORR
        _ => lhs ^ rhs,           // EOR
    }
}

fn logical_flags(result: u64, is_64: bool) -> Nzcv {
    let width = if is_64 { 64 } else { 32 };
    let masked = if is_64 { result } else { result & 0xffff_ffff };
    Nzcv {
        n: (masked >> (width - 1)) & 1 == 1,
        z: masked == 0,
        c: false,
        v: false,
    }
}

/// Shifted-register operand. `shift_type`: 0 LSL, 1 LSR, 2 ASR, 3 ROR.
fn shift_value(value: u64, shift_type: u32, amount: u32, is_64: bool) -> u64 {
    if is_64 {
        match shift_type {
            0 => value << amount,
            1 => value >> amount,
            2 => ((value as i64) >> amount) as u64,
            _ => value.rotate_right(amount),
        }
    } else {
        let value = value as u32;
        let result = match shift_type {
            0 => value << amount,
            1 => value >> amount,
            2 => ((value as i32) >> amount) as u32,
            _ => value.rotate_right(amount),
        };
        u64::from(result)
    }
}

/// Register-offset extension options (`option` field).
fn extend_register(value: u64, option: u32) -> u64 {
    match option {
        0b000 => value & 0xff,                  // UXTB
        0b001 => value & 0xffff,                // UXTH
        0b010 => value & 0xffff_ffff,           // UXTW
        0b100 => sign_extend(value, 8) as u64,  // SXTB
        0b101 => sign_extend(value, 16) as u64, // SXTH
        0b110 => sign_extend(value, 32) as u64, // SXTW
        _ => value,                             // UXTX / LSL / SXTX
    }
}

/// Decode an AArch64 bitmask immediate (`DecodeBitMasks` in the ARM ARM).
fn decode_bitmask_imm(is_64: bool, n: bool, immr: u32, imms: u32) -> Option<u64> {
    // Highest set bit of N:imms determines the element size.
    let combined = (u32::from(n) << 6) | (!imms & 0x3f);
    if combined == 0 {
        return None;
    }
    let len = combined.ilog2();
    if len < 1 {
        return None;
    }
    let levels = (1u32 << len) - 1;
    if imms & levels == levels {
        return None; // Reserved: all-ones element.
    }
    let size = 1u32 << len;
    let s = imms & levels;
    let r = immr & levels;
    let element = if s == 63 {
        u64::MAX
    } else {
        (1u64 << (s + 1)) - 1
    };
    let rotated = if size == 64 {
        element.rotate_right(r)
    } else {
        let mask = (1u64 << size) - 1;
        let value = element & mask;
        ((value >> r) | (value << ((size - r) % size))) & mask
    };
    // Replicate the element across the register width.
    let mut result = 0u64;
    let mut shift = 0;
    while shift < 64 {
        result |= rotated << shift;
        shift += size;
    }
    if is_64 {
        Some(result)
    } else {
        if n {
            return None;
        }
        Some(result & 0xffff_ffff)
    }
}

/// UBFM/SBFM bitfield move. Covers the shift and extend aliases:
/// `imms < immr` is the insert/shift-left form, otherwise extract.
fn bitfield_move(src: u64, immr: u32, imms: u32, width: u32, signed: bool) -> u64 {
    let mask = if width == 64 { u64::MAX } else { 0xffff_ffff };
    let src = src & mask;
    if imms < immr {
        // Shift left by (width - immr), keeping imms+1 low bits of the
        // shifted value (LSL alias when imms == width-1 - shift).
        let shift = width - immr;
        let field_mask = if imms == 63 {
            u64::MAX
        } else {
            (1u64 << (imms + 1)) - 1
        };
        ((src << shift) & (field_mask << shift)) & mask
    } else {
        // Extract bits [imms:immr] down to bit 0 (LSR/ASR/UXT/SXT aliases).
        let field_width = imms - immr + 1;
        let field = (src >> immr) & ((1u64 << field_width) - 1);
        if signed {
            (sign_extend(field, field_width) as u64) & mask
        } else {
            field
        }
    }
}

/// Evaluate an AArch64 condition code against NZCV.
fn condition_holds(cond: u32, nzcv: Nzcv) -> bool {
    let base = match cond >> 1 {
        0b000 => nzcv.z,                        // EQ / NE
        0b001 => nzcv.c,                        // CS / CC
        0b010 => nzcv.n,                        // MI / PL
        0b011 => nzcv.v,                        // VS / VC
        0b100 => nzcv.c && !nzcv.z,             // HI / LS
        0b101 => nzcv.n == nzcv.v,              // GE / LT
        0b110 => !nzcv.z && (nzcv.n == nzcv.v), // GT / LE
        _ => true,                              // AL / NV
    };
    if cond & 1 == 1 && cond != 0b1111 {
        !base
    } else {
        base
    }
}

/// ARM `FMAX`: NaN propagates; `+0` is greater than `-0`.
fn fp_max<T: FpOrd>(a: T, b: T) -> T {
    a.fp_max(b)
}

/// ARM `FMIN`: NaN propagates; `-0` is less than `+0`.
fn fp_min<T: FpOrd>(a: T, b: T) -> T {
    a.fp_min(b)
}

/// ARM `FMAXNM` (maximumNumber): a NaN operand yields the other value.
fn fp_maxnm<T: FpOrd>(a: T, b: T) -> T {
    a.fp_maxnm(b)
}

/// ARM `FMINNM` (minimumNumber): a NaN operand yields the other value.
fn fp_minnm<T: FpOrd>(a: T, b: T) -> T {
    a.fp_minnm(b)
}

trait FpOrd: Copy {
    fn fp_max(self, other: Self) -> Self;
    fn fp_min(self, other: Self) -> Self;
    fn fp_maxnm(self, other: Self) -> Self;
    fn fp_minnm(self, other: Self) -> Self;
}

macro_rules! impl_fp_ord {
    ($t:ty) => {
        impl FpOrd for $t {
            #[allow(clippy::float_cmp)]
            #[allow(clippy::float_cmp)]
            fn fp_max(self, other: Self) -> Self {
                if self.is_nan() {
                    self
                } else if other.is_nan() {
                    other
                } else if self == other {
                    if self == 0.0 {
                        0.0
                    } else {
                        self
                    }
                } else if self > other {
                    self
                } else {
                    other
                }
            }
            #[allow(clippy::float_cmp)]
            fn fp_min(self, other: Self) -> Self {
                if self.is_nan() {
                    self
                } else if other.is_nan() {
                    other
                } else if self == other {
                    if self == 0.0 {
                        -0.0
                    } else {
                        self
                    }
                } else if self < other {
                    self
                } else {
                    other
                }
            }
            fn fp_maxnm(self, other: Self) -> Self {
                if self.is_nan() {
                    other
                } else if other.is_nan() {
                    self
                } else {
                    self.fp_max(other)
                }
            }
            fn fp_minnm(self, other: Self) -> Self {
                if self.is_nan() {
                    other
                } else if other.is_nan() {
                    self
                } else {
                    self.fp_min(other)
                }
            }
        }
    };
}
impl_fp_ord!(f32);
impl_fp_ord!(f64);

/// Expand an AArch64 FP immediate (`FPExpandImm`): sign, a 3-bit exponent
/// stored with its top bit inverted, and a 4-bit fraction.
fn fp_expand_imm(imm8: u8) -> f64 {
    let sign = if imm8 >> 7 == 1 { -1.0 } else { 1.0 };
    let exp_field = u32::from(((!imm8 >> 6) & 1) << 2 | ((imm8 >> 4) & 0x3));
    let fraction = f64::from(imm8 & 0xf) / 16.0;
    sign * (1.0 + fraction) * 2f64.powi(exp_field as i32 - 3)
}

/// Round according to an FP conversion `rmode`.
#[allow(clippy::float_cmp)]
fn round_fp(value: f64, rmode: u32) -> f64 {
    match rmode {
        0b00 => {
            // Round to nearest, ties to even (round_ties_even is 1.77+).
            let floor = value.floor();
            let frac = value - floor;
            if frac > 0.5 || (frac == 0.5 && floor % 2.0 != 0.0) {
                floor + 1.0
            } else {
                floor
            }
        }
        0b01 => value.ceil(),
        0b10 => value.floor(),
        _ => value.trunc(),
    }
}

/// Convert a rounded FP value to integer bits with ARM saturation
/// semantics (out of range clamps, NaN becomes zero; Rust `as` casts do
/// exactly this).
fn fp_to_int_bits(value: f64, is_64: bool, signed: bool) -> u64 {
    match (is_64, signed) {
        (true, true) => value as i64 as u64,
        (true, false) => value as u64,
        (false, true) => u64::from(value as i32 as u32),
        (false, false) => u64::from(value as u32),
    }
}

fn lane_mask(lane_bits: u32) -> u128 {
    if lane_bits >= 128 {
        u128::MAX
    } else {
        (1u128 << lane_bits) - 1
    }
}

fn get_lane(value: u128, lane_bits: u32, index: u32) -> u128 {
    (value >> (lane_bits * index)) & lane_mask(lane_bits)
}

fn set_lane(value: u128, lane_bits: u32, index: u32, lane: u128) -> u128 {
    let shift = lane_bits * index;
    (value & !(lane_mask(lane_bits) << shift)) | ((lane & lane_mask(lane_bits)) << shift)
}

/// Decode a NEON copy `imm5`: the lowest set bit gives the lane size
/// (`xxxx1`=B, `xxx10`=H, `xx100`=S, `x1000`=D) and the bits above it the
/// lane index.
fn decode_imm5(imm5: u32) -> Option<(u32, u32)> {
    if imm5 == 0 {
        return None;
    }
    let low = imm5.trailing_zeros();
    if low > 3 {
        return None;
    }
    let lane_bits = 8u32 << low;
    Some((lane_bits, imm5 >> (low + 1)))
}

/// Build a NEON modified-immediate pattern for `cmode` (even values).
/// `expand_64` is the MOVI .2D form (cmode 1110 with op=1) where each
/// immediate bit becomes a whole 0x00/0xff byte.
fn movi_pattern(cmode: u32, expand_64: bool, imm8: u64) -> Option<u128> {
    let imm = u128::from(imm8);
    let replicate = |element: u128, element_bits: u32| -> u128 {
        let mut out = 0u128;
        let mut shift = 0;
        while shift < 128 {
            out |= element << shift;
            shift += element_bits;
        }
        out
    };
    match cmode {
        0b0000 | 0b0010 | 0b0100 | 0b0110 => {
            // 32-bit lanes, imm8 shifted by 0/8/16/24.
            let shift = (cmode >> 1) * 8;
            Some(replicate(imm << shift, 32))
        }
        0b1000 | 0b1010 => {
            // 16-bit lanes, imm8 shifted by 0/8.
            let shift = ((cmode >> 1) & 1) * 8;
            Some(replicate(imm << shift, 16))
        }
        0b1100 | 0b1101 => {
            // 32-bit lanes, imm8 shifted by 8/16 with low bits set (MSL).
            let shift = if cmode == 0b1100 { 8 } else { 16 };
            let element = (imm << shift) | ((1u128 << shift) - 1);
            Some(replicate(element, 32))
        }
        0b1110 if expand_64 => {
            let mut out = 0u128;
            for bit in 0..8 {
                if (imm8 >> bit) & 1 == 1 {
                    out |= 0xffu128 << (bit * 8);
                }
            }
            Some(out | (out << 64))
        }
        0b1110 => Some(replicate(imm, 8)),
        _ => None,
    }
}

/// NEON FP three-same arithmetic (FADD/FSUB/FMUL/FDIV, .4S/.2S/.2D).
fn neon_fp_op(
    lhs: u128,
    rhs: u128,
    width: u32,
    is_double: bool,
    u_bit: bool,
    a_bit: bool,
    opcode: u32,
) -> u128 {
    let mut out = 0u128;
    if is_double {
        for i in 0..(width / 64) {
            let x = f64::from_bits(get_lane(lhs, 64, i) as u64);
            let y = f64::from_bits(get_lane(rhs, 64, i) as u64);
            let result = match (opcode, u_bit, a_bit) {
                (0b1_1010, false, false) => x + y,
                (0b1_1010, false, true) => x - y,
                (0b1_1011, true, false) => x * y,
                _ => x / y,
            };
            out = set_lane(out, 64, i, u128::from(result.to_bits()));
        }
    } else {
        for i in 0..(width / 32) {
            let x = f32::from_bits(get_lane(lhs, 32, i) as u32);
            let y = f32::from_bits(get_lane(rhs, 32, i) as u32);
            let result = match (opcode, u_bit, a_bit) {
                (0b1_1010, false, false) => x + y,
                (0b1_1010, false, true) => x - y,
                (0b1_1011, true, false) => x * y,
                _ => x / y,
            };
            out = set_lane(out, 32, i, u128::from(result.to_bits()));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    // Instruction encoders built field by field from the ARM ARM layouts.
    // Each helper documents the bit fields it assembles.

    /// MOVZ Xd, #imm16 (hw = 0): sf=1 opc=10 100101 hw=00 imm16 Rd.
    fn movz64(rd: u32, imm16: u32) -> u32 {
        0xd280_0000 | (imm16 << 5) | rd
    }
    /// ADD Xd, Xn, #imm12: sf=1 op=0 S=0 100010 sh=0 imm12 Rn Rd.
    fn add_imm64(rd: u32, rn: u32, imm12: u32) -> u32 {
        0x9100_0000 | (imm12 << 10) | (rn << 5) | rd
    }
    /// ADDS Xd, Xn, Xm: sf=1 op=0 S=1 01011 shift=00 0 Rm imm6=0 Rn Rd.
    fn adds_reg64(rd: u32, rn: u32, rm: u32) -> u32 {
        0xab00_0000 | (rm << 16) | (rn << 5) | rd
    }
    /// CMP Xn, Xm = SUBS XZR, Xn, Xm: sf=1 op=1 S=1 01011 00 0 Rm 0 Rn 31.
    fn cmp_reg64(rn: u32, rm: u32) -> u32 {
        0xeb00_001f | (rm << 16) | (rn << 5)
    }
    /// B.cond: 01010100 imm19 0 cond; offset in instructions.
    fn b_cond(cond: u32, offset_insns: i32) -> u32 {
        0x5400_0000 | (((offset_insns as u32) & 0x7_ffff) << 5) | cond
    }
    /// BL: op=1 00101 imm26; offset in instructions.
    fn bl(offset_insns: i32) -> u32 {
        0x9400_0000 | ((offset_insns as u32) & 0x03ff_ffff)
    }
    /// RET (Rn = x30): 1101011 0010 11111 000000 11110 00000.
    const RET: u32 = 0xd65f_03c0;
    /// SVC #imm: 11010100 000 imm16 000 01.
    fn svc(imm: u32) -> u32 {
        0xd400_0001 | (imm << 5)
    }
    /// STR Xt, [Xn, #imm]: size=11 111 0 01 opc=00 imm12(=imm/8) Rn Rt.
    fn str64(rt: u32, rn: u32, byte_offset: u32) -> u32 {
        0xf900_0000 | ((byte_offset / 8) << 10) | (rn << 5) | rt
    }
    /// LDR Xt, [Xn, #imm]: size=11 111 0 01 opc=01 imm12(=imm/8) Rn Rt.
    fn ldr64(rt: u32, rn: u32, byte_offset: u32) -> u32 {
        0xf940_0000 | ((byte_offset / 8) << 10) | (rn << 5) | rt
    }
    /// STP Xt, Xt2, [Xn, #imm]! : opc=10 101 0 0 mode=11 L=0 imm7 Rt2 Rn Rt.
    fn stp64_pre(rt: u32, rt2: u32, rn: u32, byte_offset: i32) -> u32 {
        0xa980_0000 | ((((byte_offset / 8) as u32) & 0x7f) << 15) | (rt2 << 10) | (rn << 5) | rt
    }
    /// LDP Xt, Xt2, [Xn], #imm: opc=10 101 0 0 mode=01 L=1 imm7 Rt2 Rn Rt.
    fn ldp64_post(rt: u32, rt2: u32, rn: u32, byte_offset: i32) -> u32 {
        0xa8c0_0000 | ((((byte_offset / 8) as u32) & 0x7f) << 15) | (rt2 << 10) | (rn << 5) | rt
    }

    const CODE: u64 = 0x1000;
    const DATA: u64 = 0x2000;

    fn machine(program: &[u32]) -> Interpreter {
        let mut memory = Memory::new();
        let mut bytes = Vec::new();
        for insn in program {
            bytes.extend_from_slice(&insn.to_le_bytes());
        }
        memory
            .map_bytes(CODE, bytes, Permissions::RX)
            .expect("map code");
        memory.map(DATA, 0x1000, Permissions::RW).expect("map data");
        Interpreter::new(Cpu::new(CODE, DATA + 0x1000), memory)
    }

    #[test]
    fn arithmetic_and_flags() {
        // x0 = 40; x0 += 2; cmp x0, x1(=42) -> Z=1, C=1; svc #0.
        let program = [
            movz64(0, 40),
            movz64(1, 42),
            add_imm64(0, 0, 2),
            cmp_reg64(0, 1),
            svc(0),
        ];
        let mut vm = machine(&program);
        let run = vm.run(100);
        assert_eq!(
            run.outcome,
            StepOutcome::TrapSvc {
                imm: 0,
                pc: CODE + 16
            }
        );
        assert_eq!(vm.cpu.x[0], 42);
        assert!(vm.cpu.nzcv.z);
        assert!(vm.cpu.nzcv.c);
        assert!(!vm.cpu.nzcv.n);
        assert!(!vm.cpu.nzcv.v);
    }

    #[test]
    fn subtraction_borrow_clears_carry() {
        // cmp x0(=1), x1(=2): result -1 -> N=1, Z=0, C=0 (borrow), V=0.
        let program = [movz64(0, 1), movz64(1, 2), cmp_reg64(0, 1), svc(0)];
        let mut vm = machine(&program);
        vm.run(100);
        assert!(vm.cpu.nzcv.n);
        assert!(!vm.cpu.nzcv.z);
        assert!(!vm.cpu.nzcv.c);
        assert!(!vm.cpu.nzcv.v);
    }

    #[test]
    fn loop_sums_one_to_ten() {
        // x0 = sum, x1 = i, x2 = 11
        // loop: adds x0, x0, x1 ; add x1, x1, #1 ; cmp x1, x2 ; b.ne loop
        // B.NE is cond 0001; from the branch back to `loop` is -3 insns.
        let program = [
            movz64(0, 0),
            movz64(1, 1),
            movz64(2, 11),
            adds_reg64(0, 0, 1),
            add_imm64(1, 1, 1),
            cmp_reg64(1, 2),
            b_cond(0b0001, -3),
            svc(0),
        ];
        let mut vm = machine(&program);
        let run = vm.run(10_000);
        assert!(matches!(run.outcome, StepOutcome::TrapSvc { .. }));
        assert_eq!(vm.cpu.x[0], 55);
        assert_eq!(vm.cpu.x[1], 11);
    }

    #[test]
    fn bl_and_ret() {
        // bl +2 (skip svc) ; svc #0 ; func: movz x0, #42 ; ret
        let program = [bl(2), svc(0), movz64(0, 42), RET];
        // Return lands on the SVC, which traps: proves x30 was set.
        let mut vm = machine(&program);
        // Start at the BL but place a second SVC after func via layout:
        // pc flow: CODE bl -> CODE+8 movz -> ret -> CODE+4 svc.
        let run = vm.run(100);
        assert_eq!(
            run.outcome,
            StepOutcome::TrapSvc {
                imm: 0,
                pc: CODE + 4
            }
        );
        assert_eq!(vm.cpu.x[0], 42);
        assert_eq!(vm.cpu.x[30], CODE + 4);
    }

    #[test]
    fn load_store_round_trip() {
        // x1 = DATA (0x2000); x0 = 0x1234; str x0, [x1]; ldr x2, [x1, #0]
        // MOVZ with hw=1 would place 0x2000 directly; here imm16 = 0x2000.
        let program = [
            movz64(1, 0x2000),
            movz64(0, 0x1234),
            str64(0, 1, 0),
            ldr64(2, 1, 0),
            str64(0, 1, 16),
            ldr64(3, 1, 16),
            svc(0),
        ];
        let mut vm = machine(&program);
        vm.run(100);
        assert_eq!(vm.cpu.x[2], 0x1234);
        assert_eq!(vm.cpu.x[3], 0x1234);
        assert_eq!(vm.memory.read_int(DATA, 8).expect("read"), 0x1234);
    }

    #[test]
    fn pair_push_pop() {
        // x0 = 11, x1 = 22; stp x0, x1, [sp, #-16]!; x0 = 0; x1 = 0;
        // ldp x2, x3, [sp], #16; svc #0. Initial sp = DATA + 0x1000.
        let program = [
            movz64(0, 11),
            movz64(1, 22),
            stp64_pre(0, 1, 31, -16),
            movz64(0, 0),
            movz64(1, 0),
            ldp64_post(2, 3, 31, 16),
            svc(0),
        ];
        let mut vm = machine(&program);
        vm.run(100);
        assert_eq!(vm.cpu.x[2], 11);
        assert_eq!(vm.cpu.x[3], 22);
        assert_eq!(vm.cpu.sp, DATA + 0x1000);
    }

    #[test]
    fn conditional_branch_taken_and_not_taken() {
        // x0 = 5; cmp x0, x0 (Z=1); b.eq +2 (skip movz x1,#1); movz x1,#1;
        // movz x2,#7; svc. B.EQ cond = 0000.
        let program = [
            movz64(0, 5),
            cmp_reg64(0, 0),
            b_cond(0b0000, 2),
            movz64(1, 1),
            movz64(2, 7),
            svc(0),
        ];
        let mut vm = machine(&program);
        vm.run(100);
        assert_eq!(vm.cpu.x[1], 0, "branch must skip the movz");
        assert_eq!(vm.cpu.x[2], 7);
    }

    #[test]
    fn svc_traps_with_immediate_and_resumes() {
        let program = [svc(0x123), movz64(0, 9), svc(0)];
        let mut vm = machine(&program);
        let first = vm.run(100);
        assert_eq!(
            first.outcome,
            StepOutcome::TrapSvc {
                imm: 0x123,
                pc: CODE
            }
        );
        // Caller services the syscall and resumes at the next instruction.
        let second = vm.run(100);
        assert!(matches!(
            second.outcome,
            StepOutcome::TrapSvc { imm: 0, .. }
        ));
        assert_eq!(vm.cpu.x[0], 9);
    }

    #[test]
    fn unknown_instruction_is_reported_not_simulated() {
        let program = [0xffff_ffff];
        let mut vm = machine(&program);
        let run = vm.run(10);
        assert_eq!(
            run.outcome,
            StepOutcome::Unsupported {
                pc: CODE,
                encoding: 0xffff_ffff
            }
        );
        assert_eq!(vm.cpu.pc, CODE, "pc must not advance past the unknown insn");
    }

    #[test]
    fn memory_fault_on_unmapped_load() {
        // x1 = 0x9000 (unmapped); ldr x0, [x1].
        let program = [movz64(1, 0x9000), ldr64(0, 1, 0)];
        let mut vm = machine(&program);
        let run = vm.run(10);
        match run.outcome {
            StepOutcome::MemoryFault(error) => {
                assert_eq!(error.address, 0x9000);
                assert_eq!(error.kind, MemoryErrorKind::Unmapped);
            }
            other => panic!("expected memory fault, got {other:?}"),
        }
    }

    #[test]
    fn logical_immediate_and_shift_alias() {
        // ORR x0, x1, #0xff (x1 starts zero; Rn=31 would mean SP here):
        // sf=1 opc=01 100100 N=1 immr=0 imms=7 Rn=1 Rd=0.
        let orr_imm = 0xb200_0000 | (1 << 22) | (7 << 10) | (1 << 5);
        // LSL x0, x0, #4 is UBFM x0, x0, #60, #59:
        // sf=1 opc=10 100110 N=1 immr=60 imms=59 Rn=0 Rd=0.
        let lsl4 = 0xd340_0000 | (1 << 22) | (60 << 16) | (59 << 10);
        let program = [orr_imm, lsl4, svc(0)];
        let mut vm = machine(&program);
        vm.run(100);
        assert_eq!(vm.cpu.x[0], 0xff0);
    }

    #[test]
    fn mul_div_and_tpidr() {
        // x0 = 6; x1 = 7; mul x2, x0, x1 (MADD x2, x0, x1, xzr):
        // sf=1 00 11011 000 Rm=1 o0=0 Ra=31 Rn=0 Rd=2.
        let mul = 0x9b00_0000 | (1 << 16) | (31 << 10) | 2;
        // udiv x3, x2, x0: sf=1 0 0 11010110 Rm=0 opcode=000010 Rn=2 Rd=3.
        let udiv = 0x9ac0_0800 | (2 << 5) | 3;
        // msr TPIDR_EL0, x2 = 0xd51b_d040 | Rt; mrs x4, TPIDR_EL0.
        let msr = 0xd51b_d040 | 2;
        let mrs = 0xd53b_d040 | 4;
        let program = [movz64(0, 6), movz64(1, 7), mul, udiv, msr, mrs, svc(0)];
        let mut vm = machine(&program);
        vm.run(100);
        assert_eq!(vm.cpu.x[2], 42);
        assert_eq!(vm.cpu.x[3], 7);
        assert_eq!(vm.cpu.tpidr_el0, 42);
        assert_eq!(vm.cpu.x[4], 42);
    }

    #[test]
    fn ret_to_halt_address_stops() {
        let program = [RET];
        let mut vm = machine(&program);
        vm.cpu.x[30] = HALT_ADDRESS;
        let run = vm.run(10);
        assert_eq!(run.outcome, StepOutcome::Halted);
        assert!(vm.cpu.halted);
    }

    #[test]
    fn run_limit_is_respected() {
        // b . (branch to self): op=0 00101 imm26=0.
        let program = [0x1400_0000];
        let mut vm = machine(&program);
        let run = vm.run(1000);
        assert!(run.limit_reached);
        assert_eq!(run.instructions, 1000);
    }

    // ---- FP / NEON tests ----------------------------------------------
    // Encodings below were verified byte-for-byte against
    // `clang --target=aarch64-linux-gnu` for the mnemonic in each comment.

    fn f32_of(vm: &Interpreter, reg: usize) -> f32 {
        f32::from_bits(vm.cpu.v[reg] as u32)
    }
    fn f64_of(vm: &Interpreter, reg: usize) -> f64 {
        f64::from_bits(vm.cpu.v[reg] as u64)
    }

    #[test]
    fn fp_scalar_arithmetic() {
        // fmov s1, #2.0 ; fmov s2, #1.0 (imm) via program setup below.
        // s1 = 6.0, s2 = 3.0 preset; fadd s0,s1,s2; fsub s3,s1,s2;
        // fmul s4,s1,s2; fdiv s5,s1,s2; fmax s6,s1,s2; fmin s7,s1,s2.
        let program = [
            0x1e22_2820, // fadd s0, s1, s2
            0x1e22_3823, // fsub s3, s1, s2
            0x1e22_0824, // fmul s4, s1, s2
            0x1e22_1825, // fdiv s5, s1, s2
            0x1e22_4826, // fmax s6, s1, s2
            0x1e22_5827, // fmin s7, s1, s2
            svc(0),
        ];
        let mut vm = machine(&program);
        vm.cpu.v[1] = u128::from(6.0f32.to_bits());
        vm.cpu.v[2] = u128::from(3.0f32.to_bits());
        vm.run(100);
        assert_eq!(f32_of(&vm, 0), 9.0);
        assert_eq!(f32_of(&vm, 3), 3.0);
        assert_eq!(f32_of(&vm, 4), 18.0);
        assert_eq!(f32_of(&vm, 5), 2.0);
        assert_eq!(f32_of(&vm, 6), 6.0);
        assert_eq!(f32_of(&vm, 7), 3.0);
        // S writes zero the upper bits.
        assert_eq!(vm.cpu.v[0] >> 32, 0);
    }

    #[test]
    fn fp_immediate_and_double_ops() {
        // fmov s0, #1.0 ; fmov d1, #2.0 ; fmov d2, #0.5 (imm8 0x60);
        // fadd d0, d1, d2 ; fneg d3, d0 ; fabs s4, s5(preset -2.5);
        // fsqrt s6, s7(preset 16.0).
        let program = [
            0x1e2e_1000, // fmov s0, #1.0
            0x1e60_1001, // fmov d1, #2.0
            0x1e6c_1002, // fmov d2, #0.5
            0x1e62_2828, // fadd d8, d1, d2
            0x1e61_4103, // fneg d3, d8
            0x1e20_c0a4, // fabs s4, s5
            0x1e21_c0e6, // fsqrt s6, s7
            svc(0),
        ];
        let mut vm = machine(&program);
        vm.cpu.v[5] = u128::from((-2.5f32).to_bits());
        vm.cpu.v[7] = u128::from(16.0f32.to_bits());
        vm.run(100);
        assert_eq!(f32_of(&vm, 0), 1.0);
        assert_eq!(f64_of(&vm, 1), 2.0);
        assert_eq!(f64_of(&vm, 2), 0.5);
        assert_eq!(f64_of(&vm, 8), 2.5);
        assert_eq!(f64_of(&vm, 3), -2.5);
        assert_eq!(f32_of(&vm, 4), 2.5);
        assert_eq!(f32_of(&vm, 6), 4.0);
    }

    #[test]
    fn fp_compare_flags() {
        // fcmp s0, s1 with s0 < s1 -> N=1; then fcmp d0, #0.0 equal;
        // then unordered (NaN) -> C=1, V=1.
        let program = [
            0x1e21_2000, // fcmp s0, s1
            svc(0),
            0x1e60_2008, // fcmp d0, #0.0
            svc(0),
            0x1e21_2000, // fcmp s0, s1 (s0 = NaN now)
            svc(0),
        ];
        let mut vm = machine(&program);
        vm.cpu.v[0] = u128::from(1.0f32.to_bits());
        vm.cpu.v[1] = u128::from(2.0f32.to_bits());
        vm.run(100);
        assert!(vm.cpu.nzcv.n && !vm.cpu.nzcv.z && !vm.cpu.nzcv.c && !vm.cpu.nzcv.v);
        vm.cpu.v[0] = u128::from(0.0f64.to_bits());
        vm.run(100);
        assert!(!vm.cpu.nzcv.n && vm.cpu.nzcv.z && vm.cpu.nzcv.c && !vm.cpu.nzcv.v);
        vm.cpu.v[0] = u128::from(f32::NAN.to_bits());
        vm.run(100);
        assert!(!vm.cpu.nzcv.n && !vm.cpu.nzcv.z && vm.cpu.nzcv.c && vm.cpu.nzcv.v);
    }

    #[test]
    fn fp_conversions() {
        // x0 = -7; scvtf d0, x0; fcvt s1, d0; fcvt d2, s1;
        // fcvtzs w3, s1; fmov s4, w3; fmov w5, s4; ucvtf s6, x0(as u64 huge
        // is avoided: use w3) -> ucvtf s6, w3.
        let program = [
            0x9e62_0000, // scvtf d0, x0
            0x1e62_4001, // fcvt s1, d0
            0x1e22_c022, // fcvt d2, s1
            0x1e38_0023, // fcvtzs w3, s1
            0x1e27_0064, // fmov s4, w3
            0x1e26_0085, // fmov w5, s4
            0x1e23_0066, // ucvtf s6, w3
            svc(0),
        ];
        let mut vm = machine(&program);
        vm.cpu.x[0] = (-7i64) as u64;
        vm.run(100);
        assert_eq!(f64_of(&vm, 0), -7.0);
        assert_eq!(f32_of(&vm, 1), -7.0);
        assert_eq!(f64_of(&vm, 2), -7.0);
        assert_eq!(vm.cpu.x[3] as i32, -7);
        assert_eq!(vm.cpu.v[4] as u32, (-7i32) as u32);
        assert_eq!(vm.cpu.x[5] as i32, -7);
        assert_eq!(f32_of(&vm, 6), 4_294_967_289.0);
    }

    #[test]
    fn fp_convert_saturates_and_rounds() {
        // s0 = 1e30 -> fcvtzs x1, s0 saturates to i64::MAX;
        // s0 = NaN -> fcvtzu w2, s0 = 0; d0 = 2.5 -> fcvtns w3, d0 = 2
        // (ties to even); d0 = 2.5 -> fcvtps w4, d0 = 3.
        let program = [
            0x9e38_0001, // fcvtzs x1, s0
            svc(0),
            0x1e39_0002, // fcvtzu w2, s0
            svc(0),
            0x1e60_0003, // fcvtns w3, d0
            0x1e68_0004, // fcvtps w4, d0
            svc(0),
        ];
        let mut vm = machine(&program);
        vm.cpu.v[0] = u128::from(1e30f32.to_bits());
        vm.run(100);
        assert_eq!(vm.cpu.x[1], i64::MAX as u64);
        vm.cpu.v[0] = u128::from(f32::NAN.to_bits());
        vm.run(100);
        assert_eq!(vm.cpu.x[2], 0);
        vm.cpu.v[0] = u128::from(2.5f64.to_bits());
        vm.run(100);
        assert_eq!(vm.cpu.x[3], 2, "ties to even");
        assert_eq!(vm.cpu.x[4], 3, "round toward +inf");
    }

    #[test]
    fn fp_fused_and_select() {
        // s1=2, s2=3, s3=10: fmadd s0,s1,s2,s3 = 16; fmsub s4 = 10-6=4;
        // fnmadd s5 = -(10+6) = -16; fnmsub s6 = 6-10 = -4.
        // fcmp s1, s2 (less, N=1); fcsel s7, s1, s2, mi -> s1.
        let program = [
            0x1f02_0c20, // fmadd s0, s1, s2, s3
            0x1f02_8c24, // fmsub s4, s1, s2, s3
            0x1f22_0c25, // fnmadd s5, s1, s2, s3
            0x1f22_8c26, // fnmsub s6, s1, s2, s3
            0x1e22_2020, // fcmp s1, s2
            0x1e22_4c27, // fcsel s7, s1, s2, mi
            svc(0),
        ];
        let mut vm = machine(&program);
        vm.cpu.v[1] = u128::from(2.0f32.to_bits());
        vm.cpu.v[2] = u128::from(3.0f32.to_bits());
        vm.cpu.v[3] = u128::from(10.0f32.to_bits());
        vm.run(100);
        assert_eq!(f32_of(&vm, 0), 16.0);
        assert_eq!(f32_of(&vm, 4), 4.0);
        assert_eq!(f32_of(&vm, 5), -16.0);
        assert_eq!(f32_of(&vm, 6), -4.0);
        assert_eq!(f32_of(&vm, 7), 2.0);
    }

    #[test]
    fn fp_load_store() {
        // x0 = DATA; str d1, [x0, #8]; ldr d2, [x0, #8];
        // str q3, [x0]; ldr q4, [x0]; ldur s5, [x0, #-4] faults? No:
        // use x0 = DATA+16 for the unscaled check in a second phase.
        let program = [
            movz64(0, 0x2000),
            0xfd00_0401, // str d1, [x0, #8]
            0xfd40_0402, // ldr d2, [x0, #8]
            0xbd40_0c05, // ldr s5, [x0, #12]
            0x3d80_0003, // str q3, [x0]
            0x3dc0_0004, // ldr q4, [x0]
            svc(0),
        ];
        let mut vm = machine(&program);
        vm.cpu.v[1] = u128::from(3.25f64.to_bits());
        vm.cpu.v[3] = 0x0123_4567_89ab_cdef_0011_2233_4455_6677;
        vm.run(100);
        assert_eq!(f64_of(&vm, 2), 3.25);
        assert_eq!(vm.cpu.v[4], vm.cpu.v[3]);
        assert_eq!(
            f32_of(&vm, 5),
            f32::from_bits((3.25f64.to_bits() >> 32) as u32)
        );
        assert_eq!(vm.cpu.v[5] >> 32, 0);
    }

    #[test]
    fn fp_pair_and_indexed() {
        // stp d0, d1, [sp, #-16]! ; ldp d2, d3, [sp], #16 ;
        // ldr s4, [x0, x1] with x0=DATA, x1=4 after storing s0 there.
        let program = [
            0x6dbf_07e0, // stp d0, d1, [sp, #-16]!
            0x6cc1_0fe2, // ldp d2, d3, [sp], #16
            svc(0),
        ];
        let mut vm = machine(&program);
        vm.cpu.v[0] = u128::from(1.5f64.to_bits());
        vm.cpu.v[1] = u128::from((-0.5f64).to_bits());
        let sp_before = vm.cpu.sp;
        vm.run(100);
        assert_eq!(f64_of(&vm, 2), 1.5);
        assert_eq!(f64_of(&vm, 3), -0.5);
        assert_eq!(vm.cpu.sp, sp_before);
    }

    #[test]
    fn neon_movi_and_integer_add() {
        // movi v0.16b, #0x5a ; movi v1.4s, #0xff ; add v2.4s, v1.4s, v1.4s;
        // sub v3.16b, v0.16b, v0.16b ; and v4.16b, v0.16b, v1.16b
        let program = [
            0x4f02_e740, // movi v0.16b, #0x5a
            0x4f07_07e1, // movi v1.4s, #0xff
            0x4ea1_8422, // add v2.4s, v1.4s, v1.4s
            0x6e20_8403, // sub v3.16b, v0.16b, v0.16b
            0x4e21_1c04, // and v4.16b, v0.16b, v1.16b
            svc(0),
        ];
        let mut vm = machine(&program);
        vm.run(100);
        assert_eq!(vm.cpu.v[0], u128::from_le_bytes([0x5a; 16]));
        assert_eq!(get_lane(vm.cpu.v[2], 32, 0), 0x1fe);
        assert_eq!(get_lane(vm.cpu.v[2], 32, 3), 0x1fe);
        assert_eq!(vm.cpu.v[3], 0);
        assert_eq!(
            vm.cpu.v[4],
            u128::from_le_bytes([0x5a, 0, 0, 0].repeat(4).try_into().unwrap())
        );
    }

    #[test]
    fn neon_dup_ins_umov_ext() {
        // x0 = 7; dup v0.4s, w0 ; ins v0.s[1], w1 (w1=9) ; umov w2, v0.s[1];
        // dup v3.16b, v0.b[4] ; ext v4.16b, v0.16b, v3.16b, #5
        let program = [
            0x4e04_0c00, // dup v0.4s, w0
            0x4e0c_1c20, // ins v0.s[1], w1
            0x0e0c_3c02, // umov w2, v0.s[1]
            0x4e09_0403, // dup v3.16b, v0.b[4]
            0x6e03_2804, // ext v4.16b, v0.16b, v3.16b, #5
            svc(0),
        ];
        let mut vm = machine(&program);
        vm.cpu.x[0] = 7;
        vm.cpu.x[1] = 9;
        vm.run(100);
        assert_eq!(get_lane(vm.cpu.v[0], 32, 0), 7);
        assert_eq!(get_lane(vm.cpu.v[0], 32, 1), 9);
        assert_eq!(vm.cpu.x[2], 9);
        assert_eq!(vm.cpu.v[3], u128::from_le_bytes([9; 16]));
        // ext: bytes 5..16 of v0 (lane1 high bytes 0, lane2 = 7...) then v3.
        let ext = vm.cpu.v[4].to_le_bytes();
        assert_eq!(ext[0], 0);
        assert_eq!(ext[3], 7);
        assert_eq!(ext[11], 9);
    }

    #[test]
    fn neon_permute_and_fp_vector() {
        // v1 = [1,2,3,4] as .4s lanes, v2 = [5,6,7,8]:
        // zip1 v0.4s, v1.4s, v2.4s -> [1,5,2,6]
        // uzp1 v3.4s, v1.4s, v2.4s -> [1,3,5,7]
        // trn1 v4.4s, v1.4s, v2.4s -> [1,5,3,7]
        // fadd v5.4s, v6.4s, v7.4s with 1.0 and 2.0 lanes -> 3.0
        let program = [
            0x4e82_3820, // zip1 v0.4s, v1.4s, v2.4s
            0x4e82_1823, // uzp1 v3.4s, v1.4s, v2.4s
            0x4e82_2824, // trn1 v4.4s, v1.4s, v2.4s
            0x4e27_d4c5, // fadd v5.4s, v6.4s, v7.4s
            svc(0),
        ];
        let mut vm = machine(&program);
        let lanes = |values: [u32; 4]| -> u128 {
            let mut out = 0u128;
            for (i, value) in values.iter().enumerate() {
                out |= u128::from(*value) << (32 * i);
            }
            out
        };
        vm.cpu.v[1] = lanes([1, 2, 3, 4]);
        vm.cpu.v[2] = lanes([5, 6, 7, 8]);
        vm.cpu.v[6] = lanes([1.0f32.to_bits(); 4]);
        vm.cpu.v[7] = lanes([2.0f32.to_bits(); 4]);
        vm.run(100);
        assert_eq!(vm.cpu.v[0], lanes([1, 5, 2, 6]));
        assert_eq!(vm.cpu.v[3], lanes([1, 3, 5, 7]));
        assert_eq!(vm.cpu.v[4], lanes([1, 5, 3, 7]));
        assert_eq!(vm.cpu.v[5], lanes([3.0f32.to_bits(); 4]));
    }

    #[test]
    fn neon_movi_2d_and_logical() {
        // movi v0.2d, #0x00ff00ff00ff00ff (imm8 0x55) ;
        // eor v1.16b, v0.16b, v0.16b ; orr v2.16b, v0.16b, v1.16b
        let program = [
            0x6f02_e6a0, // movi v0.2d, #0x00ff00ff00ff00ff
            0x6e20_1c01, // eor v1.16b, v0.16b, v0.16b
            0x4ea1_1c02, // orr v2.16b, v0.16b, v1.16b
            svc(0),
        ];
        let mut vm = machine(&program);
        vm.run(100);
        assert_eq!(vm.cpu.v[0], 0x00ff_00ff_00ff_00ff_00ff_00ff_00ff_00ff);
        assert_eq!(vm.cpu.v[1], 0);
        assert_eq!(vm.cpu.v[2], vm.cpu.v[0]);
    }

    #[test]
    fn exclusive_success_then_failure() {
        // ldxr x0,[x1]; add x0,x0,#1; stxr w2,x0,[x1]; stxr w3,x0,[x1]
        // Second STXR must fail: the first consumed the monitor.
        let program = [0xc85f_7c20, 0x9100_0400, 0xc802_7c20, 0xc803_7c20, svc(0)];
        let mut vm = machine(&program);
        vm.memory.write_int(DATA, 8, 41).expect("seed");
        vm.cpu.x[1] = DATA;
        vm.run(100);
        assert_eq!(vm.cpu.x[0], 42);
        assert_eq!(vm.cpu.x[2], 0, "first stxr succeeds");
        assert_eq!(vm.cpu.x[3], 1, "second stxr fails");
        assert_eq!(vm.memory.read_int(DATA, 8).expect("read"), 42);
    }

    #[test]
    fn exclusive_byte_clrex_and_acquire_release() {
        // ldxrb w0,[x1]; clrex; stxrb w2,w0,[x1] (fails);
        // ldaxrb w0,[x1]; movz w0,#7; stlxrb w3,w0,[x1] (succeeds)
        let program = [
            0x085f_7c20, // ldxrb w0, [x1]
            0xd503_3f5f, // clrex
            0x0802_7c20, // stxrb w2, w0, [x1]
            0x085f_fc20, // ldaxrb w0, [x1]
            0x5280_00e0, // movz w0, #7
            0x0803_fc20, // stlxrb w3, w0, [x1]
            svc(0),
        ];
        let mut vm = machine(&program);
        vm.memory.write_int(DATA, 1, 0xab).expect("seed");
        vm.cpu.x[1] = DATA;
        vm.run(100);
        assert_eq!(vm.cpu.x[2], 1, "clrex makes stxrb fail");
        assert_eq!(vm.cpu.x[3], 0, "stlxrb after ldaxrb succeeds");
        assert_eq!(vm.memory.read_int(DATA, 1).expect("read"), 7);
    }

    #[test]
    fn exclusive_pair_and_casp() {
        // ldxp x0,x1,[x2]; stxp w3,x0,x1,[x2]; stxp w4,x0,x1,[x2] (fails)
        let program = [0xc87f_0440, 0xc823_0440, 0xc824_0440, svc(0)];
        let mut vm = machine(&program);
        vm.memory.write_int(DATA, 8, 11).expect("seed");
        vm.memory.write_int(DATA + 8, 8, 22).expect("seed");
        vm.cpu.x[2] = DATA;
        vm.run(100);
        assert_eq!((vm.cpu.x[0], vm.cpu.x[1]), (11, 22));
        assert_eq!(vm.cpu.x[3], 0);
        assert_eq!(vm.cpu.x[4], 1);

        // casp x0,x1,x2,x3,[x4]: expected (11,22) matches, writes (33,44)
        // and x0/x1 keep the old pair. Second casp with same expected
        // registers now fails and reloads the current pair.
        let program = [0x4820_7c82, 0x4820_7c82, svc(0)];
        let mut vm = machine(&program);
        vm.memory.write_int(DATA, 8, 11).expect("seed");
        vm.memory.write_int(DATA + 8, 8, 22).expect("seed");
        vm.cpu.x[0] = 11;
        vm.cpu.x[1] = 22;
        vm.cpu.x[2] = 33;
        vm.cpu.x[3] = 44;
        vm.cpu.x[4] = DATA;
        vm.run(100);
        assert_eq!(vm.memory.read_int(DATA, 8).expect("read"), 33);
        assert_eq!(vm.memory.read_int(DATA + 8, 8).expect("read"), 44);
        assert_eq!((vm.cpu.x[0], vm.cpu.x[1]), (33, 44), "failed casp reloads");
    }

    #[test]
    fn cas_failure_reloads_expected() {
        // cas x0,x1,[x2] with x0=9, mem=10: fails, x0:=10, mem unchanged.
        // cas x0,x1,[x2] again: now matches, mem:=20, x0:=10 (old).
        let program = [0xc8a0_7c41, 0xc8e0_fc41, svc(0)]; // cas, casal
        let mut vm = machine(&program);
        vm.memory.write_int(DATA, 8, 10).expect("seed");
        vm.cpu.x[0] = 9;
        vm.cpu.x[1] = 20;
        vm.cpu.x[2] = DATA;
        vm.run(100);
        assert_eq!(vm.cpu.x[0], 10);
        assert_eq!(vm.memory.read_int(DATA, 8).expect("read"), 20);

        // Byte CAS only touches one byte.
        let program = [0x08a0_7c41, svc(0)]; // casb w0, w1, [x2]
        let mut vm = machine(&program);
        vm.memory
            .write_int(DATA, 8, 0x1122_3344_5566_7788)
            .expect("seed");
        vm.cpu.x[0] = 0x88;
        vm.cpu.x[1] = 0x99;
        vm.cpu.x[2] = DATA;
        vm.run(100);
        assert_eq!(vm.cpu.x[0], 0x88);
        assert_eq!(
            vm.memory.read_int(DATA, 8).expect("read"),
            0x1122_3344_5566_7799
        );
    }

    #[test]
    fn lse_read_modify_write() {
        // mem=0b1010; ldadd x0,x1,[x2] (x0=5: mem=15, x1=10);
        // stadd x0,[x2] (mem=20); ldclr x0,x3,[x2] (mem=20&~5=16, x3=20);
        // ldset x0,x4,[x2] (mem=21, x4=16); swp x0,x5,[x2] (mem=5, x5=21)
        let program = [
            0xf820_0041, // ldadd x0, x1, [x2]
            0xf820_005f, // stadd x0, [x2]
            0xf820_1043, // ldclr x0, x3, [x2]
            0xf820_3044, // ldset x0, x4, [x2]
            0xf820_8045, // swp x0, x5, [x2]
            svc(0),
        ];
        let mut vm = machine(&program);
        vm.memory.write_int(DATA, 8, 10).expect("seed");
        vm.cpu.x[0] = 5;
        vm.cpu.x[2] = DATA;
        vm.run(100);
        assert_eq!(vm.cpu.x[1], 10);
        assert_eq!(vm.cpu.x[3], 20);
        assert_eq!(vm.cpu.x[4], 16);
        assert_eq!(vm.cpu.x[5], 21);
        assert_eq!(vm.memory.read_int(DATA, 8).expect("read"), 5);

        // Signed/unsigned min-max and byte form.
        // mem=-3 (byte 0xfd); ldsmaxb w0,w1,[x2] with w0=2 -> mem=2, w1=0xfd
        // lduminb w0,w3,[x2] with w0=9 -> mem stays 2, w3=2
        let program = [0x3820_4041, 0x3820_7043, svc(0)];
        let mut vm = machine(&program);
        vm.memory.write_int(DATA, 1, 0xfd).expect("seed");
        vm.cpu.x[0] = 2;
        vm.cpu.x[2] = DATA;
        vm.run(100);
        assert_eq!(vm.cpu.x[1], 0xfd);
        assert_eq!(vm.cpu.x[3], 2);
        assert_eq!(vm.memory.read_int(DATA, 1).expect("read"), 2);
    }

    #[test]
    fn conditional_select_and_compare() {
        // cmp x0,x1 (5,5 -> EQ); csel x3,x1,x2,eq (=5); csel x8,x1,x2,ne (=9);
        // csinc x4,x1,x2,ne (cond false: x2+1=10); csinv x5,x1,x2,ne (!9);
        // csneg x6,x1,x2,ne (-9); cset x7,eq (=1)
        let program = [
            0xeb01_001f, // cmp x0, x1
            0x9a82_0023, // csel x3, x1, x2, eq
            0x9a82_1028, // csel x8, x1, x2, ne
            0x9a82_1424, // csinc x4, x1, x2, ne
            0xda82_1025, // csinv x5, x1, x2, ne
            0xda82_1426, // csneg x6, x1, x2, ne
            0x9a9f_17e7, // cset x7, eq
            svc(0),
        ];
        let mut vm = machine(&program);
        vm.cpu.x[0] = 5;
        vm.cpu.x[1] = 5;
        vm.cpu.x[2] = 9;
        vm.run(100);
        assert_eq!(vm.cpu.x[3], 5);
        assert_eq!(vm.cpu.x[8], 9);
        assert_eq!(vm.cpu.x[4], 10);
        assert_eq!(vm.cpu.x[5], !9);
        assert_eq!(vm.cpu.x[6], (-9i64) as u64);
        assert_eq!(vm.cpu.x[7], 1);

        // ccmp taken: cmp x0,x1 (EQ), ccmp x0,x2,#5,eq -> flags of 5-9.
        // ccmp not taken: ccmp x0,#7,#9,ne -> NZCV := 0b1001.
        let program = [
            0xeb01_001f, // cmp x0, x1
            0xfa42_0005, // ccmp x0, x2, #5, eq
            svc(0),
        ];
        let mut vm = machine(&program);
        vm.cpu.x[0] = 5;
        vm.cpu.x[1] = 5;
        vm.cpu.x[2] = 9;
        vm.run(100);
        assert!(vm.cpu.nzcv.n && !vm.cpu.nzcv.z && !vm.cpu.nzcv.c && !vm.cpu.nzcv.v);

        let program = [
            0xeb01_001f, // cmp x0, x1
            0xfa47_1809, // ccmp x0, #7, #9, ne
            svc(0),
        ];
        let mut vm = machine(&program);
        vm.cpu.x[0] = 5;
        vm.cpu.x[1] = 5;
        vm.run(100);
        assert!(vm.cpu.nzcv.n && !vm.cpu.nzcv.z && !vm.cpu.nzcv.c && vm.cpu.nzcv.v);
    }

    #[test]
    fn barriers_and_crc32() {
        // dmb sy; dsb sy; isb; crc32b w0,w1,w2; crc32x w3,w4,x5;
        // crc32cb w6,w7,w8; crc32cw w9,w10,w11
        let program = [
            0xd503_3fbf, // dmb sy
            0xd503_3f9f, // dsb sy
            0xd503_3fdf, // isb
            0x1ac2_4020, // crc32b w0, w1, w2
            0x9ac5_4c83, // crc32x w3, w4, x5
            0x1ac8_50e6, // crc32cb w6, w7, w8
            0x1acb_5949, // crc32cw w9, w10, w11
            svc(0),
        ];
        let mut vm = machine(&program);
        vm.cpu.x[1] = 0; // crc seed
        vm.cpu.x[2] = 1; // one data byte
        vm.cpu.x[4] = 0xffff_ffff;
        vm.cpu.x[5] = 0x3837_3635_3433_3231; // "12345678" little-endian
        vm.cpu.x[7] = 0;
        vm.cpu.x[8] = 1;
        vm.cpu.x[10] = 0xffff_ffff;
        vm.cpu.x[11] = 0x3433_3231; // "1234"
        vm.run(100);
        assert_eq!(vm.cpu.x[0], 0x7707_3096);
        assert_eq!(vm.cpu.x[3], 0x651f_2550);
        assert_eq!(vm.cpu.x[6], 0xf26b_8303);
        assert_eq!(vm.cpu.x[9], 0x09c5_0b11);
    }
}
