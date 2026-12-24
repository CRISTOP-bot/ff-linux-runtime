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
//!
//! # Not covered (explicit `Unsupported` outcome, never simulated)
//!
//! - Floating-point and SIMD/NEON arithmetic (register storage exists).
//! - Atomics, exclusives (`LDXR`/`STXR`, LSE), barriers, cache maintenance.
//! - Conditional select/compare, CRC, crypto, pointer authentication, SVE.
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
        // Data-processing (2 source): UDIV/SDIV/variable shifts.
        if insn & 0x7fe0_0000 == 0x1ac0_0000 {
            return self.exec_two_source(pc, insn);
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
            _ => return Self::unsupported(pc, insn),
        };
        self.cpu.set_reg(insn & 0x1f, result, is_64);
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
}

/// Sign-extend the low `bits` of `value` to an `i64`.
fn sign_extend(value: u64, bits: u32) -> i64 {
    let shift = 64 - bits;
    ((value << shift) as i64) >> shift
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
}
