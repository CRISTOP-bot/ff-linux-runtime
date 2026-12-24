//! Prototype AArch64 -> x86_64 block JIT.
//!
//! The interpreter in `ff-aarch64` is the semantic reference (~50 MIPS).
//! This crate translates basic blocks of guest AArch64 code to native
//! x86_64, caches them by guest pc, and falls back to the interpreter for
//! any instruction outside the translated subset. Fallback is exact: a
//! block ends *before* an unsupported instruction and the dispatcher hands
//! that pc to the interpreter, so semantics never diverge.
//!
//! # Design
//!
//! - Guest state lives in [`ff_aarch64::Cpu`]; before a block runs it is
//!   copied into a `#[repr(C)]` state struct whose layout the generated
//!   code knows, and copied back afterwards.
//! - Register allocation is per block: the most-used guest registers
//!   (x0..x30, sp) are pinned to x86_64 registers
//!   (rax, rcx, rdx, rbx, rbp, rsi, rdi, r8, r9, r10), loaded in the
//!   prologue and stored back in the epilogue on every exit path.
//!   r11/r12 are scratch, rcx is the back-edge budget counter, r13 holds
//!   materialized NZCV packed one flag per byte (N=bit0, Z=bit8, C=bit16,
//!   V=bit24), r14 holds the guest-RAM host
//!   bias (`host_ptr - guest_base`), r15 points at the state struct.
//! - Flag-setting instructions materialize NZCV into r13 immediately
//!   (x86 CF is borrow for subtraction, ARM C is not-borrow, so SUB/CMP
//!   use `setnc`). `B.cond` tests r13, so flags survive any intervening
//!   instruction exactly as on ARM.
//! - Guest memory for JIT loads/stores is one flat RAM region owned by
//!   [`Jit`]. Every access is range-checked in generated code; out of
//!   range exits to the dispatcher as a fault at the exact pc, before any
//!   architectural state of that instruction is committed.
//! - Code buffers are `mmap`ed RW, filled, then `mprotect`ed RX (W^X).
//!   One mapping per block; [`Jit::clear_cache`] unmaps them all. Guest
//!   code that modifies itself must clear the cache (no SMC detection in
//!   this prototype).
//! - Internal backward branches jump inside the block (loops stay native)
//!   with a budget counter checked on the back edge so `run` stays
//!   bounded. Forward branches and calls exit to the dispatcher, which
//!   compiles the target block on demand.
//!
//! # Translated subset
//!
//! NOP/HINT, MOVZ/MOVN/MOVK, ADR/ADRP, ADD/SUB immediate and shifted
//! register (32/64, with/without flags), AND/ORR/EOR/ANDS register and
//! bitmask immediate, MADD/MSUB (incl. MUL), UBFM (incl. LSL/LSR/UXT
//! aliases), SBFM ASR/SXT aliases, EXTR, CMP/CMN, B/BL/BR/BLR/RET,
//! B.cond, CBZ/CBNZ, TBZ/TBNZ, LDR/STR unsigned immediate (8/16/32/64,
//! signed loads included). Everything else (FP/SIMD, SVC, atomics,
//! pairs, ...) falls back to the interpreter instruction by instruction.
//!
//! Only x86_64 Linux executes native code; elsewhere [`Jit::run`]
//! returns [`JitOutcome::UnsupportedPlatform`].

use ff_aarch64::{Cpu, Interpreter, Memory, Nzcv, Permissions, StepOutcome, HALT_ADDRESS};
use std::collections::HashMap;

/// Why a [`Jit::run`] call stopped.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum JitOutcome {
    /// Guest branched to the halt sentinel.
    Halted,
    /// `SVC #imm` executed via interpreter fallback; pc is past it.
    TrapSvc { imm: u16, pc: u64 },
    /// `BRK #imm` executed via interpreter fallback.
    Breakpoint { imm: u16, pc: u64 },
    /// Instruction outside both the JIT subset and the interpreter.
    Unsupported { pc: u64, encoding: u32 },
    /// Guest memory fault (fetch or JIT load/store range check).
    MemoryFault { pc: u64 },
    /// Instruction budget exhausted with the guest still runnable.
    LimitReached,
    /// JIT execution is only implemented on x86_64 Linux.
    UnsupportedPlatform,
}

/// Result of a bounded run. `instructions` is exact for straight-line
/// blocks and fallback steps; for blocks with internal loops it is an
/// estimate derived from the back-edge budget counter.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunResult {
    pub outcome: JitOutcome,
    pub instructions: u64,
}

/// Dispatcher counters.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Stats {
    pub blocks_compiled: u64,
    pub blocks_executed: u64,
    pub fallbacks: u64,
    pub instructions: u64,
}

const MAX_BLOCK_INSNS: usize = 64;

// ---------------------------------------------------------------------------
// State struct shared with generated code. Offsets are part of the ABI
// between this file's compiler and its code generator; do not reorder.
// ---------------------------------------------------------------------------
#[repr(C)]
#[derive(Clone)]
struct JitState {
    x: [u64; 31],  // 0
    sp: u64,       // 248
    pc: u64,       // 256
    nzcv: u32,     // 264
    _pad: u32,     // 268
    next_pc: u64,  // 272
    reason: u32,   // 280
    _pad2: u32,    // 284
    executed: u64, // 288
    counter: i64,  // 296
    ram_bias: u64, // 304
    tmp: [u8; 8],  // 312
}
const OFF_X: i32 = 0;
const OFF_SP: i32 = 248;
const OFF_NZCV: i32 = 264;
const OFF_NEXT_PC: i32 = 272;
const OFF_REASON: i32 = 280;
const OFF_EXECUTED: i32 = 288;
const OFF_COUNTER: i32 = 296;
const OFF_RAM_BIAS: i32 = 304;
const OFF_TMP: i32 = 312;

const REASON_NEXT_PC: u32 = 0;
const REASON_FAULT: u32 = 1;
const REASON_BUDGET: u32 = 2;

impl JitState {
    fn new() -> Self {
        Self {
            x: [0; 31],
            sp: 0,
            pc: 0,
            nzcv: 0,
            _pad: 0,
            next_pc: 0,
            reason: REASON_NEXT_PC,
            _pad2: 0,
            executed: 0,
            counter: 0,
            ram_bias: 0,
            tmp: [0; 8],
        }
    }
    fn load_cpu(&mut self, cpu: &Cpu) {
        self.x = cpu.x;
        self.sp = cpu.sp;
        self.pc = cpu.pc;
        // Packed NZCV for generated code: N=bit0, Z=bit8, C=bit16, V=bit24
        // (one byte each, so materializing flags is 4x setcc + 1 load).
        self.nzcv = u32::from(cpu.nzcv.n)
            | u32::from(cpu.nzcv.z) << 8
            | u32::from(cpu.nzcv.c) << 16
            | u32::from(cpu.nzcv.v) << 24;
    }
    fn store_cpu(&self, cpu: &mut Cpu) {
        cpu.x = self.x;
        cpu.sp = self.sp;
        cpu.nzcv = Nzcv {
            n: self.nzcv & 1 == 1,
            z: self.nzcv >> 8 & 1 == 1,
            c: self.nzcv >> 16 & 1 == 1,
            v: self.nzcv >> 24 & 1 == 1,
        };
    }
}

/// The JIT dispatcher: guest CPU + flat RAM + block cache.
pub struct Jit {
    cpu: Cpu,
    ram_base: u64,
    ram: Vec<u8>,
    state: Box<JitState>,
    cache: HashMap<u64, Block>,
    stats: Stats,
}

struct Block {
    #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
    code: exec::CodeBuffer,
    insns: usize,
    has_back_edge: bool,
}

impl Jit {
    /// Create a JIT over a flat guest RAM region `[ram_base, ram_base+len)`.
    #[must_use]
    pub fn new(cpu: Cpu, ram_base: u64, ram: Vec<u8>) -> Self {
        Self {
            cpu,
            ram_base,
            ram,
            state: Box::new(JitState::new()),
            cache: HashMap::new(),
            stats: Stats::default(),
        }
    }

    /// Convenience constructor: RAM of `ram_size` bytes at `ram_base`
    /// with `program` (AArch64 words) loaded at the start.
    #[must_use]
    pub fn with_program(cpu: Cpu, ram_base: u64, program: &[u32], ram_size: usize) -> Self {
        let mut ram = vec![0u8; ram_size];
        for (i, insn) in program.iter().enumerate() {
            ram[i * 4..i * 4 + 4].copy_from_slice(&insn.to_le_bytes());
        }
        Self::new(cpu, ram_base, ram)
    }

    #[must_use]
    pub fn cpu(&self) -> &Cpu {
        &self.cpu
    }
    pub fn cpu_mut(&mut self) -> &mut Cpu {
        &mut self.cpu
    }
    #[must_use]
    pub fn ram(&self) -> &[u8] {
        &self.ram
    }
    pub fn ram_mut(&mut self) -> &mut [u8] {
        &mut self.ram
    }
    #[must_use]
    pub fn ram_base(&self) -> u64 {
        self.ram_base
    }
    #[must_use]
    pub fn stats(&self) -> Stats {
        self.stats
    }
    /// Drop all compiled blocks (required after guest self-modifying code
    /// or after rewriting RAM that contains code).
    pub fn clear_cache(&mut self) {
        self.cache.clear();
    }

    fn fetch(&self, pc: u64) -> Option<u32> {
        if pc % 4 != 0 {
            return None;
        }
        let off = pc.checked_sub(self.ram_base)? as usize;
        let bytes = self.ram.get(off..off + 4)?;
        Some(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
    }

    /// Execute up to roughly `max_instructions` guest instructions.
    pub fn run(&mut self, max_instructions: u64) -> RunResult {
        #[cfg(not(all(target_arch = "x86_64", target_os = "linux")))]
        {
            let _ = max_instructions;
            return RunResult {
                outcome: JitOutcome::UnsupportedPlatform,
                instructions: 0,
            };
        }
        #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
        self.run_native(max_instructions)
    }

    #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
    fn run_native(&mut self, max_instructions: u64) -> RunResult {
        let mut done: u64 = 0;
        loop {
            if self.cpu.halted || self.cpu.pc == HALT_ADDRESS {
                self.cpu.halted = true;
                return RunResult {
                    outcome: JitOutcome::Halted,
                    instructions: done,
                };
            }
            if done >= max_instructions {
                return RunResult {
                    outcome: JitOutcome::LimitReached,
                    instructions: done,
                };
            }
            let pc = self.cpu.pc;
            if self.fetch(pc).is_none() {
                return RunResult {
                    outcome: JitOutcome::MemoryFault { pc },
                    instructions: done,
                };
            }
            if !self.cache.contains_key(&pc) {
                if let Some(block) = self.compile_block(pc) {
                    self.stats.blocks_compiled += 1;
                    self.cache.insert(pc, block);
                } else {
                    // First instruction is outside the JIT subset:
                    // exact interpreter fallback for one step.
                    self.stats.fallbacks += 1;
                    match self.fallback_step() {
                        Ok(()) => {
                            done += 1;
                            self.stats.instructions += 1;
                            continue;
                        }
                        Err(outcome) => {
                            return RunResult {
                                outcome,
                                instructions: done + 1,
                            }
                        }
                    }
                }
            }
            let (insns, has_back_edge) = {
                let b = &self.cache[&pc];
                (b.insns, b.has_back_edge)
            };
            let remaining = max_instructions - done;
            self.state.load_cpu(&self.cpu);
            self.state.ram_bias = (self.ram.as_ptr() as u64).wrapping_sub(self.ram_base);
            self.state.counter = i64::try_from(remaining / insns.max(1) as u64)
                .unwrap_or(i64::MAX)
                .max(1);
            self.state.reason = REASON_NEXT_PC;
            self.state.executed = 0;
            let counter_start = self.state.counter;
            // SAFETY: the block was emitted by this crate's compiler for
            // exactly this state layout; it only reads/writes the state
            // struct, the range-checked guest RAM, and its own stack
            // frame, and returns via the epilogue on every path.
            unsafe {
                let entry = self.cache[&pc].code.entry();
                entry(&mut *self.state);
            }
            self.state.store_cpu(&mut self.cpu);
            self.cpu.pc = self.state.next_pc;
            self.stats.blocks_executed += 1;
            let mut executed = self.state.executed;
            if has_back_edge {
                let back_edges = (counter_start - self.state.counter).max(0) as u64;
                executed += back_edges.saturating_mul(insns as u64);
            }
            executed = executed.max(1);
            done += executed;
            self.stats.instructions += executed;
            if self.state.reason == REASON_FAULT {
                return RunResult {
                    outcome: JitOutcome::MemoryFault { pc: self.cpu.pc },
                    instructions: done,
                };
            }
        }
    }

    /// One exact interpreter step over a copy of the flat RAM, writing
    /// CPU and RAM back afterwards. Correct but slow; only used for
    /// instructions outside the JIT subset.
    fn fallback_step(&mut self) -> Result<(), JitOutcome> {
        let mut memory = Memory::new();
        memory
            .map_bytes(self.ram_base, self.ram.clone(), Permissions::RWX)
            .map_err(|_| JitOutcome::MemoryFault { pc: self.cpu.pc })?;
        let mut interp = Interpreter::new(self.cpu.clone(), memory);
        let outcome = interp.step();
        self.cpu = interp.cpu.clone();
        let _ = interp.memory.read_bytes(self.ram_base, &mut self.ram);
        match outcome {
            StepOutcome::Executed => Ok(()),
            StepOutcome::Halted => Err(JitOutcome::Halted),
            StepOutcome::TrapSvc { imm, pc } => Err(JitOutcome::TrapSvc { imm, pc }),
            StepOutcome::Breakpoint { imm, pc } => Err(JitOutcome::Breakpoint { imm, pc }),
            StepOutcome::Unsupported { pc, encoding } => {
                Err(JitOutcome::Unsupported { pc, encoding })
            }
            StepOutcome::MemoryFault(e) => Err(JitOutcome::MemoryFault { pc: e.address }),
        }
    }

    #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
    fn compile_block(&self, start_pc: u64) -> Option<Block> {
        let mut insns: Vec<(u64, u32)> = Vec::new();
        let mut pc = start_pc;
        while insns.len() < MAX_BLOCK_INSNS {
            let insn = self.fetch(pc)?;
            if !is_supported(insn) {
                break;
            }
            insns.push((pc, insn));
            pc += 4;
            if is_branch(insn) {
                break;
            }
        }
        if insns.is_empty() {
            return None;
        }
        let compiled = compiler::compile(&insns, self.ram_base, self.ram.len() as u64);
        let code = exec::CodeBuffer::new(&compiled.bytes)?;
        Some(Block {
            code,
            insns: insns.len(),
            has_back_edge: compiled.has_back_edge,
        })
    }
}

// ---------------------------------------------------------------------------
// Instruction classification (shared by block formation and the compiler).
// ---------------------------------------------------------------------------
fn is_branch(insn: u32) -> bool {
    insn & 0x7c00_0000 == 0x1400_0000 // B/BL
        || insn & 0xff00_0010 == 0x5400_0000 // B.cond
        || insn & 0x7e00_0000 == 0x3400_0000 // CBZ/CBNZ
        || insn & 0x7e00_0000 == 0x3600_0000 // TBZ/TBNZ
        || matches!(insn & 0xffff_fc1f, 0xd61f_0000 | 0xd63f_0000 | 0xd65f_0000)
    // BR/BLR/RET
}

fn is_supported(insn: u32) -> bool {
    let sf = insn >> 31 == 1;
    // NOP / HINT space.
    if insn & 0xffff_f01f == 0xd503_201f {
        return true;
    }
    // MOVZ/MOVN/MOVK (opc != 01; hw must be valid for width).
    if insn & 0x1f80_0000 == 0x1280_0000 {
        let opc = insn >> 29 & 3;
        let hw = insn >> 21 & 3;
        return opc != 1 && (sf || hw < 2);
    }
    // ADR/ADRP.
    if insn & 0x1f00_0000 == 0x1000_0000 {
        return true;
    }
    // ADD/SUB immediate.
    if insn & 0x1f80_0000 == 0x1100_0000 {
        return true;
    }
    // ADD/SUB shifted register (shift type ROR is reserved here).
    if insn & 0x1f20_0000 == 0x0b00_0000 {
        let shift = insn >> 22 & 3;
        let imm6 = insn >> 10 & 0x3f;
        return shift != 3 && (sf || imm6 < 32);
    }
    // Logical shifted register.
    if insn & 0x1f00_0000 == 0x0a00_0000 {
        let shift = insn >> 22 & 3;
        let imm6 = insn >> 10 & 0x3f;
        return shift != 3 && (sf || imm6 < 32);
    }
    // Logical immediate (N must match width).
    if insn & 0x1f80_0000 == 0x1200_0000 {
        let n = insn >> 22 & 1 == 1;
        return n == sf && decode_bitmask(sf, n, insn >> 16 & 0x3f, insn >> 10 & 0x3f).is_some();
    }
    // MADD/MSUB.
    if insn & 0x7fe0_0000 == 0x1b00_0000 {
        return true;
    }
    // UBFM.
    if insn & 0x7f80_0000 == 0x5300_0000 {
        let n = insn >> 22 & 1 == 1;
        return n == sf;
    }
    // SBFM: only ASR (imms == width-1) and SXT (immr == 0) aliases.
    if insn & 0x7f80_0000 == 0x1300_0000 {
        let n = insn >> 22 & 1 == 1;
        let immr = insn >> 16 & 0x3f;
        let imms = insn >> 10 & 0x3f;
        let width = if sf { 64 } else { 32 };
        return n == sf && (imms == width - 1 || immr == 0);
    }
    // EXTR.
    if insn & 0x7fe0_0000 == 0x1380_0000 {
        let n = insn >> 22 & 1 == 1;
        return n == sf;
    }
    // LDR/STR unsigned immediate.
    if insn & 0x3f00_0000 == 0x3900_0000 {
        let size = insn >> 30 & 3;
        let opc = insn >> 22 & 3;
        // opc 11 = sign-extend to 32 bits, only for size < 3.
        return !(opc == 3 && size == 3);
    }
    is_branch(insn)
}

/// AArch64 `DecodeBitMasks`: returns the replicated bitmask immediate.
fn decode_bitmask(is_64: bool, n: bool, immr: u32, imms: u32) -> Option<u64> {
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
        return None;
    }
    let size = 1u32 << len;
    let s = imms & levels;
    let r = immr & levels;
    let element = if s == 63 {
        u64::MAX
    } else {
        (1u64 << (s + 1)) - 1
    };
    let rotated = element.rotate_right(r % size.max(1));
    let mut result = 0u64;
    let mut shift = 0;
    while shift < 64 {
        result |= rotated << shift;
        shift += size;
    }
    if is_64 {
        Some(result)
    } else {
        Some(result & 0xffff_ffff)
    }
}

// ---------------------------------------------------------------------------
// Executable code buffers (W^X).
// ---------------------------------------------------------------------------
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
mod exec {
    use std::ffi::c_void;

    // libc entry points; linking against the system libc is the standard
    // way to reach mmap without extra crates.
    extern "C" {
        fn mmap(
            addr: *mut c_void,
            len: usize,
            prot: i32,
            flags: i32,
            fd: i32,
            offset: i64,
        ) -> *mut c_void;
        fn mprotect(addr: *mut c_void, len: usize, prot: i32) -> i32;
        fn munmap(addr: *mut c_void, len: usize) -> i32;
    }
    const PROT_READ: i32 = 1;
    const PROT_WRITE: i32 = 2;
    const PROT_EXEC: i32 = 4;
    const MAP_PRIVATE: i32 = 0x02;
    const MAP_ANONYMOUS: i32 = 0x20;

    pub struct CodeBuffer {
        ptr: *mut u8,
        len: usize,
    }

    // SAFETY: the buffer is owned exclusively; generated code is only
    // entered through &self while the dispatcher holds &mut Jit, so no
    // concurrent execution or mutation is possible through this API.
    unsafe impl Send for CodeBuffer {}

    impl CodeBuffer {
        pub fn new(bytes: &[u8]) -> Option<Self> {
            let len = bytes.len().max(4096).next_multiple_of(4096);
            // SAFETY: anonymous private mapping, no file; length > 0.
            let ptr = unsafe {
                mmap(
                    std::ptr::null_mut(),
                    len,
                    PROT_READ | PROT_WRITE,
                    MAP_PRIVATE | MAP_ANONYMOUS,
                    -1,
                    0,
                )
            };
            if ptr.is_null() || ptr as isize == -1 {
                return None;
            }
            let ptr = ptr.cast::<u8>();
            // SAFETY: ptr..ptr+len is our fresh RW mapping; bytes fits.
            unsafe {
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr, bytes.len());
                // W^X: drop write permission before anyone executes it.
                if mprotect(ptr.cast(), len, PROT_READ | PROT_EXEC) != 0 {
                    munmap(ptr.cast(), len);
                    return None;
                }
            }
            Some(Self { ptr, len })
        }

        pub fn entry(&self) -> unsafe extern "C" fn(*mut super::JitState) {
            // SAFETY: ptr holds code emitted by this crate's compiler,
            // whose entry follows the System V AMD64 ABI with the state
            // pointer in RDI and preserves callee-saved registers.
            unsafe { std::mem::transmute(self.ptr) }
        }
    }

    impl Drop for CodeBuffer {
        fn drop(&mut self) {
            // SAFETY: ptr/len are exactly the mapping from `new`, unmapped
            // once here; no generated code can be running because the
            // dispatcher only executes blocks while holding &mut Jit.
            unsafe {
                munmap(self.ptr.cast(), self.len);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// x86_64 emitter.
// ---------------------------------------------------------------------------
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
mod x86 {
    use std::collections::HashMap;

    pub const RAX: u8 = 0;
    pub const RCX: u8 = 1;
    pub const RDX: u8 = 2;
    pub const RBX: u8 = 3;
    pub const RBP: u8 = 5;
    pub const RSI: u8 = 6;
    pub const RDI: u8 = 7;
    pub const R8: u8 = 8;
    pub const R9: u8 = 9;
    pub const R10: u8 = 10;
    pub const SCRATCH2: u8 = 11; // r11
    pub const SCRATCH1: u8 = 12; // r12
    pub const NZCV_REG: u8 = 13; // r13
    pub const RAM_BIAS_REG: u8 = 14; // r14
    pub const STATE_REG: u8 = 15; // r15

    pub struct Emitter {
        pub bytes: Vec<u8>,
        labels: HashMap<u32, usize>,
        fixups: Vec<(usize, u32)>, // rel32 field position -> label
        next_label: u32,
    }

    impl Emitter {
        pub fn new() -> Self {
            Self {
                bytes: Vec::with_capacity(1024),
                labels: HashMap::new(),
                fixups: Vec::new(),
                next_label: 0,
            }
        }
        pub fn new_label(&mut self) -> u32 {
            let l = self.next_label;
            self.next_label += 1;
            l
        }
        pub fn place(&mut self, label: u32) {
            self.labels.insert(label, self.bytes.len());
        }
        pub fn finish(mut self) -> Vec<u8> {
            for (pos, label) in &self.fixups {
                let target = *self.labels.get(label).expect("label placed") as i64;
                let rel = target - (*pos as i64 + 4);
                let rel = i32::try_from(rel).expect("rel32 in range");
                self.bytes[*pos..*pos + 4].copy_from_slice(&rel.to_le_bytes());
            }
            self.bytes
        }
        fn b(&mut self, v: u8) {
            self.bytes.push(v);
        }
        fn imm32(&mut self, v: u32) {
            self.bytes.extend_from_slice(&v.to_le_bytes());
        }
        fn rex(&mut self, w: bool, r: u8, x: u8, breg: u8) {
            let rex = 0x40
                | (u8::from(w) << 3)
                | ((r >> 3 & 1) << 2)
                | ((x >> 3 & 1) << 1)
                | (breg >> 3 & 1);
            if rex != 0x40 || w {
                self.b(rex);
            }
        }
        fn modrm(&mut self, mode: u8, reg: u8, rm: u8) {
            self.b((mode << 6) | ((reg & 7) << 3) | (rm & 7));
        }

        pub fn push(&mut self, reg: u8) {
            if reg >= 8 {
                self.b(0x41);
            }
            self.b(0x50 + (reg & 7));
        }
        pub fn pop(&mut self, reg: u8) {
            if reg >= 8 {
                self.b(0x41);
            }
            self.b(0x58 + (reg & 7));
        }
        /// LOOP rel8 (dec rcx, jump if rcx != 0; flags untouched).
        /// Returns false when the already-placed label is out of range.
        pub fn loop_to(&mut self, label: u32) -> bool {
            let Some(&target) = self.labels.get(&label) else {
                return false;
            };
            let rel = target as i64 - (self.bytes.len() as i64 + 2);
            if !(-128..=127).contains(&rel) {
                return false;
            }
            self.b(0xe2);
            self.b(rel as u8);
            true
        }
        pub fn ret(&mut self) {
            self.b(0xc3);
        }
        pub fn jmp_label(&mut self, label: u32) {
            self.b(0xe9);
            self.fixups.push((self.bytes.len(), label));
            self.imm32(0);
        }
        /// jcc rel32; cc is the x86 condition code low nibble.
        pub fn jcc_label(&mut self, cc: u8, label: u32) {
            self.b(0x0f);
            self.b(0x80 | cc);
            self.fixups.push((self.bytes.len(), label));
            self.imm32(0);
        }

        pub fn mov_rr(&mut self, dst: u8, src: u8, w: bool) {
            self.rex(w, src, 0, dst);
            self.b(0x89);
            self.modrm(3, src, dst);
        }
        pub fn mov_ri64(&mut self, dst: u8, imm: u64) {
            if imm <= 0xffff_ffff {
                self.mov_ri32(dst, imm as u32);
                return;
            }
            self.rex(true, 0, 0, dst);
            self.b(0xb8 + (dst & 7));
            self.bytes.extend_from_slice(&imm.to_le_bytes());
        }
        pub fn mov_ri32(&mut self, dst: u8, imm: u32) {
            self.rex(false, 0, 0, dst);
            self.b(0xb8 + (dst & 7));
            self.imm32(imm);
        }
        pub fn xor_rr(&mut self, dst: u8, src: u8, w: bool) {
            self.alu_rr(0x31, dst, src, w);
        }
        /// opcode: add 01, or 09, and 21, sub 29, xor 31, cmp 39, test 85.
        pub fn alu_rr(&mut self, opcode: u8, dst: u8, src: u8, w: bool) {
            self.rex(w, src, 0, dst);
            self.b(opcode);
            self.modrm(3, src, dst);
        }
        /// digit: add 0, or 1, and 4, sub 5, xor 6, cmp 7.
        pub fn alu_ri(&mut self, digit: u8, dst: u8, imm: i32, w: bool) {
            self.rex(w, 0, 0, dst);
            if (-128..=127).contains(&imm) {
                self.b(0x83);
                self.modrm(3, digit, dst);
                self.b(imm as u8);
            } else {
                self.b(0x81);
                self.modrm(3, digit, dst);
                self.imm32(imm as u32);
            }
        }
        pub fn imul_rr(&mut self, dst: u8, src: u8, w: bool) {
            self.rex(w, dst, 0, src);
            self.b(0x0f);
            self.b(0xaf);
            self.modrm(3, dst, src);
        }
        /// digit: rol 0, ror 1, shl 4, shr 5, sar 7.
        pub fn shift_ri(&mut self, digit: u8, dst: u8, imm: u8, w: bool) {
            if imm == 0 {
                return;
            }
            self.rex(w, 0, 0, dst);
            self.b(0xc1);
            self.modrm(3, digit, dst);
            self.b(imm);
        }
        pub fn not_r(&mut self, dst: u8, w: bool) {
            self.rex(w, 0, 0, dst);
            self.b(0xf7);
            self.modrm(3, 2, dst);
        }

        // [STATE_REG + disp32] accesses.
        fn state_mem(&mut self, reg: u8, disp: i32) {
            self.modrm(2, reg, 4); // rm=100 -> SIB follows
            self.b(0x27); // scale 0, index none (100), base r15 (111)
            self.imm32(disp as u32);
        }
        pub fn load_state(&mut self, dst: u8, disp: i32) {
            self.rex(true, dst, 0, STATE_REG);
            self.b(0x8b);
            self.state_mem(dst, disp);
        }
        pub fn load_state32(&mut self, dst: u8, disp: i32) {
            self.rex(false, dst, 0, STATE_REG);
            self.b(0x8b);
            self.state_mem(dst, disp);
        }
        pub fn store_state(&mut self, disp: i32, src: u8) {
            self.rex(true, src, 0, STATE_REG);
            self.b(0x89);
            self.state_mem(src, disp);
        }
        pub fn store_state32(&mut self, disp: i32, src: u8) {
            self.rex(false, src, 0, STATE_REG);
            self.b(0x89);
            self.state_mem(src, disp);
        }
        pub fn store_state_imm32(&mut self, disp: i32, imm: u32) {
            self.rex(false, 0, 0, STATE_REG);
            self.b(0xc7);
            self.state_mem(0, disp);
            self.imm32(imm);
        }
        pub fn store_state_imm64(&mut self, disp: i32, imm: i64) {
            self.rex(true, 0, 0, STATE_REG);
            self.b(0xc7);
            self.state_mem(0, disp);
            self.imm32(imm as u32);
        }
        /// setcc byte [state+disp]
        pub fn setcc_state(&mut self, cc: u8, disp: i32) {
            self.rex(false, 0, 0, STATE_REG);
            self.b(0x0f);
            self.b(0x90 | cc);
            self.state_mem(0, disp);
        }

        /// test r13d, imm32
        pub fn test_nzcv(&mut self, imm: u32) {
            self.b(0x41);
            self.b(0xf7);
            self.modrm(3, 0, NZCV_REG);
            self.imm32(imm);
        }

        // Guest RAM access: [RAM_BIAS_REG + index + disp32].
        fn guest_mem(&mut self, reg: u8, index: u8, disp: i32) {
            self.modrm(2, reg, 4);
            self.b(((index & 7) << 3) | 6); // scale 0, index, base r14(110)
            self.imm32(disp as u32);
        }
        /// Load `size` bytes (1/2/4/8), zero- or sign-extended to 64 bits.
        pub fn load_guest(&mut self, dst: u8, index: u8, disp: i32, size: u32, signed: bool) {
            match (size, signed) {
                (1, false) => {
                    self.rex(false, dst, index, RAM_BIAS_REG);
                    self.b(0x0f);
                    self.b(0xb6);
                }
                (1, true) => {
                    self.rex(true, dst, index, RAM_BIAS_REG);
                    self.b(0x0f);
                    self.b(0xbe);
                }
                (2, false) => {
                    self.rex(false, dst, index, RAM_BIAS_REG);
                    self.b(0x0f);
                    self.b(0xb7);
                }
                (2, true) => {
                    self.rex(true, dst, index, RAM_BIAS_REG);
                    self.b(0x0f);
                    self.b(0xbf);
                }
                (4, false) => {
                    self.rex(false, dst, index, RAM_BIAS_REG);
                    self.b(0x8b);
                }
                (4, true) => {
                    self.rex(true, dst, index, RAM_BIAS_REG);
                    self.b(0x63);
                }
                _ => {
                    self.rex(true, dst, index, RAM_BIAS_REG);
                    self.b(0x8b);
                }
            }
            self.guest_mem(dst, index, disp);
        }
        /// Store low `size` bytes of src.
        pub fn store_guest(&mut self, index: u8, disp: i32, src: u8, size: u32) {
            match size {
                1 => {
                    // REX (even bare 0x40) so byte regs are the low bytes.
                    let rex = 0x40
                        | ((src >> 3 & 1) << 2)
                        | ((index >> 3 & 1) << 1)
                        | (RAM_BIAS_REG >> 3 & 1);
                    self.b(rex);
                    self.b(0x88);
                }
                2 => {
                    self.b(0x66);
                    self.rex(false, src, index, RAM_BIAS_REG);
                    self.b(0x89);
                }
                4 => {
                    self.rex(false, src, index, RAM_BIAS_REG);
                    self.b(0x89);
                }
                _ => {
                    self.rex(true, src, index, RAM_BIAS_REG);
                    self.b(0x89);
                }
            }
            self.guest_mem(src, index, disp);
        }
    }
}

// ---------------------------------------------------------------------------
// Block compiler.
// ---------------------------------------------------------------------------
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
mod compiler {
    use super::x86::{
        Emitter, NZCV_REG, R10, R8, R9, RAM_BIAS_REG, RAX, RBP, RBX, RCX, RDI, RDX, RSI, SCRATCH1,
        SCRATCH2, STATE_REG,
    };
    use super::{
        decode_bitmask, OFF_COUNTER, OFF_EXECUTED, OFF_NEXT_PC, OFF_NZCV, OFF_RAM_BIAS, OFF_REASON,
        OFF_SP, OFF_TMP, OFF_X, REASON_BUDGET, REASON_FAULT, REASON_NEXT_PC,
    };
    use std::collections::HashMap;

    pub struct Compiled {
        pub bytes: Vec<u8>,
        pub has_back_edge: bool,
    }

    const POOL: [u8; 9] = [RAX, RDX, RBX, RBP, RSI, RDI, R8, R9, R10];

    #[derive(Clone, Copy, PartialEq)]
    enum Operand {
        Reg(u32), // 0..30, or 31 = XZR/WZR
        Sp,
    }

    struct Compiler {
        e: Emitter,
        alloc: [Option<u8>; 32], // guest 0..30, 31 = sp
        pc_to_index: HashMap<u64, usize>,
        index_labels: Vec<u32>,
        epilogue: u32,
        ram_base: u64,
        ram_len: u64,
        has_back_edge: bool,
        insns: Vec<(u64, u32)>,
        /// Flag kind (0=add, 1=sub) whose NZCV materialization was
        /// deferred because the next instruction is a B.cond that can
        /// consume x86 flags directly. Materialized on any exit path.
        pending_flags: Option<u8>,
        suppress_flags: bool,
    }

    pub fn compile(insns: &[(u64, u32)], ram_base: u64, ram_len: u64) -> Compiled {
        // Allocation: most frequently mentioned guest registers first.
        let mut freq = [0u32; 32];
        for &(_, insn) in insns {
            for field in [insn & 0x1f, insn >> 5 & 0x1f, insn >> 16 & 0x1f] {
                freq[field as usize] += 1;
            }
        }
        let mut order: Vec<u32> = (0..32).filter(|&r| freq[r as usize] > 0).collect();
        order.sort_by_key(|&r| std::cmp::Reverse(freq[r as usize]));
        let mut alloc = [None; 32];
        for (slot, &guest) in order.iter().take(POOL.len()).enumerate() {
            alloc[guest as usize] = Some(POOL[slot]);
        }

        let mut e = Emitter::new();
        let index_labels: Vec<u32> = insns.iter().map(|_| e.new_label()).collect();
        let epilogue = e.new_label();
        let mut c = Compiler {
            e,
            alloc,
            pc_to_index: insns
                .iter()
                .enumerate()
                .map(|(i, &(pc, _))| (pc, i))
                .collect(),
            index_labels,
            epilogue,
            ram_base,
            ram_len,
            has_back_edge: false,
            insns: insns.to_vec(),
            pending_flags: None,
            suppress_flags: false,
        };
        c.prologue();
        for (i, &(pc, insn)) in insns.iter().enumerate() {
            let label = c.index_labels[i];
            c.e.place(label);
            let next = insns.get(i + 1).map(|&(_, n)| n);
            c.insn(pc, insn, i, next);
        }
        // Fallthrough past the last instruction (only reachable when the
        // block ended on the size cap, not on a branch).
        let end_pc = insns.last().map_or(0, |&(pc, _)| pc + 4);
        c.exit_to(end_pc, REASON_NEXT_PC, insns.len() as u64);
        c.epilogue();
        Compiled {
            bytes: c.e.finish(),
            has_back_edge: c.has_back_edge,
        }
    }

    impl Compiler {
        fn prologue(&mut self) {
            for reg in [
                RBX,
                RBP,
                SCRATCH2,
                SCRATCH1,
                NZCV_REG,
                RAM_BIAS_REG,
                STATE_REG,
            ] {
                self.e.push(reg);
            }
            self.e.mov_rr(STATE_REG, RDI, true);
            self.e.load_state(RAM_BIAS_REG, OFF_RAM_BIAS);
            self.e.load_state32(NZCV_REG, OFF_NZCV);
            self.e.load_state(RCX, OFF_COUNTER);
            for guest in 0..32u32 {
                if let Some(x86) = self.alloc[guest as usize] {
                    self.e.load_state(x86, Self::state_off(guest));
                }
            }
        }
        fn epilogue(&mut self) {
            self.e.place(self.epilogue);
            for guest in 0..32u32 {
                if let Some(x86) = self.alloc[guest as usize] {
                    self.e.store_state(Self::state_off(guest), x86);
                }
            }
            self.e.store_state32(OFF_NZCV, NZCV_REG);
            self.e.store_state(OFF_COUNTER, RCX);
            for reg in [
                STATE_REG,
                RAM_BIAS_REG,
                NZCV_REG,
                SCRATCH1,
                SCRATCH2,
                RBP,
                RBX,
            ] {
                self.e.pop(reg);
            }
            self.e.ret();
        }
        fn state_off(guest: u32) -> i32 {
            if guest == 31 {
                OFF_SP
            } else {
                OFF_X + guest as i32 * 8
            }
        }

        /// Exit stub: record next pc / reason / executed count, jump to
        /// the shared epilogue (which stores allocated registers + NZCV).
        fn exit_to(&mut self, next_pc: u64, reason: u32, executed: u64) {
            if let Some(kind) = self.pending_flags.take() {
                self.materialize_flags(kind);
            }
            self.e.mov_ri64(SCRATCH1, next_pc);
            self.e.store_state(OFF_NEXT_PC, SCRATCH1);
            self.e.store_state_imm32(OFF_REASON, reason);
            self.e.store_state_imm64(OFF_EXECUTED, executed as i64);
            self.e.jmp_label(self.epilogue);
        }
        /// Exit with next pc taken from SCRATCH1 (BR/RET).
        fn exit_via_scratch(&mut self, executed: u64) {
            if let Some(kind) = self.pending_flags.take() {
                self.materialize_flags(kind);
            }
            self.e.store_state(OFF_NEXT_PC, SCRATCH1);
            self.e.store_state_imm32(OFF_REASON, REASON_NEXT_PC);
            self.e.store_state_imm64(OFF_EXECUTED, executed as i64);
            self.e.jmp_label(self.epilogue);
        }
        /// Conditional exit: emits jcc to a fresh exit stub placed inline
        /// after a jump over it. `cc` = x86 condition for "taken".
        fn exit_if(&mut self, cc: u8, next_pc: u64, reason: u32, executed: u64) {
            let stub = self.e.new_label();
            let after = self.e.new_label();
            self.e.jcc_label(cc, stub);
            self.e.jmp_label(after);
            self.e.place(stub);
            let saved = self.pending_flags;
            self.exit_to(next_pc, reason, executed);
            self.pending_flags = saved;
            self.e.place(after);
        }

        // -- operand helpers -------------------------------------------------
        /// Load guest operand into x86 `dst` (full width as given).
        fn load_operand(&mut self, dst: u8, op: Operand, w: bool) {
            match op {
                Operand::Reg(31) => self.e.xor_rr(dst, dst, w),
                Operand::Reg(g) => {
                    if let Some(x86) = self.alloc[g as usize] {
                        if x86 != dst {
                            self.e.mov_rr(dst, x86, w);
                        } else if !w {
                            // Zero-extend in place.
                            self.e.mov_rr(dst, dst, false);
                        }
                    } else {
                        self.e.load_state(dst, Self::state_off(g));
                        if !w {
                            self.e.mov_rr(dst, dst, false);
                        }
                    }
                }
                Operand::Sp => {
                    if let Some(x86) = self.alloc[31] {
                        if x86 != dst {
                            self.e.mov_rr(dst, x86, w);
                        }
                    } else {
                        self.e.load_state(dst, OFF_SP);
                    }
                }
            }
        }
        /// x86 register that will hold guest `rd` during computation.
        fn dst_reg(&self, rd: Operand) -> u8 {
            match rd {
                Operand::Reg(g) if g < 31 => self.alloc[g as usize].unwrap_or(SCRATCH1),
                Operand::Sp => self.alloc[31].unwrap_or(SCRATCH1),
                Operand::Reg(_) => SCRATCH1, // XZR sink
            }
        }
        /// Store SCRATCH1 back if `rd` is not allocated.
        fn store_back(&mut self, rd: Operand) {
            match rd {
                Operand::Reg(g) if g < 31 => {
                    if self.alloc[g as usize].is_none() {
                        self.e.store_state(Self::state_off(g), SCRATCH1);
                    }
                }
                Operand::Sp => {
                    if self.alloc[31].is_none() {
                        self.e.store_state(OFF_SP, SCRATCH1);
                    }
                }
                Operand::Reg(_) => {}
            }
        }
        /// Materialize x86 flags into NZCV_REG. `kind`: 0=add (C=CF),
        /// 1=sub (C=!CF), 2=logic (C=0,V=0).
        fn materialize_flags(&mut self, kind: u8) {
            // Capture into tmp bytes (N,Z,C,V), then load the packed
            // word into NZCV_REG. setcc does not modify flags, and the
            // load afterwards cannot disturb the captured values.
            self.e.setcc_state(0x8, OFF_TMP); // sets: N
            self.e.setcc_state(0x4, OFF_TMP + 1); // setz: Z
            match kind {
                0 => self.e.setcc_state(0x2, OFF_TMP + 2), // setc: C=CF (add)
                1 => self.e.setcc_state(0x3, OFF_TMP + 2), // setnc: C=!CF (sub)
                _ => self.e.store_state_imm32(OFF_TMP + 2, 0), // logic: C=0
            }
            if kind == 2 {
                self.e.store_state_imm32(OFF_TMP + 3, 0); // logic: V=0
            } else {
                self.e.setcc_state(0x0, OFF_TMP + 3); // seto: V
            }
            self.e.load_state32(NZCV_REG, OFF_TMP);
        }

        /// dst = rn <op> operand2, where operand2 is already in a register
        /// or an immediate. Handles load/store-back and flags.
        #[allow(clippy::too_many_arguments)]
        fn binop(
            &mut self,
            rd: Operand,
            rn: Operand,
            opcode: u8,
            digit: u8,
            operand2: Operand2,
            w: bool,
            flags: Option<u8>,
        ) {
            let dst = self.dst_reg(rd);
            self.load_operand(dst, rn, w);
            match operand2 {
                Operand2::Imm(imm) => {
                    if let Ok(imm32) = i32::try_from(imm) {
                        self.e.alu_ri(digit, dst, imm32, w);
                    } else if imm <= 0xffff_ffff && !w {
                        self.e.mov_ri32(SCRATCH2, imm as u32);
                        self.e.alu_rr(opcode, dst, SCRATCH2, w);
                    } else {
                        self.e.mov_ri64(SCRATCH2, imm);
                        self.e.alu_rr(opcode, dst, SCRATCH2, w);
                    }
                }
                Operand2::Reg(reg) => self.e.alu_rr(opcode, dst, reg, w),
            }
            if let Some(kind) = flags {
                if self.suppress_flags && kind < 2 {
                    self.pending_flags = Some(kind);
                } else {
                    self.materialize_flags(kind);
                }
            }
            self.store_back(rd);
        }

        /// Shifted-register operand2 into a register (SCRATCH2 if a shift
        /// or load is needed, else the allocated register itself).
        fn shifted_operand(&mut self, rm: u32, shift: u32, imm6: u32, w: bool) -> u8 {
            if imm6 == 0 {
                if let Some(x86) = self.alloc[rm as usize] {
                    if rm < 31 {
                        return x86;
                    }
                }
            }
            self.load_operand(SCRATCH2, Operand::Reg(rm), w);
            let digit = match shift {
                0 => 4, // LSL
                1 => 5, // LSR
                _ => 7, // ASR
            };
            self.e.shift_ri(digit, SCRATCH2, imm6 as u8, w);
            SCRATCH2
        }

        fn branch_target(&mut self, target: u64, index: usize, executed: u64) -> BranchDest {
            if let Some(&target_index) = self.pc_to_index.get(&target) {
                if target_index <= index {
                    self.has_back_edge = true;
                }
                BranchDest::Label(self.index_labels[target_index], target_index <= index)
            } else {
                let _ = executed;
                BranchDest::Exit(target)
            }
        }
        /// Emit budget check + jump for a taken branch.
        fn jump_taken(&mut self, dest: BranchDest, index: usize) {
            match dest {
                BranchDest::Label(label, is_back) => {
                    if is_back {
                        let target_pc = self
                            .pc_to_index
                            .iter()
                            .find(|(_, &i)| self.index_labels[i] == label)
                            .map_or(0, |(&pc, _)| pc);
                        if self.e.loop_to(label) {
                            // Budget exhausted: fall through to exit.
                            self.exit_to(target_pc, REASON_BUDGET, index as u64 + 1);
                        } else {
                            self.e.alu_ri(5, RCX, 1, true); // dec rcx (sub)
                            self.e.jcc_label(0x9, label); // jns
                            self.exit_to(target_pc, REASON_BUDGET, index as u64 + 1);
                        }
                    } else {
                        self.e.jmp_label(label);
                    }
                }
                BranchDest::Exit(target) => {
                    self.exit_to(target, REASON_NEXT_PC, index as u64 + 1);
                }
            }
        }
        /// Conditional branch: `emit_test` has set x86 flags; jump if cc.
        /// True if scanning from `start` reaches a flag-setting
        /// instruction before any NZCV read, branch, or memory access
        /// (which could exit with stale NZCV).
        fn segment_sets_flags_first(&self, start: usize) -> bool {
            for &(_, insn) in &self.insns[start..] {
                if super::is_branch(insn) || insn & 0x3f00_0000 == 0x3900_0000 {
                    return false;
                }
                let add_sub_imm = insn & 0x1f80_0000 == 0x1100_0000;
                let add_sub_reg = insn & 0x1f20_0000 == 0x0b00_0000;
                let logical_reg = insn & 0x1f00_0000 == 0x0a00_0000;
                let logical_imm = insn & 0x1f80_0000 == 0x1200_0000;
                if (add_sub_imm || add_sub_reg) && insn >> 29 & 1 == 1 {
                    return true;
                }
                if (logical_reg || logical_imm) && insn >> 29 & 3 == 3 {
                    return true;
                }
            }
            false
        }
        fn cond_branch(&mut self, cc: u8, target: u64, pc: u64, index: usize) {
            match self.branch_target(target, index, index as u64 + 1) {
                BranchDest::Label(label, is_back) => {
                    if is_back {
                        // Budget check only on the taken path: invert.
                        let not_taken = self.e.new_label();
                        self.e.jcc_label(cc ^ 1, not_taken);
                        // Deferred NZCV: skip materializing on the hot
                        // taken path only if the target segment sets flags
                        // again before anything reads NZCV or exits.
                        let saved_pending = self.pending_flags;
                        if let Some(kind) = self.pending_flags {
                            let target_index = self.pc_to_index[&target];
                            if !self.segment_sets_flags_first(target_index) {
                                self.materialize_flags(kind);
                            }
                            self.pending_flags = None;
                        }
                        if self.e.loop_to(label) {
                            self.pending_flags = saved_pending;
                            self.exit_to(target, REASON_BUDGET, index as u64 + 1);
                        } else {
                            self.e.alu_ri(5, RCX, 1, true);
                            self.e.jcc_label(0x9, label);
                            self.pending_flags = saved_pending;
                            self.exit_to(target, REASON_BUDGET, index as u64 + 1);
                        }
                        self.e.place(not_taken);
                        self.pending_flags = saved_pending;
                    } else {
                        if let Some(kind) = self.pending_flags {
                            let target_index = self.pc_to_index[&target];
                            if !self.segment_sets_flags_first(target_index) {
                                self.materialize_flags(kind);
                            }
                            // Fallthrough exit below still needs NZCV:
                            // keep pending set so exit_to materializes
                            // (idempotent; flags are still live there).
                        }
                        self.e.jcc_label(cc, label);
                    }
                }
                BranchDest::Exit(t) => {
                    self.exit_if(cc, t, REASON_NEXT_PC, index as u64 + 1);
                }
            }
            // Fallthrough exit (branch ends the block).
            self.exit_to(pc + 4, REASON_NEXT_PC, index as u64 + 1);
        }
    }

    #[derive(Clone, Copy)]
    enum Operand2 {
        Imm(u64),
        Reg(u8),
    }
    #[derive(Clone, Copy)]
    enum BranchDest {
        Label(u32, bool),
        Exit(u64),
    }

    impl Compiler {
        #[allow(clippy::too_many_lines)]
        fn insn(&mut self, pc: u64, insn: u32, index: usize, next: Option<u32>) {
            let sf = insn >> 31 == 1;
            let w = sf;
            let rd = insn & 0x1f;
            let rn = insn >> 5 & 0x1f;
            let rm = insn >> 16 & 0x1f;
            let executed = index as u64 + 1;
            // Defer NZCV materialization when the next instruction is a
            // B.cond mappable directly onto x86 flags (not HI/LS/AL).
            self.suppress_flags = next.is_some_and(|n| {
                n & 0xff00_0010 == 0x5400_0000 && !matches!(n & 0xf, 0x8 | 0x9 | 0xe | 0xf)
            });

            // NOP / HINT.
            if insn & 0xffff_f01f == 0xd503_201f {
                return;
            }
            // MOVZ/MOVN/MOVK.
            if insn & 0x1f80_0000 == 0x1280_0000 {
                let opc = insn >> 29 & 3;
                let hw = insn >> 21 & 3;
                let imm16 = u64::from(insn >> 5 & 0xffff);
                let dst = self.dst_reg(Operand::Reg(rd));
                match opc {
                    2 => {
                        // MOVZ
                        if w {
                            self.e.mov_ri64(dst, imm16 << (hw * 16));
                        } else {
                            self.e.mov_ri32(dst, (imm16 << (hw * 16)) as u32);
                        }
                    }
                    0 => {
                        // MOVN: ~ (imm16 << shift), width-masked.
                        let value = !(imm16 << (hw * 16));
                        if w {
                            self.e.mov_ri64(dst, value);
                        } else {
                            self.e.mov_ri32(dst, value as u32);
                        }
                    }
                    _ => {
                        // MOVK: insert imm16 at hw, keep other bits.
                        self.load_operand(dst, Operand::Reg(rd), w);
                        let mask = !(0xffffu64 << (hw * 16));
                        self.e.mov_ri64(SCRATCH2, mask);
                        self.e.alu_rr(0x21, dst, SCRATCH2, w);
                        if imm16 != 0 {
                            self.e.mov_ri64(SCRATCH2, imm16 << (hw * 16));
                            self.e.alu_rr(0x09, dst, SCRATCH2, w);
                        }
                    }
                }
                self.store_back(Operand::Reg(rd));
                return;
            }
            // ADR/ADRP.
            if insn & 0x1f00_0000 == 0x1000_0000 {
                let immlo = u64::from(insn >> 29 & 3);
                let immhi = u64::from(insn >> 5 & 0x7_ffff);
                let imm = sign_extend((immhi << 2) | immlo, 21);
                let value = if sf {
                    (pc & !0xfff).wrapping_add((imm << 12) as u64)
                } else {
                    pc.wrapping_add(imm as u64)
                };
                let dst = self.dst_reg(Operand::Reg(rd));
                self.e.mov_ri64(dst, value);
                self.store_back(Operand::Reg(rd));
                return;
            }
            // ADD/SUB immediate. Rn/Rd 31 = SP (unless flag-setting Rd).
            if insn & 0x1f80_0000 == 0x1100_0000 {
                let sub = insn >> 30 & 1 == 1;
                let set_flags = insn >> 29 & 1 == 1;
                let sh = insn >> 22 & 1;
                let imm = u64::from(insn >> 10 & 0xfff) << (sh * 12);
                let rn_op = if rn == 31 {
                    Operand::Sp
                } else {
                    Operand::Reg(rn)
                };
                let rd_op = if rd == 31 && !set_flags {
                    Operand::Sp
                } else {
                    Operand::Reg(rd)
                };
                self.binop(
                    rd_op,
                    rn_op,
                    if sub { 0x29 } else { 0x01 },
                    if sub { 5 } else { 0 },
                    Operand2::Imm(imm),
                    w,
                    set_flags.then_some(u8::from(sub)),
                );
                return;
            }
            // ADD/SUB shifted register.
            if insn & 0x1f20_0000 == 0x0b00_0000 {
                let sub = insn >> 30 & 1 == 1;
                let set_flags = insn >> 29 & 1 == 1;
                let shift = insn >> 22 & 3;
                let imm6 = insn >> 10 & 0x3f;
                let operand = self.shifted_operand(rm, shift, imm6, w);
                self.binop(
                    Operand::Reg(rd),
                    Operand::Reg(rn),
                    if sub { 0x29 } else { 0x01 },
                    if sub { 5 } else { 0 },
                    Operand2::Reg(operand),
                    w,
                    set_flags.then_some(u8::from(sub)),
                );
                return;
            }
            // Logical shifted register. opc: AND 00, ORR 01, EOR 10, ANDS 11.
            if insn & 0x1f00_0000 == 0x0a00_0000 {
                let opc = insn >> 29 & 3;
                let shift = insn >> 22 & 3;
                let negate = insn >> 21 & 1 == 1;
                let imm6 = insn >> 10 & 0x3f;
                let mut operand = self.shifted_operand(rm, shift, imm6, w);
                if negate {
                    if operand != SCRATCH2 {
                        self.e.mov_rr(SCRATCH2, operand, w);
                        operand = SCRATCH2;
                    }
                    self.e.not_r(operand, w);
                }
                let (opcode, digit) = match opc {
                    0 | 3 => (0x21, 4),
                    1 => (0x09, 1),
                    _ => (0x31, 6),
                };
                self.binop(
                    Operand::Reg(rd),
                    Operand::Reg(rn),
                    opcode,
                    digit,
                    Operand2::Reg(operand),
                    w,
                    (opc == 3).then_some(2),
                );
                return;
            }
            // Logical immediate. Rn 31 = SP; Rd 31 = SP unless ANDS (TST).
            if insn & 0x1f80_0000 == 0x1200_0000 {
                let opc = insn >> 29 & 3;
                let imm = decode_bitmask(sf, sf, insn >> 16 & 0x3f, insn >> 10 & 0x3f).unwrap_or(0);
                let (opcode, digit) = match opc {
                    0 | 3 => (0x21, 4),
                    1 => (0x09, 1),
                    _ => (0x31, 6),
                };
                let rn_op = if rn == 31 {
                    Operand::Sp
                } else {
                    Operand::Reg(rn)
                };
                let rd_op = if rd == 31 && opc != 3 {
                    Operand::Sp
                } else {
                    Operand::Reg(rd)
                };
                self.binop(
                    rd_op,
                    rn_op,
                    opcode,
                    digit,
                    Operand2::Imm(imm),
                    w,
                    (opc == 3).then_some(2),
                );
                return;
            }
            // MADD/MSUB (MUL when Ra = 31).
            if insn & 0x7fe0_0000 == 0x1b00_0000 {
                let sub = insn >> 15 & 1 == 1;
                let ra = insn >> 10 & 0x1f;
                let dst = self.dst_reg(Operand::Reg(rd));
                self.load_operand(dst, Operand::Reg(rn), w);
                let operand = if let Some(x86) = self.alloc[rm as usize] {
                    if rm < 31 {
                        x86
                    } else {
                        self.load_operand(SCRATCH2, Operand::Reg(rm), w);
                        SCRATCH2
                    }
                } else {
                    self.load_operand(SCRATCH2, Operand::Reg(rm), w);
                    SCRATCH2
                };
                self.e.imul_rr(dst, operand, w);
                if ra != 31 {
                    self.load_operand(SCRATCH2, Operand::Reg(ra), w);
                    self.e
                        .alu_rr(if sub { 0x29 } else { 0x01 }, dst, SCRATCH2, w);
                }
                self.store_back(Operand::Reg(rd));
                return;
            }
            // UBFM: ror + mask (covers LSL/LSR/UXT aliases).
            if insn & 0x7f80_0000 == 0x5300_0000 {
                let immr = insn >> 16 & 0x3f;
                let imms = insn >> 10 & 0x3f;
                let dst = self.dst_reg(Operand::Reg(rd));
                self.load_operand(dst, Operand::Reg(rn), w);
                self.e.shift_ri(1, dst, immr as u8, w); // ROR
                let mask = if imms == 63 {
                    u64::MAX
                } else {
                    (1u64 << (imms + 1)) - 1
                };
                if mask != u64::MAX {
                    self.e.mov_ri64(SCRATCH2, mask);
                    self.e.alu_rr(0x21, dst, SCRATCH2, w);
                }
                self.store_back(Operand::Reg(rd));
                return;
            }
            // SBFM ASR / SXT aliases.
            if insn & 0x7f80_0000 == 0x1300_0000 {
                let immr = insn >> 16 & 0x3f;
                let imms = insn >> 10 & 0x3f;
                let width = if sf { 64 } else { 32 };
                let dst = self.dst_reg(Operand::Reg(rd));
                self.load_operand(dst, Operand::Reg(rn), w);
                if imms == width - 1 {
                    self.e.shift_ri(7, dst, immr as u8, w); // SAR
                } else {
                    // Sign-extend from bit imms: shl then sar.
                    let sh = (width - 1 - imms) as u8;
                    self.e.shift_ri(4, dst, sh, w);
                    self.e.shift_ri(7, dst, sh, w);
                }
                self.store_back(Operand::Reg(rd));
                return;
            }
            // EXTR: Rd = (Rn << (width-imm)) | (Rm >> imm).
            if insn & 0x7fe0_0000 == 0x1380_0000 {
                let imm = insn >> 10 & 0x3f;
                let width = if sf { 64 } else { 32 };
                let dst = self.dst_reg(Operand::Reg(rd));
                if imm == 0 {
                    self.load_operand(dst, Operand::Reg(rm), w);
                } else {
                    self.load_operand(SCRATCH2, Operand::Reg(rm), w);
                    self.e.shift_ri(5, SCRATCH2, imm as u8, w);
                    self.load_operand(dst, Operand::Reg(rn), w);
                    self.e.shift_ri(4, dst, (width - imm) as u8, w);
                    self.e.alu_rr(0x09, dst, SCRATCH2, w);
                }
                self.store_back(Operand::Reg(rd));
                return;
            }
            // LDR/STR unsigned immediate.
            if insn & 0x3f00_0000 == 0x3900_0000 {
                self.load_store(insn, pc, index);
                return;
            }
            // B/BL.
            if insn & 0x7c00_0000 == 0x1400_0000 {
                let link = insn >> 31 == 1;
                let offset = sign_extend(u64::from(insn & 0x03ff_ffff), 26) << 2;
                let target = pc.wrapping_add(offset as u64);
                if link {
                    let dst = self.dst_reg(Operand::Reg(30));
                    self.e.mov_ri64(dst, pc + 4);
                    self.store_back(Operand::Reg(30));
                }
                let dest = self.branch_target(target, index, executed);
                self.jump_taken(dest, index);
                return;
            }
            // B.cond.
            if insn & 0xff00_0010 == 0x5400_0000 {
                let cond = insn & 0xf;
                let offset = sign_extend(u64::from(insn >> 5 & 0x7_ffff), 19) << 2;
                let target = pc.wrapping_add(offset as u64);
                if let Some(kind) = self.pending_flags {
                    // x86 flags are live from the flag-setting insn:
                    // map the ARM condition directly (HI/LS/AL were
                    // excluded from deferral).
                    let cc = match (cond, kind) {
                        (0x0, _) => 0x4,            // EQ: je
                        (0x1, _) => 0x5,            // NE: jne
                        (0x2, 0) => 0x2,            // CS after add: CF=1 jb
                        (0x2, _) | (0x3, 0) => 0x3, // CS/sub or CC/add: jae
                        (0x3, _) => 0x2,            // CC after sub: jb
                        (0x4, _) => 0x8,            // MI: js
                        (0x5, _) => 0x9,            // PL: jns
                        (0x6, _) => 0x0,            // VS: jo
                        (0x7, _) => 0x1,            // VC: jno
                        (0xa, _) => 0xd,            // GE: jge
                        (0xb, _) => 0xc,            // LT: jl
                        (0xc, _) => 0xf,            // GT: jg
                        _ => 0xe,                   // LE: jle
                    };
                    self.cond_branch(cc, target, pc, index);
                } else {
                    self.emit_cond_test(cond);
                    // emit_cond_test leaves ZF=1 iff the condition holds.
                    self.cond_branch(0x4, target, pc, index); // je
                }
                return;
            }
            // CBZ/CBNZ.
            if insn & 0x7e00_0000 == 0x3400_0000 {
                let nonzero = insn >> 24 & 1 == 1;
                let offset = sign_extend(u64::from(insn >> 5 & 0x7_ffff), 19) << 2;
                let target = pc.wrapping_add(offset as u64);
                self.load_operand(SCRATCH1, Operand::Reg(rd), w);
                self.e.alu_rr(0x85, SCRATCH1, SCRATCH1, w); // test
                self.cond_branch(if nonzero { 0x5 } else { 0x4 }, target, pc, index);
                return;
            }
            // TBZ/TBNZ.
            if insn & 0x7e00_0000 == 0x3600_0000 {
                let nonzero = insn >> 24 & 1 == 1;
                let bit = ((insn >> 31 & 1) << 5) | (insn >> 19 & 0x1f);
                let offset = sign_extend(u64::from(insn >> 5 & 0x3fff), 14) << 2;
                let target = pc.wrapping_add(offset as u64);
                self.load_operand(SCRATCH1, Operand::Reg(rd), true);
                self.e.mov_ri64(SCRATCH2, 1u64 << bit);
                self.e.alu_rr(0x85, SCRATCH1, SCRATCH2, true); // test
                self.cond_branch(if nonzero { 0x5 } else { 0x4 }, target, pc, index);
                return;
            }
            // BR/BLR/RET.
            if matches!(insn & 0xffff_fc1f, 0xd61f_0000 | 0xd63f_0000 | 0xd65f_0000) {
                if insn & 0xffff_fc1f == 0xd63f_0000 {
                    // BLR: x30 = pc+4 (after reading target if Rn == 30).
                    self.load_operand(SCRATCH1, Operand::Reg(rn), true);
                    let dst = self.dst_reg(Operand::Reg(30));
                    self.e.mov_ri64(dst, pc + 4);
                    self.store_back(Operand::Reg(30));
                } else {
                    self.load_operand(SCRATCH1, Operand::Reg(rn), true);
                }
                self.exit_via_scratch(executed);
                return;
            }
            // Unreachable: classification gated block formation. Exit to
            // dispatcher at this pc so the interpreter takes it.
            self.exit_to(pc, REASON_NEXT_PC, index as u64);
        }

        fn load_store(&mut self, insn: u32, pc: u64, index: usize) {
            let size_bits = insn >> 30 & 3;
            let opc = insn >> 22 & 3;
            let imm = u64::from(insn >> 10 & 0xfff) << size_bits;
            let rn = insn >> 5 & 0x1f;
            let rt = insn & 0x1f;
            let size = 1u32 << size_bits;
            let is_load = opc != 0;
            let signed = opc >= 2;
            // Address into SCRATCH1, range check via SCRATCH2.
            let rn_op = if rn == 31 {
                Operand::Sp
            } else {
                Operand::Reg(rn)
            };
            self.load_operand(SCRATCH1, rn_op, true);
            if imm != 0 {
                if let Ok(imm32) = i32::try_from(imm) {
                    self.e.alu_ri(0, SCRATCH1, imm32, true);
                } else {
                    self.e.mov_ri64(SCRATCH2, imm);
                    self.e.alu_rr(0x01, SCRATCH1, SCRATCH2, true);
                }
            }
            self.e.mov_rr(SCRATCH2, SCRATCH1, true);
            if let Ok(base32) = i32::try_from(self.ram_base) {
                self.e.alu_ri(5, SCRATCH2, base32, true);
            } else {
                // sub scratch2, ram_base via imm64 in a third register:
                // reuse NZCV_REG is not allowed (flags), so push/pop rax
                // is also unsafe (may hold a guest reg). Use the stack.
                self.e.push(SCRATCH1);
                self.e.mov_ri64(SCRATCH1, self.ram_base);
                self.e.alu_rr(0x29, SCRATCH2, SCRATCH1, true);
                self.e.pop(SCRATCH1);
            }
            let limit = self.ram_len.saturating_sub(u64::from(size));
            if let Ok(limit32) = i32::try_from(limit) {
                self.e.alu_ri(7, SCRATCH2, limit32, true); // cmp
            } else {
                self.e.push(SCRATCH1);
                self.e.mov_ri64(SCRATCH1, limit);
                self.e.alu_rr(0x39, SCRATCH2, SCRATCH1, true); // cmp
                self.e.pop(SCRATCH1);
            }
            // ja (cc=7) fault: offset > limit, unsigned.
            self.exit_if(0x7, pc, REASON_FAULT, index as u64);
            if is_load {
                let dst = self.dst_reg(Operand::Reg(rt));
                // Signed load to 32 bits (opc 3) then zero-extends.
                self.e.load_guest(dst, SCRATCH1, 0, size, signed);
                if opc == 3 {
                    self.e.mov_rr(dst, dst, false);
                }
                self.store_back(Operand::Reg(rt));
            } else {
                let src = if rt < 31 {
                    if let Some(x86) = self.alloc[rt as usize] {
                        x86
                    } else {
                        self.e.load_state(SCRATCH2, Self::state_off(rt));
                        SCRATCH2
                    }
                } else {
                    self.e.xor_rr(SCRATCH2, SCRATCH2, true);
                    SCRATCH2
                };
                self.e.store_guest(SCRATCH1, 0, src, size);
            }
        }

        /// Set x86 flags so ZF=1 iff ARM condition `cond` holds, given
        /// NZCV bits in NZCV_REG (N31 Z30 C29 V28).
        fn emit_cond_test(&mut self, cond: u32) {
            const N: u32 = 1;
            const Z: u32 = 1 << 8;
            const C: u32 = 1 << 16;
            const V: u32 = 1 << 24;
            // Each form leaves ZF=1 exactly when the condition holds.
            match cond {
                0x0 => {
                    // EQ: (nzcv & Z) == Z
                    self.e.mov_rr(SCRATCH1, NZCV_REG, false);
                    self.e.alu_ri(4, SCRATCH1, Z as i32, false);
                    self.e.alu_ri(7, SCRATCH1, Z as i32, false);
                }
                0x1 => {
                    // NE: (nzcv & Z) == 0
                    self.e.test_nzcv(Z);
                }
                0x2 => {
                    self.e.mov_rr(SCRATCH1, NZCV_REG, false);
                    self.e.alu_ri(4, SCRATCH1, C as i32, false);
                    self.e.alu_ri(7, SCRATCH1, C as i32, false);
                }
                0x3 => self.e.test_nzcv(C),
                0x4 => {
                    self.e.mov_rr(SCRATCH1, NZCV_REG, false);
                    self.e.alu_ri(4, SCRATCH1, N as i32, false);
                    self.e.alu_ri(7, SCRATCH1, N as i32, false);
                }
                0x5 => self.e.test_nzcv(N),
                0x6 => {
                    self.e.mov_rr(SCRATCH1, NZCV_REG, false);
                    self.e.alu_ri(4, SCRATCH1, V as i32, false);
                    self.e.alu_ri(7, SCRATCH1, V as i32, false);
                }
                0x7 => self.e.test_nzcv(V),
                0x8 => {
                    // HI: C=1 and Z=0 -> (nzcv & (C|Z)) == C
                    self.e.mov_rr(SCRATCH1, NZCV_REG, false);
                    self.e.alu_ri(4, SCRATCH1, (C | Z) as i32, false);
                    self.e.alu_ri(7, SCRATCH1, C as i32, false);
                }
                0x9 => self.emit_cond_ls(),      // LS: C=0 or Z=1
                0xa => self.emit_cond_nv(true),  // GE: N == V
                0xb => self.emit_cond_nv(false), // LT: N != V
                0xc => self.emit_cond_gt(),      // GT: Z=0 and N==V
                0xd => {
                    // LE: not GT.
                    self.emit_cond_le();
                }
                _ => {
                    // AL (and NV treated as AL per ARM): always true.
                    self.e.xor_rr(SCRATCH1, SCRATCH1, false);
                    self.e.alu_rr(0x85, SCRATCH1, SCRATCH1, false);
                }
            }
        }
        fn emit_cond_ls(&mut self) {
            // LS: C=0 or Z=1. ZF=1 iff ((nzcv & C) == 0) | (nzcv & Z).
            // Compute ((nzcv >> 29) & 1) ^ 1 | ((nzcv >> 30) & 1) in
            // scratch, then test it.
            const C: u32 = 1 << 16;
            const Z: u32 = 1 << 8;
            self.e.mov_rr(SCRATCH1, NZCV_REG, false);
            self.e.alu_ri(4, SCRATCH1, C as i32, false);
            self.e.shift_ri(5, SCRATCH1, 16, false); // C bit -> 0/1
            self.e.alu_ri(6, SCRATCH1, 1, false); // !C
            self.e.mov_rr(SCRATCH2, NZCV_REG, false);
            self.e.alu_ri(4, SCRATCH2, Z as i32, false);
            self.e.shift_ri(5, SCRATCH2, 8, false); // Z bit
            self.e.alu_rr(0x09, SCRATCH1, SCRATCH2, false);
            self.e.alu_rr(0x85, SCRATCH1, SCRATCH1, false);
            // ZF=1 iff result 0 iff not LS. Invert: cmp with 0 after
            // flipping bit0.
            self.e.alu_ri(6, SCRATCH1, 1, false);
            self.e.alu_rr(0x85, SCRATCH1, SCRATCH1, false);
        }
        fn emit_cond_nv(&mut self, equal: bool) {
            // Packed NZCV: N=bit0, V=bit24. N^V = (nzcv ^ (nzcv>>24)) & 1.
            self.e.mov_rr(SCRATCH1, NZCV_REG, false);
            self.e.mov_rr(SCRATCH2, NZCV_REG, false);
            self.e.shift_ri(5, SCRATCH2, 24, false);
            self.e.alu_rr(0x31, SCRATCH1, SCRATCH2, false);
            self.e.alu_ri(4, SCRATCH1, 1, false);
            if equal {
                self.e.alu_rr(0x85, SCRATCH1, SCRATCH1, false); // ZF=1 iff N==V
            } else {
                self.e.alu_ri(7, SCRATCH1, 1, false); // ZF=1 iff N!=V
            }
        }
        fn emit_cond_gt(&mut self) {
            // GT: Z=0 and N==V.
            self.e.mov_rr(SCRATCH1, NZCV_REG, false);
            self.e.mov_rr(SCRATCH2, NZCV_REG, false);
            self.e.shift_ri(5, SCRATCH2, 24, false);
            self.e.alu_rr(0x31, SCRATCH2, SCRATCH1, false);
            self.e.alu_ri(4, SCRATCH2, 1, false); // N^V
            self.e.alu_ri(6, SCRATCH2, 1, false); // N==V
            self.e.shift_ri(5, SCRATCH1, 8, false);
            self.e.alu_ri(4, SCRATCH1, 1, false); // Z
            self.e.alu_ri(6, SCRATCH1, 1, false); // !Z
            self.e.alu_rr(0x21, SCRATCH1, SCRATCH2, false);
            self.e.alu_ri(7, SCRATCH1, 1, false); // ZF=1 iff GT
        }
        fn emit_cond_le(&mut self) {
            // LE: Z=1 or N!=V.
            self.e.mov_rr(SCRATCH1, NZCV_REG, false);
            self.e.mov_rr(SCRATCH2, NZCV_REG, false);
            self.e.shift_ri(5, SCRATCH2, 24, false);
            self.e.alu_rr(0x31, SCRATCH2, SCRATCH1, false);
            self.e.alu_ri(4, SCRATCH2, 1, false); // N^V
            self.e.shift_ri(5, SCRATCH1, 8, false);
            self.e.alu_ri(4, SCRATCH1, 1, false); // Z
            self.e.alu_rr(0x09, SCRATCH1, SCRATCH2, false);
            self.e.alu_ri(7, SCRATCH1, 1, false); // ZF=1 iff LE
        }
    }

    fn sign_extend(value: u64, bits: u32) -> i64 {
        let shift = 64 - bits;
        ((value << shift) as i64) >> shift
    }
}

// ---------------------------------------------------------------------------
// Tests: differential against the interpreter + benchmark.
// ---------------------------------------------------------------------------
#[cfg(all(test, target_arch = "x86_64", target_os = "linux"))]
mod tests {
    use super::*;
    use std::time::Instant;

    const BASE: u64 = 0x1_0000;
    const RAM: usize = 0x1_0000;

    fn movz64(rd: u32, imm16: u32) -> u32 {
        0xd280_0000 | (imm16 << 5) | rd
    }
    fn movz64_hw(rd: u32, imm16: u32, hw: u32) -> u32 {
        0xd280_0000 | (hw << 21) | (imm16 << 5) | rd
    }
    fn add_imm64(rd: u32, rn: u32, imm12: u32) -> u32 {
        0x9100_0000 | (imm12 << 10) | (rn << 5) | rd
    }
    fn subs_imm64(rd: u32, rn: u32, imm12: u32) -> u32 {
        0xf100_0000 | (imm12 << 10) | (rn << 5) | rd
    }
    fn adds_reg64(rd: u32, rn: u32, rm: u32) -> u32 {
        0xab00_0000 | (rm << 16) | (rn << 5) | rd
    }
    fn cmp_reg64(rn: u32, rm: u32) -> u32 {
        0xeb00_001f | (rm << 16) | (rn << 5)
    }
    fn b_cond(cond: u32, offset_insns: i32) -> u32 {
        0x5400_0000 | (((offset_insns as u32) & 0x7_ffff) << 5) | cond
    }
    fn svc(imm: u32) -> u32 {
        0xd400_0001 | (imm << 5)
    }
    const RET: u32 = 0xd65f_03c0;

    /// Run the same program on interpreter and JIT; both must agree on
    /// registers, NZCV and outcome kind. Program runs at BASE with
    /// x30 = HALT_ADDRESS so RET halts, and ends with SVC #0 unless it
    /// returns.
    fn differential(program: &[u32]) -> (Cpu, Jit) {
        let mut cpu = Cpu::new(BASE, BASE + RAM as u64);
        cpu.x[30] = HALT_ADDRESS;
        let mut jit = Jit::with_program(cpu.clone(), BASE, program, RAM);
        let jit_result = jit.run(1_000_000);

        let mut memory = Memory::new();
        let mut bytes = vec![0u8; RAM];
        for (i, insn) in program.iter().enumerate() {
            bytes[i * 4..i * 4 + 4].copy_from_slice(&insn.to_le_bytes());
        }
        memory.map_bytes(BASE, bytes, Permissions::RWX).unwrap();
        let mut interp = Interpreter::new(cpu, memory);
        let interp_result = interp.run(1_000_000);

        assert_eq!(jit.cpu().x, interp.cpu.x, "registers diverge");
        assert_eq!(jit.cpu().sp, interp.cpu.sp, "sp diverges");
        assert_eq!(
            jit.cpu().nzcv,
            interp.cpu.nzcv,
            "nzcv diverges jit={:?} interp={:?} pc jit={:#x} interp={:#x}",
            jit.cpu().nzcv,
            interp.cpu.nzcv,
            jit.cpu().pc,
            interp.cpu.pc
        );
        match (&jit_result.outcome, &interp_result.outcome) {
            (JitOutcome::Halted, StepOutcome::Halted) => {}
            (JitOutcome::TrapSvc { imm: a, .. }, StepOutcome::TrapSvc { imm: b, .. }) => {
                assert_eq!(a, b);
            }
            (j, i) => panic!("outcomes diverge: jit={j:?} interp={i:?}"),
        }
        (interp.cpu.clone(), jit)
    }

    #[test]
    fn arithmetic_and_flags_match_interpreter() {
        // x0 = 40; x0 += 2; x1 = 42; cmp x0, x1; svc
        let program = [
            movz64(0, 40),
            add_imm64(0, 0, 2),
            movz64(1, 42),
            cmp_reg64(0, 1),
            svc(0),
        ];
        let (cpu, jit) = differential(&program);
        assert_eq!(cpu.x[0], 42);
        assert!(cpu.nzcv.z && cpu.nzcv.c);
        assert!(jit.stats().blocks_compiled >= 1);
        assert_eq!(jit.stats().fallbacks, 1, "only SVC falls back");
    }

    #[test]
    fn loop_sum_matches_interpreter() {
        // sum 1..=100 with internal back edge.
        let program = [
            movz64(0, 0),
            movz64(1, 1),
            movz64(2, 101),
            adds_reg64(0, 0, 1),
            add_imm64(1, 1, 1),
            cmp_reg64(1, 2),
            b_cond(0b0001, -3), // b.ne loop
            RET,
        ];
        let (cpu, jit) = differential(&program);
        assert_eq!(cpu.x[0], 5050);
        assert!(jit.stats().blocks_executed < 10, "loop must stay native");
    }

    #[test]
    fn memory_round_trip_and_fault() {
        // x1 = BASE+0x8000; x0 = 0x1234; str x0,[x1]; ldr x2,[x1,#16] after
        // str x0,[x1,#16]; ldr w3,[x1]; ret
        let str64 = |rt: u32, rn: u32, off: u32| 0xf900_0000 | ((off / 8) << 10) | (rn << 5) | rt;
        let ldr64 = |rt: u32, rn: u32, off: u32| 0xf940_0000 | ((off / 8) << 10) | (rn << 5) | rt;
        let ldr32 = |rt: u32, rn: u32, off: u32| 0xb940_0000 | ((off / 4) << 10) | (rn << 5) | rt;
        let program = [
            movz64_hw(1, 1, 1), // x1 = 0x10000 = BASE
            add_imm64(1, 1, 0x800),
            add_imm64(1, 1, 0x800),
            add_imm64(1, 1, 0x800),
            add_imm64(1, 1, 0x800), // x1 = BASE + 0x2000... adjust below
            movz64(0, 0x1234),
            str64(0, 1, 0),
            str64(0, 1, 16),
            ldr64(2, 1, 16),
            ldr32(3, 1, 0),
            RET,
        ];
        let (cpu, _jit) = differential(&program);
        assert_eq!(cpu.x[2], 0x1234);
        assert_eq!(cpu.x[3], 0x1234);

        // Out-of-range load faults at the exact pc, registers preserved.
        let program = [movz64(1, 0), ldr64(2, 1, 0), RET];
        let mut cpu = Cpu::new(BASE, BASE + RAM as u64);
        cpu.x[30] = HALT_ADDRESS;
        let mut jit = Jit::with_program(cpu, BASE, &program, RAM);
        let result = jit.run(1000);
        assert_eq!(result.outcome, JitOutcome::MemoryFault { pc: BASE + 4 });
        assert_eq!(jit.cpu().x[2], 0);
    }

    #[test]
    fn conditional_branches_all_conditions() {
        // For each cond, program: movz x0,#a; movz x1,#b; cmp x0,x1;
        // b.cond +2; movz x2,#1; movz x3,#7; ret. Differential covers it.
        for cond in 0..16u32 {
            for (a, b) in [(1u32, 2u32), (2, 1), (5, 5), (0, 0)] {
                let program = [
                    movz64(0, a),
                    movz64(1, b),
                    cmp_reg64(0, 1),
                    b_cond(cond, 2),
                    movz64(2, 1),
                    movz64(3, 7),
                    RET,
                ];
                differential(&program);
            }
        }
    }

    #[test]
    fn fallback_for_unsupported_then_continues() {
        // FP instruction (fadd s0,s0,s0 = 0x1e222800) is outside the JIT
        // subset; interpreter executes it, JIT resumes after.
        let program = [movz64(0, 5), 0x1e22_2800, add_imm64(0, 0, 37), RET];
        let (cpu, jit) = differential(&program);
        assert_eq!(cpu.x[0], 42);
        assert!(jit.stats().fallbacks >= 1);
    }

    #[test]
    fn wide_immediates_and_logic() {
        // x0 = 0x1234_5678_9abc_def0 via movz/movk chain; and/orr/eor;
        // mul; lsl/lsr/asr via UBFM/SBFM aliases; ret.
        let movk = |rd: u32, imm16: u32, hw: u32| 0xf280_0000 | (hw << 21) | (imm16 << 5) | rd;
        let and_imm = |rd: u32, rn: u32| {
            // AND x0, x0, #0xff: bitmask imm N=1 immr=0 imms=7
            0x9240_1c00 | (rn << 5) | rd
        };
        let mul = |rd: u32, rn: u32, rm: u32| 0x9b00_7c00 | (rm << 16) | (rn << 5) | rd;
        let lsl_imm = |rd: u32, rn: u32, shift: u32| {
            // UBFM rd, rn, #(-shift mod 64), #(63-shift)
            let immr = (64 - shift) % 64;
            let imms = 63 - shift;
            0xd340_0000 | (immr << 16) | (imms << 10) | (rn << 5) | rd
        };
        let program = [
            movz64(0, 0xdef0),
            movk(0, 0x9abc, 1),
            movk(0, 0x5678, 2),
            movk(0, 0x1234, 3),
            and_imm(1, 0), // x1 = 0xf0
            movz64(2, 6),
            mul(3, 1, 2),     // x3 = 0xf0 * 6 = 1440
            lsl_imm(4, 3, 2), // x4 = 5760
            RET,
        ];
        let (cpu, _jit) = differential(&program);
        assert_eq!(cpu.x[0], 0x1234_5678_9abc_def0);
        assert_eq!(cpu.x[1], 0xf0);
        assert_eq!(cpu.x[3], 1440);
        assert_eq!(cpu.x[4], 5760);
    }

    #[test]
    fn cbz_tbz_and_call() {
        // bl func; svc; func: movz x0,#0; cbz x0,+2; movz x1,#1;
        // movz x2,#8; tbz x2,#3,+2 (not taken, bit set); movz x3,#3; ret
        let bl = |off: i32| 0x9400_0000 | ((off as u32) & 0x03ff_ffff);
        let cbz = |rt: u32, off: i32| 0xb400_0000 | (((off as u32) & 0x7_ffff) << 5) | rt;
        let tbz = |rt: u32, bit: u32, off: i32| {
            0x3600_0000 | ((bit & 0x1f) << 19) | (((off as u32) & 0x3fff) << 5) | rt
        };
        let program = [
            bl(2),
            svc(0),
            movz64(0, 0),
            cbz(0, 2),
            movz64(1, 1),
            movz64(2, 8),
            tbz(2, 3, 2),
            movz64(3, 3),
            RET,
        ];
        let (cpu, _jit) = differential(&program);
        assert_eq!(cpu.x[1], 0, "cbz taken skips");
        assert_eq!(cpu.x[3], 3, "tbz not taken falls through");
    }

    /// Benchmark: 10M iterations x 3 instructions = 30M guest insns.
    /// Run with: cargo test -- --ignored --nocapture bench
    #[test]
    #[ignore = "benchmark, run explicitly"]
    fn bench_loop_30m() {
        let n: u32 = 10_000_000;
        // x0 = 0; x1 = n (movz + movk); loop: add x0,x0,#1;
        // subs x1,x1,#1; b.ne loop; ret
        let movk = |rd: u32, imm16: u32, hw: u32| 0xf280_0000 | (hw << 21) | (imm16 << 5) | rd;
        let program = [
            movz64(0, 0),
            movz64(1, n & 0xffff),
            movk(1, n >> 16, 1),
            add_imm64(0, 0, 1),
            subs_imm64(1, 1, 1),
            b_cond(0b0001, -2),
            RET,
        ];
        let insns = f64::from(n) * 3.0 + 4.0;

        let mut cpu = Cpu::new(BASE, BASE + RAM as u64);
        cpu.x[30] = HALT_ADDRESS;
        let mut jit = Jit::with_program(cpu.clone(), BASE, &program, RAM);
        let t = Instant::now();
        let result = jit.run(u64::MAX / 2);
        let jit_secs = t.elapsed().as_secs_f64();
        assert_eq!(result.outcome, JitOutcome::Halted);
        assert_eq!(jit.cpu().x[0], u64::from(n));
        println!(
            "JIT: {:.1} MIPS ({:.3}s for {:.0} insns, blocks={})",
            insns / jit_secs / 1e6,
            jit_secs,
            insns,
            jit.stats().blocks_compiled
        );

        let mut memory = Memory::new();
        let mut bytes = vec![0u8; RAM];
        for (i, insn) in program.iter().enumerate() {
            bytes[i * 4..i * 4 + 4].copy_from_slice(&insn.to_le_bytes());
        }
        memory.map_bytes(BASE, bytes, Permissions::RWX).unwrap();
        let mut interp = Interpreter::new(cpu, memory);
        let t = Instant::now();
        let result = interp.run(u64::MAX / 2);
        let interp_secs = t.elapsed().as_secs_f64();
        assert_eq!(result.outcome, StepOutcome::Halted);
        println!(
            "Interpreter: {:.1} MIPS ({:.3}s)",
            insns / interp_secs / 1e6,
            interp_secs
        );
        println!("Speedup: {:.1}x", interp_secs / jit_secs);
    }
}
