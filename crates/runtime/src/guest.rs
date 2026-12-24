//! Guest process loader: maps an AArch64 `ET_DYN` ELF into the
//! [`ff_aarch64`] interpreter, applies dynamic relocations and executes
//! guest entry points.
//!
//! This is the first milestone that actually runs ARM64 code (through the
//! interpreter) instead of only inspecting it. Scope is deliberately
//! narrow and explicit:
//!
//! - ELF64, little-endian, AArch64, `ET_DYN` only.
//! - `PT_LOAD` segments mapped at a chosen load base with R/W/X
//!   permissions from the segment flags; `p_memsz > p_filesz` is zeroed
//!   (BSS).
//! - Relocations: `R_AARCH64_NONE`, `RELATIVE`, `GLOB_DAT`, `JUMP_SLOT`,
//!   `ABS64`, `ABS32`, `ABS16`, `PREL64`, `PREL32`. TLS relocations,
//!   `IRELATIVE` and anything else are explicit errors, never guessed.
//! - Imported symbols are resolved by a caller-provided resolver to guest
//!   stub addresses. Unresolved imports are an error listing every missing
//!   symbol (weak undefined symbols resolve to 0, per ELF semantics); no
//!   address is ever invented.
//! - A guest stack is mapped and `sp` starts 16-byte aligned.
//! - `SVC` traps can be serviced by a caller callback; without one the
//!   trap is returned to the caller untouched.
//!
//! Not yet: multiple libraries with cross-library symbol resolution,
//! `DT_INIT` (only `DT_INIT_ARRAY` is exposed by the ELF parser), TLS
//! setup, thread creation, or a JIT. Those remain separate milestones.

use std::fmt;

use ff_aarch64::{Cpu, Interpreter, MemoryError, Permissions, StepOutcome, HALT_ADDRESS};
use ff_elf_loader::{parse_elf, ElfClass, ElfError, ElfInfo, Endianness, Machine, Segment};

use crate::host::{DispatchOutcome, HostBridge, HOST_SVC_IMM};

/// Default guest load base for the first library.
pub const DEFAULT_LOAD_BASE: u64 = 0x1000_0000;
/// Default guest stack size (1 MiB).
pub const DEFAULT_STACK_SIZE: u64 = 1024 * 1024;
/// Default top of the guest stack (stack grows down from here).
pub const DEFAULT_STACK_TOP: u64 = 0x8000_0000;

// AArch64 dynamic relocation types handled by this loader.
const R_AARCH64_NONE: u32 = 0;
const R_AARCH64_ABS64: u32 = 257;
const R_AARCH64_ABS32: u32 = 258;
const R_AARCH64_ABS16: u32 = 259;
const R_AARCH64_PREL64: u32 = 260;
const R_AARCH64_PREL32: u32 = 261;
const R_AARCH64_GLOB_DAT: u32 = 1025;
const R_AARCH64_JUMP_SLOT: u32 = 1026;
const R_AARCH64_RELATIVE: u32 = 1027;

/// Where the library and its stack live in guest address space.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GuestConfig {
    pub load_base: u64,
    pub stack_size: u64,
    pub stack_top: u64,
}

impl Default for GuestConfig {
    fn default() -> Self {
        Self {
            load_base: DEFAULT_LOAD_BASE,
            stack_size: DEFAULT_STACK_SIZE,
            stack_top: DEFAULT_STACK_TOP,
        }
    }
}

/// Resolves an imported symbol name to a guest address (typically a stub
/// the runtime provides for a Bionic/Android system function).
///
/// Returning `None` means "not provided": loading then fails with
/// [`GuestError::UnresolvedSymbols`] unless the symbol is weak.
pub trait SymbolResolver {
    fn resolve(&mut self, name: &str) -> Option<u64>;
}

impl<F> SymbolResolver for F
where
    F: FnMut(&str) -> Option<u64>,
{
    fn resolve(&mut self, name: &str) -> Option<u64> {
        self(name)
    }
}

/// A resolver that provides nothing; every strong import fails to load.
#[must_use]
pub fn no_symbols(_name: &str) -> Option<u64> {
    None
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GuestError {
    Elf(ElfError),
    /// The object is not something this loader can run (wrong class,
    /// machine, type or endianness).
    Unsupported(String),
    /// The object is malformed for loading purposes.
    Invalid(String),
    /// Strong imported symbols the resolver did not provide.
    UnresolvedSymbols(Vec<String>),
    /// A relocation type this loader does not implement (TLS, IRELATIVE…).
    UnsupportedRelocation {
        kind: u32,
        type_name: String,
        offset: u64,
    },
    Memory(MemoryError),
    /// Execution stopped for a reason other than a clean return.
    Execution(CallOutcome),
}

impl fmt::Display for GuestError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Elf(e) => write!(f, "{e}"),
            Self::Unsupported(m) => write!(f, "unsupported guest object: {m}"),
            Self::Invalid(m) => write!(f, "invalid guest object: {m}"),
            Self::UnresolvedSymbols(names) => {
                write!(f, "unresolved imported symbols: {}", names.join(", "))
            }
            Self::UnsupportedRelocation {
                kind,
                type_name,
                offset,
            } => write!(
                f,
                "unsupported relocation {type_name} ({kind}) at guest offset {offset:#x}"
            ),
            Self::Memory(e) => write!(f, "{e}"),
            Self::Execution(outcome) => write!(f, "guest execution stopped: {outcome:?}"),
        }
    }
}

impl std::error::Error for GuestError {}

impl From<ElfError> for GuestError {
    fn from(error: ElfError) -> Self {
        Self::Elf(error)
    }
}

impl From<MemoryError> for GuestError {
    fn from(error: MemoryError) -> Self {
        Self::Memory(error)
    }
}

pub type GuestResult<T> = Result<T, GuestError>;

/// How a guest call ended.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CallOutcome {
    /// Guest returned via `x30 == HALT_ADDRESS`; value is `x0`.
    Returned(u64),
    /// `SVC #imm` with no callback, or the callback asked to stop.
    TrapSvc {
        imm: u16,
        pc: u64,
    },
    Breakpoint {
        imm: u16,
        pc: u64,
    },
    Unsupported {
        pc: u64,
        encoding: u32,
    },
    MemoryFault(MemoryError),
    /// Instruction budget exhausted while the guest was still runnable.
    InstructionLimit {
        instructions: u64,
    },
    /// Guest called `exit`/`abort` through the host bridge.
    Exited(i32),
    /// A host bridge handler returned an error. Execution stopped;
    /// nothing was silently patched over.
    HostError {
        name: String,
        message: String,
    },
}

/// What an SVC callback decides after servicing (or refusing) a trap.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SvcDecision {
    /// Resume guest execution at the instruction after the `SVC`.
    Continue,
    /// Stop and return [`CallOutcome::TrapSvc`] to the caller.
    Stop,
}

/// A loaded guest library plus its interpreter state.
#[derive(Debug)]
pub struct GuestProcess {
    interpreter: Interpreter,
    elf: ElfInfo,
    config: GuestConfig,
    bridge: Option<HostBridge>,
}

impl GuestProcess {
    /// Load with the default config (base [`DEFAULT_LOAD_BASE`], 1 MiB
    /// stack below [`DEFAULT_STACK_TOP`]).
    pub fn load(bytes: &[u8], resolver: &mut dyn SymbolResolver) -> GuestResult<Self> {
        Self::load_with_config(bytes, GuestConfig::default(), resolver)
    }

    /// Map segments, map the stack and apply all dynamic relocations.
    ///
    /// On error nothing is returned and no partial process escapes; in
    /// particular unresolved imports and unsupported relocations abort the
    /// load instead of being patched over.
    pub fn load_with_config(
        bytes: &[u8],
        config: GuestConfig,
        resolver: &mut dyn SymbolResolver,
    ) -> GuestResult<Self> {
        let elf = parse_elf(bytes)?;
        validate(&elf, &config)?;

        let mut interpreter = Interpreter::new(
            Cpu::new(
                config.load_base.wrapping_add(elf.entry_point),
                config.stack_top & !0xf,
            ),
            ff_aarch64::Memory::new(),
        );

        map_segments(&mut interpreter, bytes, &elf, &config)?;
        map_stack(&mut interpreter, &config)?;
        apply_relocations(&mut interpreter, &elf, &config, resolver)?;

        Ok(Self {
            interpreter,
            elf,
            config,
            bridge: None,
        })
    }

    /// Load resolving imports through `bridge` (stub addresses), then
    /// attach it: stub page and guest heap are mapped and bridge `SVC`s
    /// dispatch automatically in [`Self::call`]. Unknown imports still
    /// fail the load with [`GuestError::UnresolvedSymbols`].
    pub fn load_with_bridge(bytes: &[u8], bridge: HostBridge) -> GuestResult<Self> {
        Self::load_with_bridge_config(bytes, GuestConfig::default(), bridge)
    }

    pub fn load_with_bridge_config(
        bytes: &[u8],
        config: GuestConfig,
        bridge: HostBridge,
    ) -> GuestResult<Self> {
        let mut process = {
            let mut resolver = bridge.resolver();
            Self::load_with_config(bytes, config, &mut resolver)?
        };
        process.attach_bridge(bridge)?;
        Ok(process)
    }

    /// Map the bridge stub page + heap and start dispatching bridge
    /// `SVC`s. Fails if a bridge is already attached or the regions
    /// overlap existing mappings.
    pub fn attach_bridge(&mut self, bridge: HostBridge) -> GuestResult<()> {
        if self.bridge.is_some() {
            return Err(GuestError::Invalid(
                "a host bridge is already attached".into(),
            ));
        }
        bridge.map_into(&mut self.interpreter.memory)?;
        self.bridge = Some(bridge);
        Ok(())
    }

    #[must_use]
    pub fn bridge(&self) -> Option<&HostBridge> {
        self.bridge.as_ref()
    }

    /// Register more host functions after loading; the stub page is
    /// pre-filled, so late registration works.
    pub fn bridge_mut(&mut self) -> Option<&mut HostBridge> {
        self.bridge.as_mut()
    }

    #[must_use]
    pub fn config(&self) -> GuestConfig {
        self.config
    }

    #[must_use]
    pub fn elf(&self) -> &ElfInfo {
        &self.elf
    }

    /// Guest address of the ELF entry point (`e_entry` relocated).
    #[must_use]
    pub fn entry_point(&self) -> u64 {
        self.config.load_base.wrapping_add(self.elf.entry_point)
    }

    /// Guest address of a defined dynamic symbol, if present.
    #[must_use]
    pub fn symbol_address(&self, name: &str) -> Option<u64> {
        self.elf
            .symbols
            .iter()
            .find(|s| s.name == name && !s.is_undefined())
            .map(|s| self.config.load_base.wrapping_add(s.value))
    }

    #[must_use]
    pub fn cpu(&self) -> &Cpu {
        &self.interpreter.cpu
    }

    pub fn cpu_mut(&mut self) -> &mut Cpu {
        &mut self.interpreter.cpu
    }

    #[must_use]
    pub fn interpreter(&self) -> &Interpreter {
        &self.interpreter
    }

    pub fn interpreter_mut(&mut self) -> &mut Interpreter {
        &mut self.interpreter
    }

    /// Map extra guest memory (for example stub code the resolver pointed
    /// imports at). Fails on overlap with existing regions.
    pub fn map_bytes(
        &mut self,
        base: u64,
        bytes: Vec<u8>,
        permissions: Permissions,
    ) -> GuestResult<()> {
        self.interpreter
            .memory
            .map_bytes(base, bytes, permissions)?;
        Ok(())
    }

    /// Read a guest `u64` (diagnostics and tests).
    pub fn read_u64(&self, address: u64) -> GuestResult<u64> {
        Ok(self.interpreter.memory.read_int(address, 8)?)
    }

    /// Call a guest function: `x0..x7 = args`, `x30 = HALT_ADDRESS`,
    /// fresh 16-byte-aligned stack. `SVC` traps are returned, not handled.
    pub fn call(&mut self, address: u64, args: [u64; 8], max_instructions: u64) -> CallOutcome {
        self.call_with_svc(address, args, max_instructions, &mut |_, _| {
            SvcDecision::Stop
        })
    }

    /// Like [`Self::call`], but each `SVC #imm` is offered to `on_svc`
    /// with mutable CPU state (arguments in `x0..`, syscall number in `x8`
    /// for Linux/Android). The callback writes results into registers and
    /// decides whether execution resumes.
    pub fn call_with_svc(
        &mut self,
        address: u64,
        args: [u64; 8],
        max_instructions: u64,
        on_svc: &mut dyn FnMut(u16, &mut Cpu) -> SvcDecision,
    ) -> CallOutcome {
        let cpu = &mut self.interpreter.cpu;
        cpu.x[..8].copy_from_slice(&args);
        cpu.x[30] = HALT_ADDRESS;
        cpu.sp = self.config.stack_top & !0xf;
        cpu.pc = address;
        cpu.halted = false;

        let mut remaining = max_instructions;
        let mut executed_total = 0u64;
        loop {
            let run = self.interpreter.run(remaining);
            executed_total += run.instructions;
            remaining = remaining.saturating_sub(run.instructions);
            match run.outcome {
                StepOutcome::Halted => {
                    return CallOutcome::Returned(self.interpreter.cpu.x[0]);
                }
                StepOutcome::TrapSvc { imm, pc } => {
                    if imm == HOST_SVC_IMM {
                        // Bridge call: dispatch to the Rust handler and
                        // resume at the stub's `ret`. Foreign SVCs fall
                        // through to the caller callback below.
                        if let Some(mut bridge) = self.bridge.take() {
                            let outcome = bridge
                                .dispatch(&mut self.interpreter.cpu, &mut self.interpreter.memory);
                            self.bridge = Some(bridge);
                            match outcome {
                                DispatchOutcome::Continue => {
                                    if remaining == 0 {
                                        return CallOutcome::InstructionLimit {
                                            instructions: executed_total,
                                        };
                                    }
                                    continue;
                                }
                                DispatchOutcome::Exited(code) => {
                                    return CallOutcome::Exited(code);
                                }
                                DispatchOutcome::Error { name, message } => {
                                    return CallOutcome::HostError { name, message };
                                }
                            }
                        }
                    }
                    match on_svc(imm, &mut self.interpreter.cpu) {
                        SvcDecision::Continue => {
                            if remaining == 0 {
                                return CallOutcome::InstructionLimit {
                                    instructions: executed_total,
                                };
                            }
                        }
                        SvcDecision::Stop => return CallOutcome::TrapSvc { imm, pc },
                    }
                }
                StepOutcome::Breakpoint { imm, pc } => {
                    return CallOutcome::Breakpoint { imm, pc };
                }
                StepOutcome::Unsupported { pc, encoding } => {
                    return CallOutcome::Unsupported { pc, encoding };
                }
                StepOutcome::MemoryFault(error) => return CallOutcome::MemoryFault(error),
                StepOutcome::Executed => {
                    return CallOutcome::InstructionLimit {
                        instructions: executed_total,
                    };
                }
            }
        }
    }

    /// Execute every `DT_INIT_ARRAY` entry in order (after relocation, so
    /// the pointers read from guest memory are final). Returns each
    /// initializer's `x0`. Any non-return outcome aborts with
    /// [`GuestError::Execution`].
    pub fn run_init_array(&mut self, max_instructions_each: u64) -> GuestResult<Vec<u64>> {
        let Some(array_address) = self.elf.dynamic.init_array_address else {
            return Ok(Vec::new());
        };
        let count = (self.elf.dynamic.init_array_size / 8) as usize;
        let mut results = Vec::with_capacity(count);
        for index in 0..count {
            let slot = self
                .config
                .load_base
                .wrapping_add(array_address)
                .wrapping_add((index as u64) * 8);
            let target = self.read_u64(slot)?;
            if target == 0 || target == u64::MAX {
                // Linkers use 0 / -1 as "no initializer" filler.
                continue;
            }
            match self.call(target, [0; 8], max_instructions_each) {
                CallOutcome::Returned(value) => results.push(value),
                other => return Err(GuestError::Execution(other)),
            }
        }
        Ok(results)
    }
}

fn validate(elf: &ElfInfo, config: &GuestConfig) -> GuestResult<()> {
    if elf.class != ElfClass::Elf64 {
        return Err(GuestError::Unsupported(
            "only ELF64 objects can be loaded as guest code".into(),
        ));
    }
    if elf.endianness != Endianness::Little {
        return Err(GuestError::Unsupported(
            "only little-endian AArch64 objects are supported".into(),
        ));
    }
    if elf.machine != Machine::Aarch64 {
        return Err(GuestError::Unsupported(format!(
            "machine is {}, not AArch64",
            elf.machine
        )));
    }
    if !elf.is_shared_object() {
        return Err(GuestError::Unsupported(format!(
            "ELF type {} is not ET_DYN (shared object / PIE)",
            elf.elf_type
        )));
    }
    if config.stack_size == 0 || config.stack_top < config.stack_size {
        return Err(GuestError::Invalid(
            "guest stack size/top are not usable".into(),
        ));
    }
    if !elf.segments.iter().any(Segment::is_load) {
        return Err(GuestError::Invalid("no PT_LOAD segments".into()));
    }
    Ok(())
}

struct MergedSegment {
    start: u64, // guest address
    end: u64,   // guest address, exclusive
    permissions: Permissions,
    data: Vec<u8>,
}

fn map_segments(
    interpreter: &mut Interpreter,
    bytes: &[u8],
    elf: &ElfInfo,
    config: &GuestConfig,
) -> GuestResult<()> {
    let stack_base = config.stack_top - config.stack_size;
    let mut merged: Vec<MergedSegment> = Vec::new();

    for segment in elf.segments.iter().filter(|s| s.is_load()) {
        if segment.file_size > segment.memory_size {
            return Err(GuestError::Invalid(format!(
                "PT_LOAD at {:#x}: p_filesz {:#x} exceeds p_memsz {:#x}",
                segment.virtual_address, segment.file_size, segment.memory_size
            )));
        }
        if segment.alignment > 1 {
            if !segment.alignment.is_power_of_two() {
                return Err(GuestError::Invalid(format!(
                    "PT_LOAD at {:#x}: alignment {:#x} is not a power of two",
                    segment.virtual_address, segment.alignment
                )));
            }
            if segment.virtual_address % segment.alignment != segment.offset % segment.alignment {
                return Err(GuestError::Invalid(format!(
                    "PT_LOAD at {:#x}: p_vaddr/p_offset are not congruent modulo alignment {:#x}",
                    segment.virtual_address, segment.alignment
                )));
            }
            if config.load_base % segment.alignment != 0 {
                return Err(GuestError::Invalid(format!(
                    "load base {:#x} is not aligned to PT_LOAD alignment {:#x}",
                    config.load_base, segment.alignment
                )));
            }
        }
        let file_start = usize::try_from(segment.offset).map_err(|_| {
            GuestError::Invalid(format!(
                "PT_LOAD offset {:#x} does not fit host memory",
                segment.offset
            ))
        })?;
        let file_len = usize::try_from(segment.file_size).map_err(|_| {
            GuestError::Invalid(format!(
                "PT_LOAD file size {:#x} does not fit host memory",
                segment.file_size
            ))
        })?;
        let mem_len = usize::try_from(segment.memory_size).map_err(|_| {
            GuestError::Invalid(format!(
                "PT_LOAD memory size {:#x} does not fit host memory",
                segment.memory_size
            ))
        })?;
        let file_bytes = bytes
            .get(file_start..file_start.saturating_add(file_len))
            .ok_or_else(|| {
                GuestError::Invalid(format!(
                    "PT_LOAD at {:#x} extends past end of file",
                    segment.virtual_address
                ))
            })?;

        let start = config
            .load_base
            .checked_add(segment.virtual_address)
            .ok_or_else(|| GuestError::Invalid("PT_LOAD guest address overflows".into()))?;
        let end = start
            .checked_add(segment.memory_size)
            .ok_or_else(|| GuestError::Invalid("PT_LOAD guest end address overflows".into()))?;
        if start < config.stack_top && stack_base < end {
            return Err(GuestError::Invalid(format!(
                "PT_LOAD guest range {start:#x}..{end:#x} overlaps the guest stack \
                 {stack_base:#x}..{:#x}",
                config.stack_top
            )));
        }
        if segment.memory_size == 0 {
            continue;
        }

        let mut permissions = Permissions(0);
        if segment.readable() {
            permissions = permissions | Permissions::READ;
        }
        if segment.writable() {
            permissions = permissions | Permissions::WRITE;
        }
        if segment.executable() {
            permissions = permissions | Permissions::EXECUTE;
        }
        if permissions == Permissions(0) {
            // A PT_LOAD with no permissions still occupies address space;
            // map it read-only so relocations targeting it fail loudly
            // instead of the segment silently vanishing.
            permissions = Permissions::READ;
        }

        let mut data = vec![0u8; mem_len]; // BSS tail stays zero.
        data[..file_len].copy_from_slice(file_bytes);

        // Merge with any overlapping range (linkers sometimes share a page
        // between segments). Permissions become the union for the merged
        // range; later segments overlay earlier bytes, as a real loader's
        // page mapping would leave them.
        if let Some(existing) = merged.iter_mut().find(|m| start < m.end && m.start < end) {
            let new_start = existing.start.min(start);
            let new_end = existing.end.max(end);
            let mut new_data = vec![0u8; (new_end - new_start) as usize];
            let old_offset = (existing.start - new_start) as usize;
            new_data[old_offset..old_offset + existing.data.len()].copy_from_slice(&existing.data);
            let offset = (start - new_start) as usize;
            new_data[offset..offset + data.len()].copy_from_slice(&data);
            existing.start = new_start;
            existing.end = new_end;
            existing.data = new_data;
            existing.permissions = existing.permissions | permissions;
        } else {
            merged.push(MergedSegment {
                start,
                end,
                permissions,
                data,
            });
        }
    }

    for segment in merged {
        interpreter
            .memory
            .map_bytes(segment.start, segment.data, segment.permissions)?;
    }
    Ok(())
}

fn map_stack(interpreter: &mut Interpreter, config: &GuestConfig) -> GuestResult<()> {
    let stack_base = config.stack_top - config.stack_size;
    let size = usize::try_from(config.stack_size)
        .map_err(|_| GuestError::Invalid("guest stack size does not fit host memory".into()))?;
    interpreter.memory.map(stack_base, size, Permissions::RW)?;
    Ok(())
}

fn apply_relocations(
    interpreter: &mut Interpreter,
    elf: &ElfInfo,
    config: &GuestConfig,
    resolver: &mut dyn SymbolResolver,
) -> GuestResult<()> {
    let base = config.load_base;
    let mut unresolved: Vec<String> = Vec::new();

    for relocation in &elf.relocations {
        let target = base.wrapping_add(relocation.offset);
        // REL-style entries keep the addend in place; AArch64 dynamic
        // relocations are RELA in practice, but read it back if absent.
        let addend = match relocation.addend {
            Some(value) => value,
            None => interpreter.memory.read_int(target, 8)? as i64,
        };

        let symbol_value =
            |resolver: &mut dyn SymbolResolver, unresolved: &mut Vec<String>| -> GuestResult<u64> {
                if relocation.symbol_index == 0 {
                    return Ok(0);
                }
                let Some(symbol) = elf.symbols.get(relocation.symbol_index) else {
                    return Err(GuestError::Invalid(format!(
                        "relocation at {:#x} references missing symbol index {}",
                        relocation.offset, relocation.symbol_index
                    )));
                };
                if !symbol.is_undefined() {
                    return Ok(base.wrapping_add(symbol.value));
                }
                if let Some(address) = resolver.resolve(&symbol.name) {
                    return Ok(address);
                }
                if symbol.binding() == 2 {
                    // Weak undefined: ELF semantics resolve to 0.
                    return Ok(0);
                }
                if !unresolved.contains(&symbol.name) {
                    unresolved.push(symbol.name.clone());
                }
                Ok(0) // placeholder; load fails below before returning
            };

        let (value, size): (u64, u32) = match relocation.kind {
            R_AARCH64_NONE => continue,
            R_AARCH64_RELATIVE => (base.wrapping_add(addend as u64), 8),
            R_AARCH64_GLOB_DAT | R_AARCH64_JUMP_SLOT | R_AARCH64_ABS64 => {
                let s = symbol_value(resolver, &mut unresolved)?;
                (s.wrapping_add(addend as u64), 8)
            }
            R_AARCH64_ABS32 => {
                let s = symbol_value(resolver, &mut unresolved)?;
                (s.wrapping_add(addend as u64), 4)
            }
            R_AARCH64_ABS16 => {
                let s = symbol_value(resolver, &mut unresolved)?;
                (s.wrapping_add(addend as u64), 2)
            }
            R_AARCH64_PREL64 => {
                let s = symbol_value(resolver, &mut unresolved)?;
                (s.wrapping_add(addend as u64).wrapping_sub(target), 8)
            }
            R_AARCH64_PREL32 => {
                let s = symbol_value(resolver, &mut unresolved)?;
                (s.wrapping_add(addend as u64).wrapping_sub(target), 4)
            }
            _ => {
                return Err(GuestError::UnsupportedRelocation {
                    kind: relocation.kind,
                    type_name: relocation.type_name.clone(),
                    offset: relocation.offset,
                });
            }
        };
        interpreter.memory.write_int(target, size, value)?;
    }

    if unresolved.is_empty() {
        Ok(())
    } else {
        Err(GuestError::UnresolvedSymbols(unresolved))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Synthetic ELF64 AArch64 ET_DYN layout (file offset == vaddr):
    //   RX PT_LOAD 0x0000..0x1000, RW PT_LOAD 0x1000..0x2000 (filesz 0x400)
    //   code: 0x100 add_fn, 0x110 read_got, 0x120 call_import,
    //         0x130 stub_const, 0x140 svc_fn, 0x150 init_fn
    //   RW:   0x1000 GOT[0] RELATIVE->0x1100, 0x1008 GOT[1] JUMP_SLOT
    //         imported_fn, 0x1010 ABS64 exported_fn, 0x1018 init_array[0]
    //         RELATIVE->0x150, 0x1020 init_flag, 0x1100 data qword,
    //         0x1200 dynstr, 0x1240 dynsym, 0x1290 hash, 0x12b0 rela,
    //         0x1320 dynamic
    const ADD_FN: u64 = 0x100;
    const READ_GOT: u64 = 0x110;
    const CALL_IMPORT: u64 = 0x120;
    const STUB_CONST: u64 = 0x130;
    const SVC_FN: u64 = 0x140;
    const DATA_VALUE: u64 = 0x1122_3344_5566_7788;

    fn put_u16(buf: &mut [u8], at: usize, value: u16) {
        buf[at..at + 2].copy_from_slice(&value.to_le_bytes());
    }
    fn put_u32(buf: &mut [u8], at: usize, value: u32) {
        buf[at..at + 4].copy_from_slice(&value.to_le_bytes());
    }
    fn put_u64(buf: &mut [u8], at: usize, value: u64) {
        buf[at..at + 8].copy_from_slice(&value.to_le_bytes());
    }
    fn put_i64(buf: &mut [u8], at: usize, value: i64) {
        buf[at..at + 8].copy_from_slice(&value.to_le_bytes());
    }
    fn put_insn(buf: &mut [u8], at: usize, insn: u32) {
        put_u32(buf, at, insn);
    }

    fn build_elf(extra_rela: Option<(u64, u32, u32, i64)>) -> Vec<u8> {
        let mut buf = vec![0u8; 0x1400];
        // ELF header.
        buf[0..4].copy_from_slice(b"\x7fELF");
        buf[4] = 2; // ELF64
        buf[5] = 1; // little-endian
        buf[6] = 1; // version
        put_u16(&mut buf, 16, 3); // ET_DYN
        put_u16(&mut buf, 18, 183); // EM_AARCH64
        put_u32(&mut buf, 20, 1);
        put_u64(&mut buf, 24, ADD_FN); // e_entry
        put_u64(&mut buf, 32, 64); // e_phoff
        put_u16(&mut buf, 52, 64); // e_ehsize
        put_u16(&mut buf, 54, 56); // e_phentsize
        put_u16(&mut buf, 56, 3); // e_phnum

        // Program headers: RX load, RW load, dynamic.
        let phdr = |buf: &mut [u8],
                    index: usize,
                    kind: u32,
                    flags: u32,
                    offset: u64,
                    vaddr: u64,
                    filesz: u64,
                    memsz: u64,
                    align: u64| {
            let at = 64 + index * 56;
            put_u32(buf, at, kind);
            put_u32(buf, at + 4, flags);
            put_u64(buf, at + 8, offset);
            put_u64(buf, at + 16, vaddr);
            put_u64(buf, at + 24, vaddr); // p_paddr
            put_u64(buf, at + 32, filesz);
            put_u64(buf, at + 40, memsz);
            put_u64(buf, at + 48, align);
        };
        phdr(&mut buf, 0, 1, 5, 0, 0, 0x1000, 0x1000, 0x1000); // R+X
        phdr(&mut buf, 1, 1, 6, 0x1000, 0x1000, 0x400, 0x1000, 0x1000); // R+W, BSS tail
        phdr(&mut buf, 2, 2, 6, 0x1320, 0x1320, 11 * 16, 11 * 16, 8); // PT_DYNAMIC

        // Guest code (encodings by bit fields):
        // add x0, x0, x1 = 0x8B01_0000 ; ret = 0xD65F_03C0
        put_insn(&mut buf, 0x100, 0x8B01_0000);
        put_insn(&mut buf, 0x104, 0xD65F_03C0);
        // read_got: adrp x1, 0x1000 ; ldr x1, [x1] ; ldr x0, [x1] ; ret
        put_insn(&mut buf, 0x110, 0xB000_0001);
        put_insn(&mut buf, 0x114, 0xF940_0021);
        put_insn(&mut buf, 0x118, 0xF940_0020);
        put_insn(&mut buf, 0x11c, 0xD65F_03C0);
        // call_import: adrp x16, 0x1000 ; ldr x16, [x16, #8] ; br x16
        put_insn(&mut buf, 0x120, 0xB000_0010);
        put_insn(&mut buf, 0x124, 0xF940_0610);
        put_insn(&mut buf, 0x128, 0xD61F_0200);
        // stub_const: movz x0, #42 ; ret
        put_insn(&mut buf, 0x130, 0xD280_0540);
        put_insn(&mut buf, 0x134, 0xD65F_03C0);
        // svc_fn: svc #0 ; add x0, x0, #1 ; ret
        put_insn(&mut buf, 0x140, 0xD400_0001);
        put_insn(&mut buf, 0x144, 0x9100_0400);
        put_insn(&mut buf, 0x148, 0xD65F_03C0);
        // init_fn: adrp x1, 0x1000 ; movz x0, #7 ; str x0, [x1, #0x20] ; ret
        put_insn(&mut buf, 0x150, 0xB000_0001);
        put_insn(&mut buf, 0x154, 0xD280_00E0);
        put_insn(&mut buf, 0x158, 0xF900_1020);
        put_insn(&mut buf, 0x15c, 0xD65F_03C0);

        // Data pointed to by GOT[0].
        put_u64(&mut buf, 0x1100, DATA_VALUE);

        // dynstr: "\0imported_fn\0exported_fn\0" (imported at 1, exported at 13)
        buf[0x1200..0x1219].copy_from_slice(b"\0imported_fn\0exported_fn\0");
        // dynsym: null, imported_fn (undef), exported_fn (defined at 0x100)
        let sym = |buf: &mut [u8], index: usize, name: u32, info: u8, shndx: u16, value: u64| {
            let at = 0x1240 + index * 24;
            put_u32(buf, at, name);
            buf[at + 4] = info; // GLOBAL FUNC = 0x12
            put_u16(buf, at + 6, shndx);
            put_u64(buf, at + 8, value);
            put_u64(buf, at + 16, 8);
        };
        sym(&mut buf, 1, 1, 0x12, 0, 0);
        sym(&mut buf, 2, 13, 0x12, 1, ADD_FN);
        // DT_HASH: nbucket=1, nchain=3
        put_u32(&mut buf, 0x1290, 1);
        put_u32(&mut buf, 0x1294, 3);
        // RELA entries.
        let mut relas: Vec<(u64, u32, u32, i64)> = vec![
            (0x1000, 0, 1027, 0x1100), // RELATIVE -> data
            (0x1008, 1, 1026, 0),      // JUMP_SLOT imported_fn
            (0x1010, 2, 257, 0),       // ABS64 exported_fn
            (0x1018, 0, 1027, 0x150),  // RELATIVE -> init_fn
        ];
        if let Some(extra) = extra_rela {
            relas.push(extra);
        }
        for (index, (offset, symbol, kind, addend)) in relas.iter().enumerate() {
            let at = 0x12b0 + index * 24;
            put_u64(&mut buf, at, *offset);
            put_u64(
                &mut buf,
                at + 8,
                (u64::from(*symbol) << 32) | u64::from(*kind),
            );
            put_i64(&mut buf, at + 16, *addend);
        }
        // Dynamic entries.
        let dynamic: [(i64, u64); 11] = [
            (4, 0x1290),                    // DT_HASH
            (5, 0x1200),                    // DT_STRTAB
            (6, 0x1240),                    // DT_SYMTAB
            (10, 25),                       // DT_STRSZ
            (11, 24),                       // DT_SYMENT
            (7, 0x12b0),                    // DT_RELA
            (8, (relas.len() * 24) as u64), // DT_RELASZ
            (9, 24),                        // DT_RELAENT
            (25, 0x1018),                   // DT_INIT_ARRAY
            (27, 8),                        // DT_INIT_ARRAYSZ
            (0, 0),                         // DT_NULL
        ];
        for (index, (tag, value)) in dynamic.iter().enumerate() {
            let at = 0x1320 + index * 16;
            put_i64(&mut buf, at, *tag);
            put_u64(&mut buf, at + 8, *value);
        }
        buf
    }

    fn load_test_process() -> GuestProcess {
        let elf = build_elf(None);
        let mut resolver = |name: &str| match name {
            "imported_fn" => Some(DEFAULT_LOAD_BASE + STUB_CONST),
            _ => None,
        };
        GuestProcess::load(&elf, &mut resolver).expect("test ELF loads")
    }

    #[test]
    fn loads_and_calls_guest_add() {
        let mut process = load_test_process();
        assert_eq!(process.entry_point(), DEFAULT_LOAD_BASE + ADD_FN);
        assert_eq!(
            process.symbol_address("exported_fn"),
            Some(DEFAULT_LOAD_BASE + ADD_FN)
        );
        let outcome = process.call(DEFAULT_LOAD_BASE + ADD_FN, [40, 2, 0, 0, 0, 0, 0, 0], 100);
        assert_eq!(outcome, CallOutcome::Returned(42));
        assert_eq!(process.cpu().sp % 16, 0);
    }

    #[test]
    fn relative_and_abs64_relocations_point_into_guest() {
        let mut process = load_test_process();
        // GOT[0] was RELATIVE to the data qword; guest code dereferences it.
        let outcome = process.call(DEFAULT_LOAD_BASE + READ_GOT, [0; 8], 100);
        assert_eq!(outcome, CallOutcome::Returned(DATA_VALUE));
        // ABS64 slot holds the relocated exported_fn address.
        assert_eq!(
            process.read_u64(DEFAULT_LOAD_BASE + 0x1010).unwrap(),
            DEFAULT_LOAD_BASE + ADD_FN
        );
        // BSS tail (memsz > filesz) reads as zero.
        assert_eq!(process.read_u64(DEFAULT_LOAD_BASE + 0x1ff0).unwrap(), 0);
    }

    #[test]
    fn jump_slot_resolves_to_guest_stub() {
        let mut process = load_test_process();
        let outcome = process.call(DEFAULT_LOAD_BASE + CALL_IMPORT, [0; 8], 100);
        assert_eq!(outcome, CallOutcome::Returned(42));
    }

    #[test]
    fn unresolved_import_is_an_error_listing_the_symbol() {
        let elf = build_elf(None);
        let mut resolver = no_symbols;
        match GuestProcess::load(&elf, &mut resolver) {
            Err(GuestError::UnresolvedSymbols(names)) => {
                assert_eq!(names, vec!["imported_fn".to_owned()]);
            }
            other => panic!("expected UnresolvedSymbols, got {other:?}"),
        }
    }

    #[test]
    fn svc_reaches_callback_and_resumes() {
        let mut process = load_test_process();
        // Without a callback the trap is returned untouched.
        let outcome = process.call(DEFAULT_LOAD_BASE + SVC_FN, [41, 0, 0, 0, 0, 0, 0, 0], 100);
        assert_eq!(
            outcome,
            CallOutcome::TrapSvc {
                imm: 0,
                pc: DEFAULT_LOAD_BASE + SVC_FN
            }
        );
        // With a callback: it sees the trap, bumps x0, guest adds 1 more.
        let mut seen = Vec::new();
        let outcome = process.call_with_svc(
            DEFAULT_LOAD_BASE + SVC_FN,
            [41, 0, 0, 0, 0, 0, 0, 0],
            100,
            &mut |imm, cpu| {
                seen.push(imm);
                cpu.x[0] += 100;
                SvcDecision::Continue
            },
        );
        assert_eq!(seen, vec![0]);
        assert_eq!(outcome, CallOutcome::Returned(142));
    }

    #[test]
    fn init_array_runs_after_relocation() {
        let mut process = load_test_process();
        let results = process.run_init_array(100).expect("init array runs");
        assert_eq!(results, vec![7]);
        assert_eq!(process.read_u64(DEFAULT_LOAD_BASE + 0x1020).unwrap(), 7);
    }

    #[test]
    fn unsupported_tls_relocation_is_explicit() {
        // R_AARCH64_TLS_TPREL64 (1030) against the imported symbol.
        let elf = build_elf(Some((0x1028, 1, 1030, 0)));
        let mut resolver = |_: &str| Some(DEFAULT_LOAD_BASE + STUB_CONST);
        match GuestProcess::load(&elf, &mut resolver) {
            Err(GuestError::UnsupportedRelocation { kind, .. }) => assert_eq!(kind, 1030),
            other => panic!("expected UnsupportedRelocation, got {other:?}"),
        }
    }

    #[test]
    fn rejects_wrong_machine_type_and_class() {
        let mut resolver = no_symbols;

        let mut elf = build_elf(None);
        put_u16(&mut elf, 18, 62); // EM_X86_64
        assert!(matches!(
            GuestProcess::load(&elf, &mut resolver),
            Err(GuestError::Unsupported(_))
        ));

        let mut elf = build_elf(None);
        put_u16(&mut elf, 16, 2); // ET_EXEC
        assert!(matches!(
            GuestProcess::load(&elf, &mut resolver),
            Err(GuestError::Unsupported(_))
        ));

        let mut elf = build_elf(None);
        elf[4] = 1; // ELF32
        assert!(GuestProcess::load(&elf, &mut resolver).is_err());
    }
}
