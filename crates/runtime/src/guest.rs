//! Guest process loader: maps AArch64 `ET_DYN` ELFs into the
//! [`ff_aarch64`] interpreter, applies dynamic relocations and executes
//! guest entry points.
//!
//! This is the milestone that actually runs ARM64 code (through the
//! interpreter) instead of only inspecting it. Scope is explicit:
//!
//! - ELF64, little-endian, AArch64, `ET_DYN` only.
//! - Single library ([`GuestProcess::load`]) or a whole dependency set
//!   ([`GuestProcess::load_libraries`]) following `DT_NEEDED`, with
//!   cross-library symbol resolution and Android system libraries
//!   provided by the host bridge (unimplemented system symbols fail
//!   the load, never a silent stub).
//! - `PT_LOAD` segments mapped at allocator-chosen bases with R/W/X
//!   permissions from the segment flags; `p_memsz > p_filesz` is zeroed
//!   (BSS).
//! - Relocations: `R_AARCH64_NONE`, `RELATIVE`, `GLOB_DAT`, `JUMP_SLOT`,
//!   `ABS64/32/16`, `PREL64/32`, TLS (`TLS_DTPMOD64`, `TLS_DTPREL64`,
//!   `TLS_TPREL64`, `TLSDESC`; AArch64 defines no 32-bit dynamic TLS
//!   forms) and `IRELATIVE` (resolver executed in the interpreter).
//!   Anything else is an explicit error, never guessed.
//! - TLS: AArch64 variant I. `TPIDR_EL0` points at a 16-byte TCB whose
//!   first word is the DTV pointer; `DTV[0]` is the module count and
//!   `DTV[module]` each library's block (`.tdata` copied, `.tbss`
//!   zero). `__tls_get_addr` is a host bridge function reading that
//!   DTV; `TLSDESC` descriptors point at a loader trampoline returning
//!   the TP-relative offset. One thread for now.
//! - Imported symbols resolve own-library first, then other guest
//!   libraries in load order, then the host bridge / caller resolver.
//!   Unresolved strong imports fail the load listing every missing
//!   symbol (weak undefined resolves to 0, per ELF semantics).
//! - A guest stack is mapped and `sp` starts 16-byte aligned.
//! - `SVC` traps can be serviced by a caller callback; without one the
//!   trap is returned to the caller untouched.
//!
//! Not yet: `DT_INIT` (only `DT_INIT_ARRAY`), thread creation (TLS is
//! single-threaded), `R_AARCH64_COPY`, or lazy binding.
//!
//! [`GuestProcess::call_guest_jit`] additionally executes through the
//! AArch64->x86_64 block JIT (`ff-jit`) when the guest layout fits its
//! flat-RAM window; see that method for the adapter contract and its
//! documented limits. The interpreter remains the default engine and
//! the semantic reference.

use std::fmt;

use ff_aarch64::{Cpu, Interpreter, MemoryError, Permissions, StepOutcome, HALT_ADDRESS};
use ff_elf_loader::{
    is_android_system_library, parse_elf, ElfClass, ElfError, ElfInfo, Endianness, Machine, Segment,
};

use crate::host::{
    DispatchOutcome, HostBridge, HOST_HEAP_BASE, HOST_STUB_BASE, HOST_STUB_SIZE, HOST_SVC_IMM,
    MAX_HOST_FUNCTIONS,
};

/// Default guest load base for the first library.
pub const DEFAULT_LOAD_BASE: u64 = 0x1000_0000;
/// Default guest stack size (1 MiB).
pub const DEFAULT_STACK_SIZE: u64 = 1024 * 1024;
/// Default top of the guest stack (stack grows down from here).
pub const DEFAULT_STACK_TOP: u64 = 0x8000_0000;
/// Base of the guest TLS area; `TPIDR_EL0` points here (TCB first).
pub const TLS_BASE: u64 = 0x5000_0000;
/// Page holding the `TLSDESC` resolver trampoline.
pub const TLSDESC_BASE: u64 = 0x6000_0000;
/// Guard gap between consecutive library load ranges.
const LIBRARY_GUARD_GAP: u64 = 0x1_0000;
/// Largest flat-RAM window [`GuestProcess::call_guest_jit`] will build.
/// The default layout (libraries at [`DEFAULT_LOAD_BASE`], host heap at
/// `HOST_HEAP_BASE`) spans ~833 MiB including the relocated JIT stack,
/// so it fits; layouts spanning more fall back to the interpreter with
/// the reason recorded in [`GuestProcess::jit_fallback_reason`].
pub const MAX_JIT_RAM_BYTES: u64 = 1024 * 1024 * 1024;
/// Page granularity for probing/discovering mapped ranges the loader
/// did not create itself (JNI/graphics pages, caller `map_bytes`).
const JIT_PROBE_PAGE: u64 = 0x1000;
/// AArch64 variant-I TCB size before the DTV/blocks.
const TCB_SIZE: u64 = 16;
/// Instruction budget for each `IRELATIVE` resolver / initializer run
/// during loading.
const MAX_RESOLVER_INSTRUCTIONS: u64 = 10_000_000;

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
const R_AARCH64_TLS_DTPMOD64: u32 = 1028;
const R_AARCH64_TLS_DTPREL64: u32 = 1029;
const R_AARCH64_TLS_TPREL64: u32 = 1030;
const R_AARCH64_TLSDESC: u32 = 1031;
const R_AARCH64_IRELATIVE: u32 = 1032;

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
    /// `DT_NEEDED` libraries that are neither in the load set, nor
    /// known Android system libraries, nor returned by the provider.
    MissingLibraries(Vec<String>),
    /// A relocation type this loader does not implement.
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
            Self::MissingLibraries(names) => {
                write!(f, "missing DT_NEEDED libraries: {}", names.join(", "))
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

/// One library mapped into the guest process.
#[derive(Debug, Clone)]
pub struct LoadedLibrary {
    name: String,
    base: u64,
    elf: ElfInfo,
    tls_module: Option<u64>,
    /// Offset of this library's TLS block from `TPIDR_EL0`, if it has a
    /// `PT_TLS` segment.
    tls_tprel_offset: Option<u64>,
}

impl LoadedLibrary {
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Guest load base chosen by the base allocator.
    #[must_use]
    pub fn base(&self) -> u64 {
        self.base
    }

    #[must_use]
    pub fn elf(&self) -> &ElfInfo {
        &self.elf
    }

    /// TLS module id (1-based, load order among `PT_TLS` libraries) used
    /// by `R_AARCH64_TLS_DTPMOD64` and the DTV, if this library has TLS.
    #[must_use]
    pub fn tls_module(&self) -> Option<u64> {
        self.tls_module
    }

    /// Guest address of a defined dynamic symbol in this library.
    #[must_use]
    pub fn symbol_address(&self, name: &str) -> Option<u64> {
        self.elf
            .symbols
            .iter()
            .find(|s| s.name == name && !s.is_undefined())
            .map(|s| self.base.wrapping_add(s.value))
    }
}

/// A loaded guest process: one or more libraries plus interpreter state.
pub struct GuestProcess {
    interpreter: Interpreter,
    libraries: Vec<LoadedLibrary>,
    system_libraries: Vec<String>,
    init_order: Vec<usize>,
    inits_done: bool,
    config: GuestConfig,
    bridge: Option<HostBridge>,
    /// Route [`Self::call`] through the JIT adapter when true.
    prefer_jit: bool,
    /// Persistent JIT (block cache + flat RAM) reused across calls.
    jit: Option<ff_jit::Jit>,
    /// Guest address of the stack region mapped for JIT calls, inside
    /// the flat-RAM window (the interpreter stack at
    /// [`GuestConfig::stack_top`] is too far away to include).
    jit_stack: Option<u64>,
    /// Why the last JIT attempt fell back to the interpreter, if it did.
    jit_fallback_reason: Option<String>,
    /// Cached synchronization ranges for the JIT window
    /// `(window_lo, window_hi, ranges)`; invalidated when new guest
    /// memory is mapped.
    jit_ranges: Option<(u64, u64, Vec<JitSyncRange>)>,
}

/// One guest range mirrored into the JIT flat RAM.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct JitSyncRange {
    start: u64,
    end: u64,
    writable: bool,
    kind: JitRangeKind,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum JitRangeKind {
    Normal,
    /// Host heap: per-host-call sync is bounded by the live
    /// high-water mark instead of the full heap size.
    Heap,
    /// JIT stack: per-host-call sync starts at the guest `sp`.
    Stack,
}

impl fmt::Debug for GuestProcess {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GuestProcess")
            .field(
                "libraries",
                &self
                    .libraries
                    .iter()
                    .map(|lib| lib.name.as_str())
                    .collect::<Vec<_>>(),
            )
            .field("system_libraries", &self.system_libraries)
            .field("prefer_jit", &self.prefer_jit)
            .field("jit_fallback_reason", &self.jit_fallback_reason)
            .finish_non_exhaustive()
    }
}

impl GuestProcess {
    /// Load a single library with the default config (base
    /// [`DEFAULT_LOAD_BASE`], 1 MiB stack below [`DEFAULT_STACK_TOP`]).
    /// Its `DT_NEEDED` entries are not followed; imports must be provided
    /// by `resolver`. Initializers are *not* run automatically; call
    /// [`Self::run_init_array`].
    pub fn load(bytes: &[u8], resolver: &mut dyn SymbolResolver) -> GuestResult<Self> {
        Self::load_with_config(bytes, GuestConfig::default(), resolver)
    }

    /// Map segments, set up TLS, apply all dynamic relocations
    /// (including TLS and `IRELATIVE`, whose resolver runs in the
    /// interpreter). On error no partial process escapes; unresolved
    /// imports and unsupported relocations abort the load instead of
    /// being patched over.
    pub fn load_with_config(
        bytes: &[u8],
        config: GuestConfig,
        resolver: &mut dyn SymbolResolver,
    ) -> GuestResult<Self> {
        let name = parse_elf(bytes)
            .ok()
            .and_then(|elf| elf.dynamic.soname)
            .unwrap_or_else(|| "<main>".to_owned());
        load_impl(
            vec![(name, bytes.to_vec())],
            &mut |_| None,
            None,
            Some(resolver),
            config,
            false,
        )
    }

    /// Load resolving imports through `bridge` (stub addresses), then
    /// attach it: stub page and guest heap are mapped and bridge `SVC`s
    /// dispatch automatically in [`Self::call`]. The bridge is attached
    /// before relocations run, so `IRELATIVE` resolvers may call host
    /// functions. Unknown imports still fail the load with
    /// [`GuestError::UnresolvedSymbols`].
    pub fn load_with_bridge(bytes: &[u8], bridge: HostBridge) -> GuestResult<Self> {
        Self::load_with_bridge_config(bytes, GuestConfig::default(), bridge)
    }

    pub fn load_with_bridge_config(
        bytes: &[u8],
        config: GuestConfig,
        bridge: HostBridge,
    ) -> GuestResult<Self> {
        let name = parse_elf(bytes)
            .ok()
            .and_then(|elf| elf.dynamic.soname)
            .unwrap_or_else(|| "<main>".to_owned());
        load_impl(
            vec![(name, bytes.to_vec())],
            &mut |_| None,
            Some(bridge),
            None,
            config,
            false,
        )
    }

    /// Load several libraries as one process, following `DT_NEEDED`.
    ///
    /// `libraries` is the ordered entry set (name, bytes); names are
    /// matched against `DT_NEEDED` and each library's `DT_SONAME`.
    /// Dependencies not in the entry set are requested from `provider`
    /// by name, recursively. Known Android system libraries
    /// (`libc.so`, `libm.so`, `libdl.so`, `liblog.so`, `libandroid.so`,
    /// `libEGL.so`, `libGLESv2.so`, `libOpenSLES.so`, `libaaudio.so`,
    /// `libz.so`, `libstdc++.so`, …) are not loaded as guest code: they
    /// are recorded in [`Self::system_libraries`] and their symbols must
    /// be implemented by `bridge`; a system symbol the bridge does not
    /// implement fails the load with
    /// [`GuestError::UnresolvedSymbols`], never a silent stub. A
    /// `DT_NEEDED` that is neither provided, nor system, nor returned
    /// by `provider` fails with [`GuestError::MissingLibraries`].
    ///
    /// Symbol search order for an import: the referencing library's own
    /// definitions first, then the other guest libraries in load order,
    /// then the host bridge. Bases are assigned in load order (entry
    /// set first, provider-discovered dependencies appended as found),
    /// each aligned to the library's maximum `PT_LOAD` alignment and
    /// separated by a guard gap. After relocation (including TLS and
    /// `IRELATIVE`), `DT_INIT_ARRAY` initializers run dependencies
    /// first (post-order over `DT_NEEDED`); [`Self::run_init_array`]
    /// afterwards is a no-op.
    pub fn load_libraries(
        libraries: Vec<(String, Vec<u8>)>,
        provider: &mut dyn FnMut(&str) -> Option<Vec<u8>>,
        bridge: Option<HostBridge>,
    ) -> GuestResult<Self> {
        Self::load_libraries_with_config(GuestConfig::default(), libraries, provider, bridge)
    }

    pub fn load_libraries_with_config(
        config: GuestConfig,
        libraries: Vec<(String, Vec<u8>)>,
        provider: &mut dyn FnMut(&str) -> Option<Vec<u8>>,
        bridge: Option<HostBridge>,
    ) -> GuestResult<Self> {
        load_impl(libraries, provider, bridge, None, config, true)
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
        self.jit_ranges = None;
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

    /// The first (entry) library's parsed ELF.
    #[must_use]
    pub fn elf(&self) -> &ElfInfo {
        &self.libraries[0].elf
    }

    /// All guest libraries in load order.
    #[must_use]
    pub fn libraries(&self) -> &[LoadedLibrary] {
        &self.libraries
    }

    /// A loaded guest library by name or `DT_SONAME`.
    #[must_use]
    pub fn library(&self, name: &str) -> Option<&LoadedLibrary> {
        self.libraries
            .iter()
            .find(|lib| lib.name == name || lib.elf.dynamic.soname.as_deref() == Some(name))
    }

    /// Android system libraries the loaded set depends on, provided by
    /// the host bridge/registry rather than guest code.
    #[must_use]
    pub fn system_libraries(&self) -> &[String] {
        &self.system_libraries
    }

    /// Guest address of the entry library's ELF entry point.
    #[must_use]
    pub fn entry_point(&self) -> u64 {
        self.libraries[0]
            .base
            .wrapping_add(self.libraries[0].elf.entry_point)
    }

    /// Guest address of a defined dynamic symbol, searching libraries
    /// in load order.
    #[must_use]
    pub fn symbol_address(&self, name: &str) -> Option<u64> {
        self.libraries
            .iter()
            .find_map(|lib| lib.symbol_address(name))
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
        self.jit_ranges = None;
        Ok(())
    }

    /// Read a guest `u64` (diagnostics and tests).
    pub fn read_u64(&self, address: u64) -> GuestResult<u64> {
        Ok(self.interpreter.memory.read_int(address, 8)?)
    }

    /// Route [`Self::call`] through the JIT adapter
    /// ([`Self::call_guest_jit`]) instead of the interpreter. Off by
    /// default: the interpreter is the validated engine, and the JIT
    /// adapter has documented limits (flat-RAM window, synchronization
    /// cost per host call, no permission/hole enforcement inside the
    /// window). Enabling this after loading affects subsequent calls
    /// only; `DT_INIT_ARRAY` initializers already ran in the
    /// interpreter during [`Self::load_libraries`].
    pub fn set_prefer_jit(&mut self, prefer: bool) {
        self.prefer_jit = prefer;
    }

    #[must_use]
    pub const fn prefer_jit(&self) -> bool {
        self.prefer_jit
    }

    /// Why the most recent JIT attempt fell back to the interpreter
    /// (window too large, unsupported platform, stack mapping
    /// conflict), or `None` if it executed through the JIT (or no JIT
    /// call has been attempted).
    #[must_use]
    pub fn jit_fallback_reason(&self) -> Option<&str> {
        self.jit_fallback_reason.as_deref()
    }

    /// Cumulative JIT dispatcher counters, if a JIT has been created.
    #[must_use]
    pub fn jit_stats(&self) -> Option<ff_jit::Stats> {
        self.jit.as_ref().map(ff_jit::Jit::stats)
    }

    /// Call a guest function: `x0..x7 = args`, `x30 = HALT_ADDRESS`,
    /// fresh 16-byte-aligned stack. `SVC` traps are returned, not handled
    /// (bridge `SVC`s still dispatch to the host bridge). When
    /// [`Self::set_prefer_jit`] is on, this routes through
    /// [`Self::call_guest_jit`] instead.
    pub fn call(&mut self, address: u64, args: [u64; 8], max_instructions: u64) -> CallOutcome {
        if self.prefer_jit {
            return self.call_guest_jit(address, args, max_instructions);
        }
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

    /// Call a guest function through the AArch64->x86_64 block JIT
    /// (`ff-jit`), falling back to the interpreter when the adapter
    /// cannot run. Same contract as [`Self::call`]: `x0..x7 = args`,
    /// `x30 = HALT_ADDRESS`, fresh stack, bridge calls dispatch to the
    /// host bridge, foreign `SVC`s are returned.
    ///
    /// # Adapter design and limits (honest v1)
    ///
    /// The JIT executes over one flat RAM window; guest memory is a
    /// set of sparse regions. The adapter therefore:
    ///
    /// - Builds a window covering the library segments and the host
    ///   heap, plus a fresh stack region mapped just above them (the
    ///   interpreter stack near `stack_top`, the TLS area, the stub
    ///   page, the errno cell and the JNI/graphics pages live outside
    ///   the window). If the window would exceed
    ///   [`MAX_JIT_RAM_BYTES`], or the platform has no JIT, the call
    ///   runs in the interpreter instead and the reason is recorded in
    ///   [`Self::jit_fallback_reason`]. The default layout spans
    ///   ~833 MiB of mostly-empty window (libraries at
    ///   [`DEFAULT_LOAD_BASE`], heap at `HOST_HEAP_BASE`); the RAM
    ///   allocation is zeroed lazily by the OS and only mapped ranges
    ///   are copied, but it is still a large virtual allocation.
    /// - Copies every mapped range inside the window into RAM before
    ///   execution and copies writable ranges back afterwards.
    ///   Around each host-bridge call it synchronizes RAM -> guest
    ///   memory before dispatch (the handler reads guest memory) and
    ///   guest memory -> RAM after; per-call sync is bounded to
    ///   writable ranges, the heap below its live high-water mark and
    ///   the stack at/above `sp`, so host-call-heavy code pays
    ///   synchronization proportional to its live writable state.
    /// - Registers the host stub page as a JIT stub range: reaching a
    ///   stub stops the JIT, the adapter dispatches the same handler
    ///   the interpreter path would (index from the stub address into
    ///   `x16`), and resumes at `x30`.
    /// - Accesses outside the window (TLS, JNI table, errno cell,
    ///   graphics page, TLSDESC trampoline, ...) fault out of the JIT
    ///   and that single instruction executes in the interpreter
    ///   against real guest memory, then JIT execution resumes. A
    ///   genuine fault faults in the interpreter too and is returned
    ///   as [`CallOutcome::MemoryFault`].
    /// - Inside the window, region permissions and unmapped holes are
    ///   *not* enforced by the JIT RAM: a guest store to a read-only
    ///   segment or a load from a hole between regions succeeds in
    ///   RAM where the interpreter would fault. Writes to read-only
    ///   ranges are not copied back. This divergence is why the JIT
    ///   is opt-in and not yet the default engine.
    /// - Instructions outside the JIT subset fall back to the
    ///   interpreter inside `ff-jit`, which currently copies the whole
    ///   RAM window per fallback instruction; NEON/atomic-heavy code
    ///   can therefore be slower under the JIT than the interpreter.
    ///   [`Self::jit_stats`] exposes the fallback count.
    /// - Instruction accounting is approximate under the JIT (block
    ///   estimates), so [`CallOutcome::InstructionLimit`] boundaries
    ///   differ from the interpreter's exact count.
    /// - Known `ff-jit` bug affecting this adapter: `BLR` in a block
    ///   where `x30` is not pinned to an x86 register overwrites the
    ///   branch target with the return address and falls through
    ///   instead of calling. PLT-style `BL` + `BR` trampolines (what
    ///   linkers emit for imports) are unaffected, but direct `BLR`
    ///   through function pointers can silently misexecute until the
    ///   JIT fixes its scratch-register allocation for `BLR`.
    pub fn call_guest_jit(
        &mut self,
        address: u64,
        args: [u64; 8],
        max_instructions: u64,
    ) -> CallOutcome {
        // --- Compute the flat-RAM window. ---
        let mut window_lo = u64::MAX;
        let mut window_hi = 0u64;
        for library in &self.libraries {
            for segment in library.elf.segments.iter().filter(|s| s.is_load()) {
                if segment.memory_size == 0 {
                    continue;
                }
                let start = library.base.wrapping_add(segment.virtual_address);
                let end = start.wrapping_add(segment.memory_size);
                window_lo = window_lo.min(start);
                window_hi = window_hi.max(end);
            }
        }
        if let Some(bridge) = &self.bridge {
            window_lo = window_lo.min(bridge.heap().base());
            window_hi = window_hi.max(bridge.heap().base() + bridge.heap().size() as u64);
        }
        if window_lo == u64::MAX {
            return self.jit_fallback(address, args, max_instructions, "no guest segments mapped");
        }
        let stack_addr = align_up(window_hi, JIT_PROBE_PAGE).unwrap_or(window_hi);
        let window_end = stack_addr.saturating_add(self.config.stack_size);
        let span = window_end.saturating_sub(window_lo);
        if span > MAX_JIT_RAM_BYTES {
            return self.jit_fallback(
                address,
                args,
                max_instructions,
                &format!(
                    "guest layout spans {span} bytes, over the {MAX_JIT_RAM_BYTES}-byte \
                     JIT flat-RAM window limit"
                ),
            );
        }
        // Map the JIT stack inside the window (once; reused after).
        if self.jit_stack != Some(stack_addr) {
            let Ok(size) = usize::try_from(self.config.stack_size) else {
                return self.jit_fallback(
                    address,
                    args,
                    max_instructions,
                    "guest stack size does not fit host memory",
                );
            };
            if let Err(error) = self
                .interpreter
                .memory
                .map(stack_addr, size, Permissions::RW)
            {
                return self.jit_fallback(
                    address,
                    args,
                    max_instructions,
                    &format!("cannot map JIT stack at {stack_addr:#x}: {error}"),
                );
            }
            self.jit_stack = Some(stack_addr);
            self.jit_ranges = None;
        }
        let ranges = self.jit_sync_ranges(window_lo, window_end, stack_addr);

        // --- Create or reuse the JIT (block cache persists). ---
        let span_usize = span as usize;
        let mut jit = match self.jit.take() {
            Some(existing)
                if existing.ram_base() == window_lo && existing.ram().len() == span_usize =>
            {
                existing
            }
            _ => ff_jit::Jit::new(
                self.interpreter.cpu.clone(),
                window_lo,
                vec![0u8; span_usize],
            ),
        };
        jit.clear_stub_ranges();
        if self.bridge.is_some() {
            jit.register_stub_range(
                HOST_STUB_BASE,
                HOST_STUB_BASE + MAX_HOST_FUNCTIONS as u64 * HOST_STUB_SIZE,
            );
        }

        // --- Initial state + memory -> RAM sync. ---
        let mut cpu = self.interpreter.cpu.clone();
        cpu.x[..8].copy_from_slice(&args);
        cpu.x[30] = HALT_ADDRESS;
        cpu.sp = (stack_addr + self.config.stack_size) & !0xf;
        cpu.pc = address;
        cpu.halted = false;
        *jit.cpu_mut() = cpu;
        for range in &ranges {
            copy_memory_to_ram(
                &self.interpreter.memory,
                jit.ram_mut(),
                window_lo,
                range.start,
                range.end,
            );
        }
        self.jit_fallback_reason = None;

        // --- Execute, servicing host stubs and out-of-window faults. ---
        let mut remaining = max_instructions;
        let mut executed_total = 0u64;
        let outcome = loop {
            if remaining == 0 {
                break CallOutcome::InstructionLimit {
                    instructions: executed_total,
                };
            }
            let run = jit.run(remaining);
            let step_instructions = run.instructions.max(1);
            executed_total += step_instructions;
            remaining = remaining.saturating_sub(step_instructions);
            match run.outcome {
                ff_jit::JitOutcome::Halted => {
                    break CallOutcome::Returned(jit.cpu().x[0]);
                }
                ff_jit::JitOutcome::LimitReached => {
                    break CallOutcome::InstructionLimit {
                        instructions: executed_total,
                    };
                }
                ff_jit::JitOutcome::Breakpoint { imm, pc } => {
                    break CallOutcome::Breakpoint { imm, pc };
                }
                ff_jit::JitOutcome::Unsupported { pc, encoding } => {
                    break CallOutcome::Unsupported { pc, encoding };
                }
                ff_jit::JitOutcome::UnsupportedPlatform => {
                    // Nothing executed yet on such platforms; run the
                    // whole call in the interpreter instead. RAM ->
                    // memory sync below is skipped via the flag.
                    self.jit = Some(jit);
                    return self.jit_fallback(
                        address,
                        args,
                        max_instructions,
                        "JIT is only implemented on x86_64 Linux",
                    );
                }
                ff_jit::JitOutcome::HostStub { pc } => {
                    let index = pc
                        .checked_sub(HOST_STUB_BASE)
                        .filter(|offset| offset % HOST_STUB_SIZE == 0)
                        .map(|offset| offset / HOST_STUB_SIZE);
                    let Some(index) = index else {
                        break CallOutcome::HostError {
                            name: format!("<stub {pc:#x}>"),
                            message: "guest reached a misaligned host stub address".into(),
                        };
                    };
                    self.sync_ram_to_memory(&jit, window_lo, &ranges, true);
                    self.interpreter.cpu = jit.cpu().clone();
                    self.interpreter.cpu.x[16] = index;
                    let dispatch = self.dispatch_bridge();
                    self.sync_memory_to_ram(&mut jit, window_lo, &ranges, true);
                    *jit.cpu_mut() = self.interpreter.cpu.clone();
                    jit.cpu_mut().pc = self.interpreter.cpu.x[30];
                    jit.cpu_mut().halted = false;
                    match dispatch {
                        DispatchOutcome::Continue => {}
                        DispatchOutcome::Exited(code) => break CallOutcome::Exited(code),
                        DispatchOutcome::Error { name, message } => {
                            break CallOutcome::HostError { name, message };
                        }
                    }
                }
                ff_jit::JitOutcome::TrapSvc { imm, pc } => {
                    if imm == HOST_SVC_IMM && self.bridge.is_some() {
                        // Inline bridge SVC (stub page itself is
                        // intercepted as HostStub): x16 already selects
                        // the handler; resume after the SVC.
                        self.sync_ram_to_memory(&jit, window_lo, &ranges, true);
                        self.interpreter.cpu = jit.cpu().clone();
                        let dispatch = self.dispatch_bridge();
                        self.sync_memory_to_ram(&mut jit, window_lo, &ranges, true);
                        *jit.cpu_mut() = self.interpreter.cpu.clone();
                        jit.cpu_mut().halted = false;
                        match dispatch {
                            DispatchOutcome::Continue => {}
                            DispatchOutcome::Exited(code) => break CallOutcome::Exited(code),
                            DispatchOutcome::Error { name, message } => {
                                break CallOutcome::HostError { name, message };
                            }
                        }
                    } else {
                        break CallOutcome::TrapSvc { imm, pc };
                    }
                }
                ff_jit::JitOutcome::MemoryFault { pc } => {
                    // Out-of-window access (TLS/JNI/errno/graphics/
                    // trampoline) or a genuine fault: execute this
                    // one instruction in the interpreter against real
                    // guest memory. Full sync both ways so the
                    // instruction sees exactly the guest state.
                    self.sync_ram_to_memory(&jit, window_lo, &ranges, false);
                    self.interpreter.cpu = jit.cpu().clone();
                    self.interpreter.cpu.pc = pc;
                    self.interpreter.cpu.halted = false;
                    match self.interpreter.step() {
                        StepOutcome::Executed => {
                            self.sync_memory_to_ram(&mut jit, window_lo, &ranges, false);
                            *jit.cpu_mut() = self.interpreter.cpu.clone();
                            jit.cpu_mut().halted = false;
                        }
                        StepOutcome::Halted => {
                            break CallOutcome::Returned(self.interpreter.cpu.x[0]);
                        }
                        StepOutcome::TrapSvc { imm, pc: svc_pc } => {
                            if imm == HOST_SVC_IMM && self.bridge.is_some() {
                                let dispatch = self.dispatch_bridge();
                                self.sync_memory_to_ram(&mut jit, window_lo, &ranges, false);
                                *jit.cpu_mut() = self.interpreter.cpu.clone();
                                jit.cpu_mut().halted = false;
                                match dispatch {
                                    DispatchOutcome::Continue => {}
                                    DispatchOutcome::Exited(code) => {
                                        break CallOutcome::Exited(code)
                                    }
                                    DispatchOutcome::Error { name, message } => {
                                        break CallOutcome::HostError { name, message };
                                    }
                                }
                            } else {
                                break CallOutcome::TrapSvc { imm, pc: svc_pc };
                            }
                        }
                        StepOutcome::Breakpoint { imm, pc: brk_pc } => {
                            break CallOutcome::Breakpoint { imm, pc: brk_pc };
                        }
                        StepOutcome::Unsupported {
                            pc: bad_pc,
                            encoding,
                        } => {
                            break CallOutcome::Unsupported {
                                pc: bad_pc,
                                encoding,
                            };
                        }
                        StepOutcome::MemoryFault(error) => {
                            break CallOutcome::MemoryFault(error);
                        }
                    }
                }
            }
        };

        // --- Final sync back and state hand-off. ---
        self.sync_ram_to_memory(&jit, window_lo, &ranges, false);
        self.interpreter.cpu = jit.cpu().clone();
        self.jit = Some(jit);
        outcome
    }

    /// Record why the JIT cannot run this call and execute it in the
    /// interpreter with the exact [`Self::call`] contract.
    fn jit_fallback(
        &mut self,
        address: u64,
        args: [u64; 8],
        max_instructions: u64,
        reason: &str,
    ) -> CallOutcome {
        self.jit_fallback_reason = Some(reason.to_owned());
        self.call_with_svc(address, args, max_instructions, &mut |_, _| {
            SvcDecision::Stop
        })
    }

    /// Dispatch the attached bridge with the interpreter CPU/memory
    /// already staged. Callers guarantee a bridge is attached.
    fn dispatch_bridge(&mut self) -> DispatchOutcome {
        match self.bridge.take() {
            Some(mut bridge) => {
                let outcome =
                    bridge.dispatch(&mut self.interpreter.cpu, &mut self.interpreter.memory);
                self.bridge = Some(bridge);
                outcome
            }
            None => DispatchOutcome::Error {
                name: "<bridge>".into(),
                message: "host stub reached with no bridge attached".into(),
            },
        }
    }

    /// Mapped ranges inside the JIT window to mirror into flat RAM:
    /// library segments, host heap and JIT stack exactly, plus any
    /// other readable page inside the window discovered by probing
    /// (caller `map_bytes` regions). Cached until memory is remapped.
    fn jit_sync_ranges(
        &mut self,
        window_lo: u64,
        window_hi: u64,
        stack_addr: u64,
    ) -> Vec<JitSyncRange> {
        if let Some((lo, hi, ranges)) = &self.jit_ranges {
            if *lo == window_lo && *hi == window_hi {
                return ranges.clone();
            }
        }
        let mut ranges: Vec<JitSyncRange> = Vec::new();
        for library in &self.libraries {
            for segment in library.elf.segments.iter().filter(|s| s.is_load()) {
                if segment.memory_size == 0 {
                    continue;
                }
                let start = library.base.wrapping_add(segment.virtual_address);
                let end = start.wrapping_add(segment.memory_size);
                // Merged segments take the union of permissions, so a
                // range is writable if any overlapping segment is.
                let writable = self.libraries.iter().any(|lib| {
                    lib.elf.segments.iter().filter(|s| s.is_load()).any(|s| {
                        let s_start = lib.base.wrapping_add(s.virtual_address);
                        let s_end = s_start.wrapping_add(s.memory_size);
                        s.writable() && start < s_end && s_start < end
                    })
                });
                ranges.push(JitSyncRange {
                    start,
                    end,
                    writable,
                    kind: JitRangeKind::Normal,
                });
            }
        }
        if let Some(bridge) = &self.bridge {
            ranges.push(JitSyncRange {
                start: bridge.heap().base(),
                end: bridge.heap().base() + bridge.heap().size() as u64,
                writable: true,
                kind: JitRangeKind::Heap,
            });
        }
        ranges.push(JitSyncRange {
            start: stack_addr,
            end: stack_addr + self.config.stack_size,
            writable: true,
            kind: JitRangeKind::Stack,
        });
        // Probe for other mapped pages inside the window.
        let mut page = window_lo & !(JIT_PROBE_PAGE - 1);
        while page < window_hi {
            let covered = ranges
                .iter()
                .any(|r| page < r.end && r.start < page + JIT_PROBE_PAGE);
            if !covered {
                let mut byte = [0u8; 1];
                if self
                    .interpreter
                    .memory
                    .read_bytes(page.max(window_lo), &mut byte)
                    .is_ok()
                {
                    ranges.push(JitSyncRange {
                        start: page.max(window_lo),
                        end: (page + JIT_PROBE_PAGE).min(window_hi),
                        writable: true,
                        kind: JitRangeKind::Normal,
                    });
                }
            }
            page += JIT_PROBE_PAGE;
        }
        ranges.retain(|r| r.start < window_hi && window_lo < r.end);
        for range in &mut ranges {
            range.start = range.start.max(window_lo);
            range.end = range.end.min(window_hi);
        }
        self.jit_ranges = Some((window_lo, window_hi, ranges.clone()));
        ranges
    }

    /// Effective `[start, end)` to synchronize for one range. With
    /// `limited` (around host calls) the heap stops at its live
    /// high-water mark and the stack starts at the guest `sp`;
    /// otherwise the full range. Read-only ranges never sync back.
    fn sync_bounds(&self, range: &JitSyncRange, limited: bool, sp: u64) -> Option<(u64, u64)> {
        if !range.writable {
            return None;
        }
        let (mut start, mut end) = (range.start, range.end);
        if limited {
            match range.kind {
                JitRangeKind::Heap => {
                    if let Some(bridge) = &self.bridge {
                        end = end.min(start + bridge.heap().high_water_bytes() as u64);
                    }
                }
                JitRangeKind::Stack => {
                    start = start.max(sp.saturating_sub(256));
                }
                JitRangeKind::Normal => {}
            }
        }
        (start < end).then_some((start, end))
    }

    /// Copy writable ranges from JIT RAM into guest memory.
    fn sync_ram_to_memory(
        &mut self,
        jit: &ff_jit::Jit,
        window_lo: u64,
        ranges: &[JitSyncRange],
        limited: bool,
    ) {
        let sp = jit.cpu().sp;
        let bounds: Vec<(u64, u64)> = ranges
            .iter()
            .filter_map(|range| self.sync_bounds(range, limited, sp))
            .collect();
        for (start, end) in bounds {
            copy_ram_to_memory(
                &mut self.interpreter.memory,
                jit.ram(),
                window_lo,
                start,
                end,
            );
        }
    }

    /// Copy writable ranges from guest memory back into JIT RAM
    /// (after a host handler or interpreter step mutated memory).
    fn sync_memory_to_ram(
        &mut self,
        jit: &mut ff_jit::Jit,
        window_lo: u64,
        ranges: &[JitSyncRange],
        limited: bool,
    ) {
        let sp = jit.cpu().sp;
        let bounds: Vec<(u64, u64)> = ranges
            .iter()
            .filter_map(|range| self.sync_bounds(range, limited, sp))
            .collect();
        for (start, end) in bounds {
            copy_memory_to_ram(
                &self.interpreter.memory,
                jit.ram_mut(),
                window_lo,
                start,
                end,
            );
        }
    }

    /// Execute every library's `DT_INIT_ARRAY` entries, dependencies
    /// first (post-order over `DT_NEEDED`, entry set in given order).
    /// Returns each initializer's `x0` in execution order. Any
    /// non-return outcome aborts with [`GuestError::Execution`].
    /// [`Self::load_libraries`] already ran them; calling this after
    /// that is a no-op returning an empty vec.
    pub fn run_init_array(&mut self, max_instructions_each: u64) -> GuestResult<Vec<u64>> {
        if self.inits_done {
            return Ok(Vec::new());
        }
        let mut results = Vec::new();
        for index in self.init_order.clone() {
            let library = &self.libraries[index];
            let Some(array_address) = library.elf.dynamic.init_array_address else {
                continue;
            };
            let count = (library.elf.dynamic.init_array_size / 8) as usize;
            let base = library.base;
            for entry in 0..count {
                let slot = base
                    .wrapping_add(array_address)
                    .wrapping_add((entry as u64) * 8);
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
        }
        self.inits_done = true;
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

struct PendingLibrary {
    name: String,
    bytes: Vec<u8>,
    elf: ElfInfo,
}

/// Copy guest `[start, end)` into flat RAM at `start - ram_base`.
/// Chunks that fault (unmapped tail, unreadable segment) split down
/// to single bytes and are skipped, leaving RAM zeros there; exact
/// ranges copy in 64 KiB chunks.
fn copy_memory_to_ram(
    memory: &ff_aarch64::Memory,
    ram: &mut [u8],
    ram_base: u64,
    start: u64,
    end: u64,
) {
    let mut stack = vec![(start, end)];
    while let Some((chunk_start, chunk_end)) = stack.pop() {
        if chunk_start >= chunk_end {
            continue;
        }
        let len = (chunk_end - chunk_start).min(64 * 1024);
        let offset = (chunk_start - ram_base) as usize;
        let result = memory.read_bytes(chunk_start, &mut ram[offset..offset + len as usize]);
        match result {
            Ok(()) => {
                if chunk_start + len < chunk_end {
                    stack.push((chunk_start + len, chunk_end));
                }
            }
            Err(_) if len > 1 => {
                let mid = chunk_start + len / 2;
                stack.push((mid, chunk_end));
                stack.push((chunk_start, mid));
            }
            Err(_) => {
                if chunk_start + 1 < chunk_end {
                    stack.push((chunk_start + 1, chunk_end));
                }
            }
        }
    }
}

/// Copy flat RAM back into guest `[start, end)`. Same splitting
/// contract as [`copy_memory_to_ram`]: bytes guest memory refuses
/// (read-only or unmapped) are skipped, never forced.
fn copy_ram_to_memory(
    memory: &mut ff_aarch64::Memory,
    ram: &[u8],
    ram_base: u64,
    start: u64,
    end: u64,
) {
    let mut stack = vec![(start, end)];
    while let Some((chunk_start, chunk_end)) = stack.pop() {
        if chunk_start >= chunk_end {
            continue;
        }
        let len = (chunk_end - chunk_start).min(64 * 1024);
        let offset = (chunk_start - ram_base) as usize;
        let result = memory.write_bytes(chunk_start, &ram[offset..offset + len as usize]);
        match result {
            Ok(()) => {
                if chunk_start + len < chunk_end {
                    stack.push((chunk_start + len, chunk_end));
                }
            }
            Err(_) if len > 1 => {
                let mid = chunk_start + len / 2;
                stack.push((mid, chunk_end));
                stack.push((chunk_start, mid));
            }
            Err(_) => {
                if chunk_start + 1 < chunk_end {
                    stack.push((chunk_start + 1, chunk_end));
                }
            }
        }
    }
}

fn align_up(value: u64, alignment: u64) -> Option<u64> {
    if alignment <= 1 {
        return Some(value);
    }
    value
        .checked_add(alignment - 1)
        .map(|v| v & !(alignment - 1))
}

/// The one loading path behind every public entry point.
///
/// Order of operations: collect the library set (following `DT_NEEDED`
/// through `provider` when `follow_needed`), assign bases, map
/// segments + stack + TLS area + TLSDESC trampoline, attach the bridge
/// (so its stubs/heap exist), apply relocations for every library,
/// resolve `IRELATIVE` by executing each resolver, and finally run
/// initializers when `run_inits` (the multi-library entry point).
fn load_impl(
    entries: Vec<(String, Vec<u8>)>,
    provider: &mut dyn FnMut(&str) -> Option<Vec<u8>>,
    bridge: Option<HostBridge>,
    resolver: Option<&mut dyn SymbolResolver>,
    config: GuestConfig,
    follow_needed: bool,
) -> GuestResult<GuestProcess> {
    if entries.is_empty() {
        return Err(GuestError::Invalid("no libraries to load".into()));
    }
    // --- Collect the library set in load order. ---
    let mut pending: Vec<PendingLibrary> = Vec::new();
    let mut system_libraries: Vec<String> = Vec::new();
    let mut missing: Vec<String> = Vec::new();
    for (name, bytes) in entries {
        if pending.iter().any(|lib| lib.name == name) {
            return Err(GuestError::Invalid(format!(
                "duplicate library name {name} in load set"
            )));
        }
        let elf = parse_elf(&bytes)?;
        validate(&elf, &config)?;
        pending.push(PendingLibrary { name, bytes, elf });
    }
    if follow_needed {
        let mut index = 0;
        while index < pending.len() {
            let needed = pending[index].elf.dynamic.needed.clone();
            for name in needed {
                let known = pending.iter().any(|lib| {
                    lib.name == name || lib.elf.dynamic.soname.as_deref() == Some(name.as_str())
                });
                if known {
                    continue;
                }
                if is_android_system_library(&name) {
                    if !system_libraries.contains(&name) {
                        system_libraries.push(name);
                    }
                    continue;
                }
                match provider(&name) {
                    Some(bytes) => {
                        let elf = parse_elf(&bytes)?;
                        validate(&elf, &config)?;
                        pending.push(PendingLibrary { name, bytes, elf });
                    }
                    None => {
                        if !missing.contains(&name) {
                            missing.push(name);
                        }
                    }
                }
            }
            index += 1;
        }
        if !missing.is_empty() {
            return Err(GuestError::MissingLibraries(missing));
        }
    } else {
        // Single-library load: record system dependencies for reporting
        // but do not follow guest dependencies.
        for name in &pending[0].elf.dynamic.needed {
            if is_android_system_library(name) && !system_libraries.contains(name) {
                system_libraries.push(name.clone());
            }
        }
    }

    // --- Assign bases: load order, max PT_LOAD alignment, guard gap. ---
    let reserved: [(u64, u64, &str); 5] = [
        (
            HOST_HEAP_BASE,
            HOST_HEAP_BASE + 256 * 1024 * 1024,
            "host heap",
        ),
        (TLS_BASE, TLS_BASE + 16 * 1024 * 1024, "TLS area"),
        (TLSDESC_BASE, TLSDESC_BASE + 0x1000, "TLSDESC trampoline"),
        (HOST_STUB_BASE, HOST_STUB_BASE + 0x2_0000, "host stubs"),
        (
            config.stack_top - config.stack_size,
            config.stack_top,
            "guest stack",
        ),
    ];
    let mut cursor = config.load_base;
    let mut bases: Vec<u64> = Vec::with_capacity(pending.len());
    for library in &pending {
        let alignment = library.elf.max_load_alignment.max(0x1000);
        if !alignment.is_power_of_two() {
            return Err(GuestError::Invalid(format!(
                "{}: PT_LOAD alignment {alignment:#x} is not a power of two",
                library.name
            )));
        }
        let base = align_up(cursor, alignment)
            .ok_or_else(|| GuestError::Invalid(format!("{}: load base overflows", library.name)))?;
        let span = align_up(library.elf.load_span, 0x1000)
            .ok_or_else(|| GuestError::Invalid(format!("{}: load span overflows", library.name)))?;
        let end = base.checked_add(span).ok_or_else(|| {
            GuestError::Invalid(format!("{}: load range overflows", library.name))
        })?;
        for (reserved_start, reserved_end, what) in reserved {
            if base < reserved_end && reserved_start < end {
                return Err(GuestError::Invalid(format!(
                    "{}: load range {base:#x}..{end:#x} overlaps the {what} \
                     {reserved_start:#x}..{reserved_end:#x}",
                    library.name
                )));
            }
        }
        bases.push(base);
        cursor = end + LIBRARY_GUARD_GAP;
    }

    // --- TLS layout (AArch64 variant I): TCB, DTV, then blocks. ---
    let tls_templates: Vec<Option<TlsTemplate>> = pending
        .iter()
        .map(tls_template)
        .collect::<GuestResult<Vec<_>>>()?;
    let tls_count = tls_templates.iter().filter(|t| t.is_some()).count() as u64;
    let dtv_offset = TCB_SIZE;
    let blocks_start = align_up(dtv_offset + (tls_count + 1) * 8, 16)
        .ok_or_else(|| GuestError::Invalid("TLS layout overflows".into()))?;
    let mut tls_cursor = blocks_start;
    let mut next_module = 1u64;
    let mut libraries: Vec<LoadedLibrary> = Vec::with_capacity(pending.len());
    for ((library, base), template) in pending.iter().zip(&bases).zip(&tls_templates) {
        let (tls_module, tls_tprel_offset) = match template {
            Some(template) => {
                let offset = align_up(tls_cursor, template.alignment.max(1))
                    .ok_or_else(|| GuestError::Invalid("TLS layout overflows".into()))?;
                tls_cursor = offset
                    .checked_add(template.memory_size)
                    .ok_or_else(|| GuestError::Invalid("TLS layout overflows".into()))?;
                let module = next_module;
                next_module += 1;
                (Some(module), Some(offset))
            }
            None => (None, None),
        };
        libraries.push(LoadedLibrary {
            name: library.name.clone(),
            base: *base,
            elf: library.elf.clone(),
            tls_module,
            tls_tprel_offset,
        });
    }
    let tls_area_size = align_up(tls_cursor.max(blocks_start), 0x1000)
        .ok_or_else(|| GuestError::Invalid("TLS layout overflows".into()))?
        .max(0x1000);
    if tls_area_size > 16 * 1024 * 1024 {
        return Err(GuestError::Invalid(format!(
            "TLS area of {tls_area_size:#x} bytes exceeds the reserved region"
        )));
    }

    // --- Map everything. ---
    let entry = libraries[0].base.wrapping_add(libraries[0].elf.entry_point);
    let mut interpreter = Interpreter::new(
        Cpu::new(entry, config.stack_top & !0xf),
        ff_aarch64::Memory::new(),
    );
    for (library, loaded) in pending.iter().zip(&libraries) {
        map_segments(
            &mut interpreter,
            &library.bytes,
            &library.elf,
            loaded.base,
            &config,
        )?;
    }
    map_stack(&mut interpreter, &config)?;
    map_tls(
        &mut interpreter,
        &pending,
        &libraries,
        &tls_templates,
        tls_count,
        dtv_offset,
        tls_area_size,
    )?;
    interpreter.cpu.tpidr_el0 = TLS_BASE;
    // TLSDESC resolver trampoline: `ldr x0, [x0, #8]; ret` — returns the
    // TP-relative offset the loader stored in descriptor word 1.
    let mut trampoline = vec![0u8; 0x1000];
    trampoline[0..4].copy_from_slice(&0xF940_0400u32.to_le_bytes());
    trampoline[4..8].copy_from_slice(&0xD65F_03C0u32.to_le_bytes());
    interpreter
        .memory
        .map_bytes(TLSDESC_BASE, trampoline, Permissions::RX)?;

    let init_order = compute_init_order(&libraries);
    let mut process = GuestProcess {
        interpreter,
        libraries,
        system_libraries,
        init_order,
        inits_done: false,
        config,
        bridge: None,
        prefer_jit: false,
        jit: None,
        jit_stack: None,
        jit_fallback_reason: None,
        jit_ranges: None,
    };
    if let Some(bridge) = bridge {
        process.attach_bridge(bridge)?;
    }

    // Host symbol table snapshot for relocation resolution.
    let host_symbols: std::collections::HashMap<String, u64> = match &process.bridge {
        Some(bridge) => bridge
            .symbol_names()
            .into_iter()
            .filter_map(|name| {
                bridge
                    .stub_address(name)
                    .map(|addr| (name.to_owned(), addr))
            })
            .collect(),
        None => std::collections::HashMap::new(),
    };

    let mut resolver = resolver;
    let mut deferred_irelative: Vec<(u64, u64)> = Vec::new();
    for index in 0..process.libraries.len() {
        apply_relocations(
            &mut process.interpreter,
            &process.libraries,
            index,
            &host_symbols,
            &mut resolver,
            &mut deferred_irelative,
        )?;
    }
    // IRELATIVE: run each ifunc resolver in the interpreter and store
    // the implementation address it returns.
    for (target, resolver_address) in deferred_irelative {
        match process.call(resolver_address, [0; 8], MAX_RESOLVER_INSTRUCTIONS) {
            CallOutcome::Returned(value) => {
                process.interpreter.memory.write_int(target, 8, value)?;
            }
            other => return Err(GuestError::Execution(other)),
        }
    }

    if follow_needed {
        process.run_init_array(MAX_RESOLVER_INSTRUCTIONS)?;
    }
    Ok(process)
}

/// Post-order over guest `DT_NEEDED` edges: dependencies before the
/// libraries that need them, entry set in load order, each library once.
fn compute_init_order(libraries: &[LoadedLibrary]) -> Vec<usize> {
    fn visit(index: usize, libraries: &[LoadedLibrary], state: &mut [u8], order: &mut Vec<usize>) {
        if state[index] != 0 {
            return;
        }
        state[index] = 1;
        for needed in &libraries[index].elf.dynamic.needed {
            if let Some(dep) = libraries.iter().position(|lib| {
                &lib.name == needed || lib.elf.dynamic.soname.as_deref() == Some(needed.as_str())
            }) {
                visit(dep, libraries, state, order);
            }
        }
        state[index] = 2;
        order.push(index);
    }
    let mut state = vec![0u8; libraries.len()];
    let mut order = Vec::with_capacity(libraries.len());
    for index in 0..libraries.len() {
        visit(index, libraries, &mut state, &mut order);
    }
    order
}

struct TlsTemplate {
    file_offset: u64,
    file_size: u64,
    memory_size: u64,
    alignment: u64,
}

fn tls_template(library: &PendingLibrary) -> GuestResult<Option<TlsTemplate>> {
    let mut segments = library
        .elf
        .segments
        .iter()
        .filter(|s| s.kind == Segment::PT_TLS);
    let Some(segment) = segments.next() else {
        return Ok(None);
    };
    if segments.next().is_some() {
        return Err(GuestError::Invalid(format!(
            "{}: multiple PT_TLS segments",
            library.name
        )));
    }
    if segment.file_size > segment.memory_size {
        return Err(GuestError::Invalid(format!(
            "{}: PT_TLS p_filesz exceeds p_memsz",
            library.name
        )));
    }
    if segment.alignment > 0x1_0000
        || (segment.alignment > 1 && !segment.alignment.is_power_of_two())
    {
        return Err(GuestError::Invalid(format!(
            "{}: PT_TLS alignment {:#x} is not supported",
            library.name, segment.alignment
        )));
    }
    let file_end = segment
        .offset
        .checked_add(segment.file_size)
        .ok_or_else(|| GuestError::Invalid(format!("{}: PT_TLS overflows", library.name)))?;
    if file_end > library.bytes.len() as u64 {
        return Err(GuestError::Invalid(format!(
            "{}: PT_TLS extends past end of file",
            library.name
        )));
    }
    Ok(Some(TlsTemplate {
        file_offset: segment.offset,
        file_size: segment.file_size,
        memory_size: segment.memory_size,
        alignment: segment.alignment,
    }))
}

/// Map the TLS area and initialize TCB, DTV and each module's block
/// (`.tdata` copied, `.tbss` zero from the fresh mapping).
fn map_tls(
    interpreter: &mut Interpreter,
    pending: &[PendingLibrary],
    libraries: &[LoadedLibrary],
    templates: &[Option<TlsTemplate>],
    tls_count: u64,
    dtv_offset: u64,
    area_size: u64,
) -> GuestResult<()> {
    let size = usize::try_from(area_size)
        .map_err(|_| GuestError::Invalid("TLS area does not fit host memory".into()))?;
    interpreter.memory.map(TLS_BASE, size, Permissions::RW)?;
    let dtv = TLS_BASE + dtv_offset;
    interpreter.memory.write_int(TLS_BASE, 8, dtv)?; // TCB[0] = DTV
    interpreter.memory.write_int(dtv, 8, tls_count)?; // DTV[0] = count
    for ((library, loaded), template) in pending.iter().zip(libraries).zip(templates) {
        let (Some(template), Some(module), Some(offset)) =
            (template, loaded.tls_module, loaded.tls_tprel_offset)
        else {
            continue;
        };
        let block = TLS_BASE + offset;
        interpreter.memory.write_int(dtv + module * 8, 8, block)?;
        if template.file_size > 0 {
            let start = template.file_offset as usize;
            let end = start + template.file_size as usize;
            interpreter
                .memory
                .write_bytes(block, &library.bytes[start..end])?;
        }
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
    load_base: u64,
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
            if load_base % segment.alignment != 0 {
                return Err(GuestError::Invalid(format!(
                    "load base {load_base:#x} is not aligned to PT_LOAD alignment {:#x}",
                    segment.alignment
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

        let start = load_base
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

/// A TLS symbol resolved to its defining module.
struct TlsSymbol {
    module: u64,
    /// Offset of the defining module's block from `TPIDR_EL0`.
    block_tprel_offset: u64,
    /// Symbol value: offset inside the module's TLS block.
    value: u64,
}

/// Find a defined symbol: own library first, then the others in load
/// order. Returns (library index, symbol).
fn find_defined<'a>(
    libraries: &'a [LoadedLibrary],
    own: usize,
    name: &str,
) -> Option<(usize, &'a ff_elf_loader::DynamicSymbol)> {
    let search = |index: usize| {
        libraries[index]
            .elf
            .symbols
            .iter()
            .find(|s| s.name == name && !s.is_undefined())
            .map(|symbol| (index, symbol))
    };
    search(own).or_else(|| {
        (0..libraries.len())
            .filter(|index| *index != own)
            .find_map(search)
    })
}

#[allow(clippy::too_many_arguments)]
fn apply_relocations(
    interpreter: &mut Interpreter,
    libraries: &[LoadedLibrary],
    own: usize,
    host_symbols: &std::collections::HashMap<String, u64>,
    resolver: &mut Option<&mut dyn SymbolResolver>,
    deferred_irelative: &mut Vec<(u64, u64)>,
) -> GuestResult<()> {
    let library = &libraries[own];
    let base = library.base;
    let elf = &library.elf;
    let mut unresolved: Vec<String> = Vec::new();

    // Resolve a relocation symbol to a plain guest address. Search
    // order: own definitions, other guest libraries in load order,
    // host bridge / caller resolver. Weak undefined resolves to 0.
    let symbol_value = |symbol_index: usize,
                        unresolved: &mut Vec<String>,
                        resolver: &mut Option<&mut dyn SymbolResolver>|
     -> GuestResult<u64> {
        if symbol_index == 0 {
            return Ok(0);
        }
        let Some(symbol) = elf.symbols.get(symbol_index) else {
            return Err(GuestError::Invalid(format!(
                "{}: relocation references missing symbol index {symbol_index} (parsed {} symbols from {} relocations; DT_GNU_HASH at {:?}, DT_HASH at {:?}, symtab {:?})",
                library.name,
                elf.symbols.len(),
                elf.relocations.len(),
                elf.dynamic.gnu_hash_address,
                elf.dynamic.hash_address,
                elf.dynamic.symbol_table_address.map(|a| format!("{a:#x}"))
            )));
        };
        if !symbol.is_undefined() {
            return Ok(base.wrapping_add(symbol.value));
        }
        if let Some((index, defined)) = find_defined(libraries, own, &symbol.name) {
            return Ok(libraries[index].base.wrapping_add(defined.value));
        }
        if let Some(address) = host_symbols.get(&symbol.name) {
            return Ok(*address);
        }
        if let Some(resolver) = resolver.as_deref_mut() {
            if let Some(address) = resolver.resolve(&symbol.name) {
                return Ok(address);
            }
        }
        if symbol.binding() == 2 {
            return Ok(0); // Weak undefined: ELF semantics.
        }
        if !unresolved.contains(&symbol.name) {
            unresolved.push(symbol.name.clone());
        }
        Ok(0) // placeholder; load fails below before returning
    };

    // Resolve a TLS relocation symbol to its defining module. The
    // symbol must be defined in a guest library with PT_TLS; a host
    // address can never satisfy it. `Ok(None)` is the weak-undefined
    // case, which resolves to offset/module 0.
    let tls_symbol =
        |symbol_index: usize, unresolved: &mut Vec<String>| -> GuestResult<Option<TlsSymbol>> {
            if symbol_index == 0 {
                // The referencing library's own module.
                return match (library.tls_module, library.tls_tprel_offset) {
                    (Some(module), Some(block_tprel_offset)) => Ok(Some(TlsSymbol {
                        module,
                        block_tprel_offset,
                        value: 0,
                    })),
                    _ => Err(GuestError::Invalid(format!(
                        "{}: TLS relocation against own module but the library has no PT_TLS",
                        library.name
                    ))),
                };
            }
            let Some(symbol) = elf.symbols.get(symbol_index) else {
                return Err(GuestError::Invalid(format!(
                    "{}: relocation references missing symbol index {symbol_index} (parsed {} symbols from {} relocations; DT_GNU_HASH at {:?}, DT_HASH at {:?}, symtab {:?})",
                    library.name,
                    elf.symbols.len(),
                    elf.relocations.len(),
                    elf.dynamic.gnu_hash_address,
                    elf.dynamic.hash_address,
                    elf.dynamic.symbol_table_address.map(|a| format!("{a:#x}"))
                )));
            };
            let defined = if symbol.is_undefined() {
                find_defined(libraries, own, &symbol.name)
            } else {
                Some((own, symbol))
            };
            match defined {
                Some((index, defined)) => {
                    let owner = &libraries[index];
                    match (owner.tls_module, owner.tls_tprel_offset) {
                        (Some(module), Some(block_tprel_offset)) => Ok(Some(TlsSymbol {
                            module,
                            block_tprel_offset,
                            value: defined.value,
                        })),
                        _ => Err(GuestError::Invalid(format!(
                            "TLS symbol {} is defined in {} which has no PT_TLS segment",
                            symbol.name, owner.name
                        ))),
                    }
                }
                None => {
                    if symbol.binding() == 2 {
                        Ok(None)
                    } else {
                        if !unresolved.contains(&symbol.name) {
                            unresolved.push(symbol.name.clone());
                        }
                        Ok(None)
                    }
                }
            }
        };

    for relocation in &elf.relocations {
        let target = base.wrapping_add(relocation.offset);
        // REL-style entries keep the addend in place; AArch64 dynamic
        // relocations are RELA in practice, but read it back if absent.
        let addend = match relocation.addend {
            Some(value) => value,
            None => interpreter.memory.read_int(target, 8)? as i64,
        };

        let (value, size): (u64, u32) = match relocation.kind {
            R_AARCH64_NONE => continue,
            R_AARCH64_RELATIVE => (base.wrapping_add(addend as u64), 8),
            R_AARCH64_GLOB_DAT | R_AARCH64_JUMP_SLOT | R_AARCH64_ABS64 => {
                let s = symbol_value(relocation.symbol_index, &mut unresolved, resolver)?;
                (s.wrapping_add(addend as u64), 8)
            }
            R_AARCH64_ABS32 => {
                let s = symbol_value(relocation.symbol_index, &mut unresolved, resolver)?;
                (s.wrapping_add(addend as u64), 4)
            }
            R_AARCH64_ABS16 => {
                let s = symbol_value(relocation.symbol_index, &mut unresolved, resolver)?;
                (s.wrapping_add(addend as u64), 2)
            }
            R_AARCH64_PREL64 => {
                let s = symbol_value(relocation.symbol_index, &mut unresolved, resolver)?;
                (s.wrapping_add(addend as u64).wrapping_sub(target), 8)
            }
            R_AARCH64_PREL32 => {
                let s = symbol_value(relocation.symbol_index, &mut unresolved, resolver)?;
                (s.wrapping_add(addend as u64).wrapping_sub(target), 4)
            }
            R_AARCH64_TLS_DTPMOD64 => {
                let module = tls_symbol(relocation.symbol_index, &mut unresolved)?
                    .map_or(0, |tls| tls.module);
                (module, 8)
            }
            R_AARCH64_TLS_DTPREL64 => {
                // Offset inside the module block; __tls_get_addr adds
                // the DTV block base. AArch64 has no 32-bit dynamic
                // form of this relocation.
                let offset = tls_symbol(relocation.symbol_index, &mut unresolved)?
                    .map_or(0, |tls| tls.value.wrapping_add(addend as u64));
                (offset, 8)
            }
            R_AARCH64_TLS_TPREL64 => {
                // Offset from TPIDR_EL0 (variant I: TCB + DTV + blocks,
                // all positive). No 32-bit dynamic form on AArch64.
                let offset =
                    tls_symbol(relocation.symbol_index, &mut unresolved)?.map_or(0, |tls| {
                        tls.block_tprel_offset
                            .wrapping_add(tls.value)
                            .wrapping_add(addend as u64)
                    });
                (offset, 8)
            }
            R_AARCH64_TLSDESC => {
                // Two-word descriptor: resolver trampoline + TP-relative
                // offset. Calling the resolver with x0 = &descriptor
                // returns the offset; guest adds TPIDR_EL0.
                let offset =
                    tls_symbol(relocation.symbol_index, &mut unresolved)?.map_or(0, |tls| {
                        tls.block_tprel_offset
                            .wrapping_add(tls.value)
                            .wrapping_add(addend as u64)
                    });
                interpreter.memory.write_int(target, 8, TLSDESC_BASE)?;
                (offset, 8)
            }
            R_AARCH64_IRELATIVE => {
                // Addend is the ifunc resolver address relative to this
                // library's base; executed after all relocations.
                deferred_irelative.push((target, base.wrapping_add(addend as u64)));
                continue;
            }
            _ => {
                return Err(GuestError::UnsupportedRelocation {
                    kind: relocation.kind,
                    type_name: relocation.type_name.clone(),
                    offset: relocation.offset,
                });
            }
        };
        // TLSDESC writes its offset in the second descriptor word.
        let write_at = if relocation.kind == R_AARCH64_TLSDESC {
            target + 8
        } else {
            target
        };
        interpreter.memory.write_int(write_at, size, value)?;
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
    fn tls_relocation_against_undefined_symbol_is_unresolved() {
        // R_AARCH64_TLS_TPREL64 (1030) against imported_fn, which no
        // guest library defines: a host stub address cannot satisfy a
        // TLS relocation, so the load fails listing the symbol.
        let elf = build_elf(Some((0x1028, 1, 1030, 0)));
        let mut resolver = |_: &str| Some(DEFAULT_LOAD_BASE + STUB_CONST);
        match GuestProcess::load(&elf, &mut resolver) {
            Err(GuestError::UnresolvedSymbols(names)) => {
                assert_eq!(names, vec!["imported_fn".to_owned()]);
            }
            other => panic!("expected UnresolvedSymbols, got {other:?}"),
        }
        // R_AARCH64_COPY (1024) remains explicitly unsupported.
        let elf = build_elf(Some((0x1028, 1, 1024, 0)));
        let mut resolver = |_: &str| Some(DEFAULT_LOAD_BASE + STUB_CONST);
        match GuestProcess::load(&elf, &mut resolver) {
            Err(GuestError::UnsupportedRelocation { kind, .. }) => assert_eq!(kind, 1024),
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

    // --- Multi-library / TLS synthetic builder ---------------------------
    // Layout: RX 0x0000..0x1000, RW 0x1000..0x2000 (GOT/data at
    // 0x1000, init_array slot 0x17f0, PT_TLS template 0x1800, dynstr
    // 0x1900, dynsym 0x1a00, hash 0x1b00, rela 0x1b40, dynamic 0x1e00).
    struct Sym {
        name: &'static str,
        value: Option<u64>,
        kind: u8, // STT_FUNC=2, STT_OBJECT=1, STT_TLS=6
        weak: bool,
    }

    fn func(name: &'static str, value: u64) -> Sym {
        Sym {
            name,
            value: Some(value),
            kind: 2,
            weak: false,
        }
    }
    fn import(name: &'static str) -> Sym {
        Sym {
            name,
            value: None,
            kind: 2,
            weak: false,
        }
    }
    fn tls_sym(name: &'static str, offset: u64) -> Sym {
        Sym {
            name,
            value: Some(offset),
            kind: 6,
            weak: false,
        }
    }

    #[derive(Default)]
    struct LibSpec {
        soname: Option<&'static str>,
        needed: Vec<&'static str>,
        code: Vec<(usize, u32)>,
        symbols: Vec<Sym>,
        relas: Vec<(u64, u32, u32, i64)>, // offset, symbol index (1-based), kind, addend
        init: Option<u64>,
        tls: Option<(Vec<u8>, u64, u64)>, // tdata, memsz, alignment
    }

    fn build_lib(spec: &LibSpec) -> Vec<u8> {
        let mut buf = vec![0u8; 0x2000];
        buf[0..4].copy_from_slice(b"\x7fELF");
        buf[4] = 2;
        buf[5] = 1;
        buf[6] = 1;
        put_u16(&mut buf, 16, 3); // ET_DYN
        put_u16(&mut buf, 18, 183); // AArch64
        put_u32(&mut buf, 20, 1);
        put_u64(&mut buf, 24, 0x100); // entry
        put_u64(&mut buf, 32, 0x800); // phoff (clear of code at 0x100)
        put_u16(&mut buf, 52, 64);
        put_u16(&mut buf, 54, 56);
        put_u16(&mut buf, 56, 4);
        let phdr = |buf: &mut [u8],
                    index: usize,
                    kind: u32,
                    flags: u32,
                    offset: u64,
                    vaddr: u64,
                    filesz: u64,
                    memsz: u64,
                    align: u64| {
            let at = 0x800 + index * 56;
            put_u32(buf, at, kind);
            put_u32(buf, at + 4, flags);
            put_u64(buf, at + 8, offset);
            put_u64(buf, at + 16, vaddr);
            put_u64(buf, at + 24, vaddr);
            put_u64(buf, at + 32, filesz);
            put_u64(buf, at + 40, memsz);
            put_u64(buf, at + 48, align);
        };
        phdr(&mut buf, 0, 1, 5, 0, 0, 0x1000, 0x1000, 0x1000);
        phdr(&mut buf, 1, 1, 6, 0x1000, 0x1000, 0x1000, 0x1000, 0x1000);
        phdr(&mut buf, 2, 2, 6, 0x1e00, 0x1e00, 0x200, 0x200, 8);
        if let Some((tdata, memsz, align)) = &spec.tls {
            phdr(
                &mut buf,
                3,
                7, // PT_TLS
                4,
                0x1800,
                0x1800,
                tdata.len() as u64,
                *memsz,
                *align,
            );
            buf[0x1800..0x1800 + tdata.len()].copy_from_slice(tdata);
        }
        for (at, insn) in &spec.code {
            put_insn(&mut buf, *at, *insn);
        }
        // dynstr
        let mut dynstr: Vec<u8> = vec![0];
        let string_offset = |dynstr: &mut Vec<u8>, value: &str| -> u32 {
            let offset = dynstr.len() as u32;
            dynstr.extend_from_slice(value.as_bytes());
            dynstr.push(0);
            offset
        };
        let needed_offsets: Vec<u32> = spec
            .needed
            .iter()
            .map(|name| string_offset(&mut dynstr, name))
            .collect();
        let soname_offset = spec.soname.map(|name| string_offset(&mut dynstr, name));
        let symbol_offsets: Vec<u32> = spec
            .symbols
            .iter()
            .map(|symbol| string_offset(&mut dynstr, symbol.name))
            .collect();
        buf[0x1900..0x1900 + dynstr.len()].copy_from_slice(&dynstr);
        // dynsym (index 0 = null)
        for (index, symbol) in spec.symbols.iter().enumerate() {
            let at = 0x1a00 + (index + 1) * 24;
            put_u32(&mut buf, at, symbol_offsets[index]);
            let binding: u8 = if symbol.weak { 2 } else { 1 };
            buf[at + 4] = (binding << 4) | symbol.kind;
            put_u16(&mut buf, at + 6, u16::from(symbol.value.is_some()));
            put_u64(&mut buf, at + 8, symbol.value.unwrap_or(0));
            put_u64(&mut buf, at + 16, 8);
        }
        put_u32(&mut buf, 0x1b00, 1); // hash nbucket
        put_u32(&mut buf, 0x1b04, (spec.symbols.len() + 1) as u32); // nchain
                                                                    // relas (+ init_array RELATIVE)
        let mut relas = spec.relas.clone();
        if let Some(init) = spec.init {
            relas.push((0x17f0, 0, 1027, init as i64));
        }
        for (index, (offset, symbol, kind, addend)) in relas.iter().enumerate() {
            let at = 0x1b40 + index * 24;
            put_u64(&mut buf, at, *offset);
            put_u64(
                &mut buf,
                at + 8,
                (u64::from(*symbol) << 32) | u64::from(*kind),
            );
            put_i64(&mut buf, at + 16, *addend);
        }
        // dynamic
        let mut dynamic: Vec<(i64, u64)> = Vec::new();
        for offset in &needed_offsets {
            dynamic.push((1, u64::from(*offset))); // DT_NEEDED
        }
        if let Some(offset) = soname_offset {
            dynamic.push((14, u64::from(offset))); // DT_SONAME
        }
        dynamic.extend_from_slice(&[
            (4, 0x1b00),
            (5, 0x1900),
            (6, 0x1a00),
            (10, dynstr.len() as u64),
            (11, 24),
            (7, 0x1b40),
            (8, (relas.len() * 24) as u64),
            (9, 24),
        ]);
        if spec.init.is_some() {
            dynamic.push((25, 0x17f0));
            dynamic.push((27, 8));
        }
        dynamic.push((0, 0));
        for (index, (tag, value)) in dynamic.iter().enumerate() {
            let at = 0x1e00 + index * 16;
            put_i64(&mut buf, at, *tag);
            put_u64(&mut buf, at + 8, *value);
        }
        buf
    }

    const RET: u32 = 0xD65F_03C0;
    const ADRP_X1_1000: u32 = 0xB000_0001;
    const ADRP_X16_1000: u32 = 0xB000_0010;

    fn lib_a() -> Vec<u8> {
        build_lib(&LibSpec {
            soname: Some("liba.so"),
            needed: vec!["libc.so"],
            code: vec![
                (0x100, 0xD280_0500), // a_value: movz x0, #40
                (0x104, RET),
                (0x110, ADRP_X1_1000), // a_init
                (0x114, 0xD280_0020),  // movz x0, #1
                (0x118, 0xF900_1020),  // str x0, [x1, #0x20]
                (0x11c, RET),
                (0x130, ADRP_X1_1000), // a_get_flag
                (0x134, 0xF940_1020),  // ldr x0, [x1, #0x20]
                (0x138, RET),
            ],
            symbols: vec![func("a_value", 0x100), func("a_get_flag", 0x130)],
            init: Some(0x110),
            ..LibSpec::default()
        })
    }

    fn lib_b() -> Vec<u8> {
        build_lib(&LibSpec {
            soname: Some("libb.so"),
            needed: vec!["liba.so", "libc.so"],
            code: vec![
                (0x100, ADRP_X16_1000), // b_entry: tail-call a_value via GOT[0]
                (0x104, 0xF940_0210),   // ldr x16, [x16]
                (0x108, 0xD61F_0200),   // br x16
                (0x110, 0xF81F_0FFE),   // b_init: str x30, [sp, #-16]!
                (0x114, ADRP_X16_1000),
                (0x118, 0xF940_0610), // ldr x16, [x16, #8] (a_get_flag)
                (0x11c, 0xD63F_0200), // blr x16
                (0x120, 0x9100_0400), // add x0, x0, #1
                (0x124, ADRP_X1_1000),
                (0x128, 0xF900_1020), // str x0, [x1, #0x20] (b_flag)
                (0x12c, 0xF841_07FE), // ldr x30, [sp], #16
                (0x130, RET),
            ],
            symbols: vec![
                import("a_value"),
                import("a_get_flag"),
                func("b_entry", 0x100),
            ],
            relas: vec![(0x1000, 1, 1026, 0), (0x1008, 2, 1026, 0)],
            init: Some(0x110),
            ..LibSpec::default()
        })
    }

    #[test]
    fn multi_library_cross_call_and_init_order() {
        let a_bytes = lib_a();
        let mut process = GuestProcess::load_libraries(
            vec![("libb.so".to_owned(), lib_b())],
            &mut |name| (name == "liba.so").then(|| a_bytes.clone()),
            Some(HostBridge::with_bionic_defaults()),
        )
        .expect("library set loads");

        // Load order: entry first, provider-discovered dependency after.
        let names: Vec<&str> = process
            .libraries()
            .iter()
            .map(LoadedLibrary::name)
            .collect();
        assert_eq!(names, vec!["libb.so", "liba.so"]);
        assert_ne!(process.libraries()[0].base(), process.libraries()[1].base());
        assert_eq!(process.system_libraries(), ["libc.so".to_owned()]);

        // a_init ran before b_init: b_flag = a_flag(1) + 1 = 2.
        let b_base = process.library("libb.so").unwrap().base();
        assert_eq!(process.read_u64(b_base + 0x1020).unwrap(), 2);
        // Initializers already ran during load; second call is a no-op.
        assert_eq!(process.run_init_array(1000).unwrap().len(), 0);

        // Cross-library JUMP_SLOT call: b_entry -> a_value = 40.
        let b_entry = process.symbol_address("b_entry").unwrap();
        assert_eq!(
            process.call(b_entry, [0; 8], 1000),
            CallOutcome::Returned(40)
        );
    }

    #[test]
    fn missing_needed_library_is_an_error() {
        let spec = LibSpec {
            soname: Some("libb.so"),
            needed: vec!["libnope.so"],
            ..LibSpec::default()
        };
        match GuestProcess::load_libraries(
            vec![("libb.so".to_owned(), build_lib(&spec))],
            &mut |_| None,
            Some(HostBridge::with_bionic_defaults()),
        ) {
            Err(GuestError::MissingLibraries(names)) => {
                assert_eq!(names, vec!["libnope.so".to_owned()]);
            }
            other => panic!("expected MissingLibraries, got {other:?}"),
        }
    }

    #[test]
    fn unimplemented_system_symbol_fails_load() {
        // libEGL.so is a known system library, but the bridge does not
        // implement eglCreateContext: clear error, no silent stub.
        let spec = LibSpec {
            soname: Some("libgame.so"),
            needed: vec!["libEGL.so"],
            symbols: vec![import("eglCreateContext")],
            relas: vec![(0x1000, 1, 1026, 0)],
            ..LibSpec::default()
        };
        match GuestProcess::load_libraries(
            vec![("libgame.so".to_owned(), build_lib(&spec))],
            &mut |_| None,
            Some(HostBridge::with_bionic_defaults()),
        ) {
            Err(GuestError::UnresolvedSymbols(names)) => {
                assert_eq!(names, vec!["eglCreateContext".to_owned()]);
            }
            other => panic!("expected UnresolvedSymbols, got {other:?}"),
        }
    }

    fn tls_lib() -> Vec<u8> {
        let mut tdata = Vec::new();
        tdata.extend_from_slice(&42u64.to_le_bytes());
        tdata.extend_from_slice(&7u64.to_le_bytes());
        build_lib(&LibSpec {
            soname: Some("libtls.so"),
            needed: vec!["libc.so"],
            code: vec![
                // read_tprel: GOT[0]=TPREL(tls_var)
                (0x100, ADRP_X1_1000),
                (0x104, 0xF940_0021), // ldr x1, [x1]
                (0x108, 0xD53B_D042), // mrs x2, tpidr_el0
                (0x10c, 0xF861_6840), // ldr x0, [x2, x1]
                (0x110, RET),
                // write_tprel(x0)
                (0x120, ADRP_X1_1000),
                (0x124, 0xF940_0021),
                (0x128, 0xD53B_D042),
                (0x12c, 0xF821_6840), // str x0, [x2, x1]
                (0x130, RET),
                // read_tlsdesc: descriptor at 0x1018
                (0x140, 0xF81F_0FFE),
                (0x144, 0xB000_0000), // adrp x0, 0x1000
                (0x148, 0x9100_6000), // add x0, x0, #0x18
                (0x14c, 0xF940_0001), // ldr x1, [x0] (resolver; x0 = &descriptor)
                (0x150, 0xD63F_0020), // blr x1
                (0x154, 0xD53B_D041), // mrs x1, tpidr_el0
                (0x158, 0xF860_6820), // ldr x0, [x1, x0]
                (0x15c, 0xF841_07FE),
                (0x160, RET),
                // read_get_addr: descriptor struct at 0x1030, GOT 0x1028
                (0x170, 0xF81F_0FFE),
                (0x174, 0xB000_0000),
                (0x178, 0x9100_C000), // add x0, x0, #0x30
                (0x17c, ADRP_X16_1000),
                (0x180, 0xF940_1610), // ldr x16, [x16, #0x28]
                (0x184, 0xD63F_0200), // blr x16
                (0x188, 0xF940_0000), // ldr x0, [x0]
                (0x18c, 0xF841_07FE),
                (0x190, RET),
                // read_tbss: TPREL(tls_var)+16 at GOT 0x1040
                (0x1a0, ADRP_X1_1000),
                (0x1a4, 0xF940_2021), // ldr x1, [x1, #0x40]
                (0x1a8, 0xD53B_D042),
                (0x1ac, 0xF861_6840),
                (0x1b0, RET),
            ],
            symbols: vec![
                tls_sym("tls_var", 0),
                import("__tls_get_addr"),
                func("read_tprel", 0x100),
                func("write_tprel", 0x120),
                func("read_tlsdesc", 0x140),
                func("read_get_addr", 0x170),
                func("read_tbss", 0x1a0),
            ],
            relas: vec![
                (0x1000, 1, 1030, 0),  // TPREL64 tls_var
                (0x1008, 1, 1028, 0),  // DTPMOD64
                (0x1010, 1, 1029, 0),  // DTPREL64
                (0x1018, 1, 1031, 0),  // TLSDESC
                (0x1028, 2, 1026, 0),  // JUMP_SLOT __tls_get_addr
                (0x1030, 1, 1028, 0),  // descriptor.module
                (0x1038, 1, 1029, 0),  // descriptor.offset
                (0x1040, 1, 1030, 16), // TPREL64 tls_var+16 (.tbss)
            ],
            tls: Some((tdata, 24, 8)),
            ..LibSpec::default()
        })
    }

    #[test]
    fn tls_tprel_tlsdesc_and_tls_get_addr() {
        let mut process = GuestProcess::load_libraries(
            vec![("libtls.so".to_owned(), tls_lib())],
            &mut |_| None,
            Some(HostBridge::with_bionic_defaults()),
        )
        .expect("TLS library loads");
        let base = process.libraries()[0].base();
        assert_eq!(process.libraries()[0].tls_module(), Some(1));
        assert_eq!(process.cpu().tpidr_el0, TLS_BASE);
        // DTPMOD/DTPREL slots and TPREL slot (past TCB+DTV).
        assert_eq!(process.read_u64(base + 0x1008).unwrap(), 1);
        assert_eq!(process.read_u64(base + 0x1010).unwrap(), 0);
        assert!(process.read_u64(base + 0x1000).unwrap() > TCB_SIZE);
        // TLSDESC descriptor: resolver trampoline + same TPREL offset.
        assert_eq!(process.read_u64(base + 0x1018).unwrap(), TLSDESC_BASE);
        assert_eq!(
            process.read_u64(base + 0x1020).unwrap(),
            process.read_u64(base + 0x1000).unwrap()
        );

        let call = |process: &mut GuestProcess, name: &str, arg: u64| {
            let address = process.symbol_address(name).unwrap();
            process.call(address, [arg, 0, 0, 0, 0, 0, 0, 0], 1000)
        };
        // .tdata initial value through all three models.
        assert_eq!(
            call(&mut process, "read_tprel", 0),
            CallOutcome::Returned(42)
        );
        assert_eq!(
            call(&mut process, "read_tlsdesc", 0),
            CallOutcome::Returned(42)
        );
        assert_eq!(
            call(&mut process, "read_get_addr", 0),
            CallOutcome::Returned(42)
        );
        // .tbss reads as zero.
        assert_eq!(call(&mut process, "read_tbss", 0), CallOutcome::Returned(0));
        // Write through TPREL, observe through __tls_get_addr: same cell.
        assert_eq!(
            call(&mut process, "write_tprel", 99),
            CallOutcome::Returned(99)
        );
        assert_eq!(
            call(&mut process, "read_tprel", 0),
            CallOutcome::Returned(99)
        );
        assert_eq!(
            call(&mut process, "read_get_addr", 0),
            CallOutcome::Returned(99)
        );
    }

    #[test]
    fn cross_library_tls_symbol() {
        // libA owns the TLS variable; libB references it via TPREL.
        let mut tdata = Vec::new();
        tdata.extend_from_slice(&1234u64.to_le_bytes());
        let a = build_lib(&LibSpec {
            soname: Some("liba.so"),
            symbols: vec![tls_sym("shared_tls", 0)],
            tls: Some((tdata, 8, 8)),
            ..LibSpec::default()
        });
        let b = build_lib(&LibSpec {
            soname: Some("libb.so"),
            needed: vec!["liba.so"],
            code: vec![
                (0x100, ADRP_X1_1000),
                (0x104, 0xF940_0021),
                (0x108, 0xD53B_D042),
                (0x10c, 0xF861_6840),
                (0x110, RET),
            ],
            symbols: vec![
                Sym {
                    name: "shared_tls",
                    value: None,
                    kind: 6,
                    weak: false,
                },
                func("read_shared", 0x100),
            ],
            relas: vec![(0x1000, 1, 1030, 0)],
            ..LibSpec::default()
        });
        let mut process = GuestProcess::load_libraries(
            vec![("libb.so".to_owned(), b), ("liba.so".to_owned(), a)],
            &mut |_| None,
            Some(HostBridge::with_bionic_defaults()),
        )
        .expect("cross-library TLS loads");
        assert_eq!(process.library("liba.so").unwrap().tls_module(), Some(1));
        assert_eq!(process.library("libb.so").unwrap().tls_module(), None);
        let read_shared = process.symbol_address("read_shared").unwrap();
        assert_eq!(
            process.call(read_shared, [0; 8], 1000),
            CallOutcome::Returned(1234)
        );
    }

    #[test]
    fn irelative_resolves_through_resolver() {
        let spec = LibSpec {
            soname: Some("libifunc.so"),
            code: vec![
                (0x100, 0x1000_0080), // resolver: adr x0, .+16 (impl at 0x110)
                (0x104, RET),
                (0x110, 0xD280_0F60), // impl: movz x0, #123
                (0x114, RET),
                (0x120, ADRP_X16_1000), // call_got
                (0x124, 0xF940_0210),
                (0x128, 0xD61F_0200),
            ],
            symbols: vec![func("call_got", 0x120)],
            relas: vec![(0x1000, 0, 1032, 0x100)], // IRELATIVE, addend=resolver
            ..LibSpec::default()
        };
        let mut resolver = no_symbols;
        let mut process =
            GuestProcess::load(&build_lib(&spec), &mut resolver).expect("ifunc library loads");
        let base = process.libraries()[0].base();
        assert_eq!(process.read_u64(base + 0x1000).unwrap(), base + 0x110);
        let call_got = process.symbol_address("call_got").unwrap();
        assert_eq!(
            process.call(call_got, [0; 8], 1000),
            CallOutcome::Returned(123)
        );
    }

    // --- JIT adapter -------------------------------------------------
    // Reuses build_elf with the import renamed to strlen (same dynstr
    // layout) plus, at 0x160, a loop calling strlen("hello") through
    // the GOT and accumulating, storing the total at RW 0x1030; and
    // at 0x1c0 a pure counting loop. Encodings verified against
    // clang --target=aarch64-linux-gnu.
    const JIT_LOOP_FN: u64 = 0x160;
    const JIT_COUNT_FN: u64 = 0x1c0;

    fn build_jit_elf() -> Vec<u8> {
        let mut buf = build_elf(None);
        // "imported_fn" -> "strlen" keeping exported_fn at offset 13.
        buf[0x1200..0x1219].copy_from_slice(b"\0strlen\0\0\0\0\0\0exported_fn\0");
        buf[0x1140..0x1146].copy_from_slice(b"hello\0");
        // PLT-style call (bl to a br trampoline at 0x1a0), as real
        // linker output does. Direct BLR is avoided here because of
        // a known ff-jit bug: when x30 is not pinned to an x86
        // register, BLR overwrites its target with the return
        // address and falls through (see call_guest_jit docs).
        let loop_code: [u32; 14] = [
            0xa9bf_7bfd, // stp x29, x30, [sp, #-16]!
            0xaa00_03f4, // mov x20, x0
            0xd280_0015, // mov x21, #0
            0xb000_0000, // loop: adrp x0, 0x1000
            0x9105_0000, // add x0, x0, #0x140
            0x9400_000b, // bl plt (0x1a0)
            0x8b00_02b5, // add x21, x21, x0
            0xf100_0694, // subs x20, x20, #1
            0x54ff_ff61, // b.ne loop
            0xb000_0001, // adrp x1, 0x1000
            0xf900_1835, // str x21, [x1, #0x30]
            0xaa15_03e0, // mov x0, x21
            0xa8c1_7bfd, // ldp x29, x30, [sp], #16
            0xd65f_03c0, // ret
        ];
        let plt_code: [u32; 3] = [
            0xb000_0010, // adrp x16, 0x1000
            0xf940_0610, // ldr x16, [x16, #8]  (GOT strlen)
            0xd61f_0200, // br x16
        ];
        for (i, insn) in plt_code.iter().enumerate() {
            put_insn(&mut buf, 0x1a0 + i * 4, *insn);
        }
        for (i, insn) in loop_code.iter().enumerate() {
            put_insn(&mut buf, JIT_LOOP_FN as usize + i * 4, *insn);
        }
        let count_code: [u32; 6] = [
            0xaa00_03e1, // mov x1, x0
            0xd280_0000, // mov x0, #0
            0x9100_0400, // loop: add x0, x0, #1
            0xf100_0421, // subs x1, x1, #1
            0x54ff_ffc1, // b.ne loop
            0xd65f_03c0, // ret
        ];
        for (i, insn) in count_code.iter().enumerate() {
            put_insn(&mut buf, JIT_COUNT_FN as usize + i * 4, *insn);
        }
        buf
    }

    fn load_jit_process() -> GuestProcess {
        GuestProcess::load_with_bridge(
            &build_jit_elf(),
            HostBridge::with_bionic_defaults_and_heap(1024 * 1024),
        )
        .expect("JIT test ELF loads with bridge")
    }

    #[test]
    fn jit_loop_with_host_stub_matches_interpreter() {
        let iterations = 200u64;
        let mut interp = load_jit_process();
        let expected = interp.call(
            DEFAULT_LOAD_BASE + JIT_LOOP_FN,
            [iterations, 0, 0, 0, 0, 0, 0, 0],
            1_000_000,
        );
        assert_eq!(expected, CallOutcome::Returned(iterations * 5));
        assert_eq!(
            interp.read_u64(DEFAULT_LOAD_BASE + 0x1030).unwrap(),
            iterations * 5
        );

        let mut jit = load_jit_process();
        let outcome = jit.call_guest_jit(
            DEFAULT_LOAD_BASE + JIT_LOOP_FN,
            [iterations, 0, 0, 0, 0, 0, 0, 0],
            1_000_000,
        );
        assert_eq!(outcome, expected);
        // Guest writes under the JIT are visible in guest memory after.
        assert_eq!(
            jit.read_u64(DEFAULT_LOAD_BASE + 0x1030).unwrap(),
            iterations * 5
        );
        if cfg!(all(target_arch = "x86_64", target_os = "linux")) {
            assert_eq!(jit.jit_fallback_reason(), None);
            let stats = jit.jit_stats().expect("JIT created");
            assert!(stats.blocks_compiled > 0, "{stats:?}");
            assert_eq!(stats.stub_exits, iterations, "{stats:?}");
        }
        // A second call reuses the block cache and still agrees.
        let outcome = jit.call_guest_jit(
            DEFAULT_LOAD_BASE + JIT_LOOP_FN,
            [3, 0, 0, 0, 0, 0, 0, 0],
            1_000_000,
        );
        assert_eq!(outcome, CallOutcome::Returned(15));
    }

    #[test]
    fn jit_count_loop_and_malloc_round_trip() {
        let mut process = load_jit_process();
        let outcome = process.call_guest_jit(
            DEFAULT_LOAD_BASE + JIT_COUNT_FN,
            [100_000, 0, 0, 0, 0, 0, 0, 0],
            10_000_000,
        );
        assert_eq!(outcome, CallOutcome::Returned(100_000));

        // Direct stub call: malloc(64) through the JIT adapter, then
        // the interpreter writes/reads the allocation, proving heap
        // synchronization in both directions.
        let malloc = process
            .bridge()
            .and_then(|bridge| bridge.stub_address("malloc"))
            .expect("malloc registered");
        let outcome = process.call_guest_jit(malloc, [64, 0, 0, 0, 0, 0, 0, 0], 1000);
        let CallOutcome::Returned(ptr) = outcome else {
            panic!("malloc via JIT failed: {outcome:?}");
        };
        assert!((HOST_HEAP_BASE..HOST_HEAP_BASE + 1024 * 1024).contains(&ptr));
        process
            .interpreter_mut()
            .memory
            .write_int(ptr, 8, 0xdead_beef)
            .expect("write malloc'd guest memory");
        assert_eq!(process.read_u64(ptr).unwrap(), 0xdead_beef);
    }

    #[test]
    fn jit_preference_routes_call_and_reports_fallback() {
        let mut process = load_jit_process();
        process.set_prefer_jit(true);
        assert!(process.prefer_jit());
        let outcome = process.call(
            DEFAULT_LOAD_BASE + JIT_COUNT_FN,
            [1000, 0, 0, 0, 0, 0, 0, 0],
            1_000_000,
        );
        assert_eq!(outcome, CallOutcome::Returned(1000));
    }

    /// Release benchmark of the adapter itself (not just flat-RAM
    /// JIT): counting loop through `call_guest_jit` vs `call`.
    /// Run with:
    /// `cargo test --release -p ff-runtime-core jit_adapter_benchmark -- --ignored --nocapture`
    #[test]
    #[ignore = "benchmark; run in release with --nocapture"]
    fn jit_adapter_benchmark() {
        let iterations = 10_000_000u64;
        let mut interp = load_jit_process();
        let start = std::time::Instant::now();
        let outcome = interp.call(
            DEFAULT_LOAD_BASE + JIT_COUNT_FN,
            [iterations, 0, 0, 0, 0, 0, 0, 0],
            u64::MAX,
        );
        let interp_elapsed = start.elapsed();
        assert_eq!(outcome, CallOutcome::Returned(iterations));

        let mut jit = load_jit_process();
        // Warm the block cache and RAM window.
        let _ = jit.call_guest_jit(
            DEFAULT_LOAD_BASE + JIT_COUNT_FN,
            [1000, 0, 0, 0, 0, 0, 0, 0],
            u64::MAX,
        );
        let start = std::time::Instant::now();
        let outcome = jit.call_guest_jit(
            DEFAULT_LOAD_BASE + JIT_COUNT_FN,
            [iterations, 0, 0, 0, 0, 0, 0, 0],
            u64::MAX,
        );
        let jit_elapsed = start.elapsed();
        assert_eq!(outcome, CallOutcome::Returned(iterations));
        let instructions = iterations * 3;
        println!(
            "adapter benchmark: interpreter {:.1} MIPS, JIT {:.1} MIPS ({:.1}x), \
             fallback={:?}, stats={:?}",
            instructions as f64 / interp_elapsed.as_secs_f64() / 1e6,
            instructions as f64 / jit_elapsed.as_secs_f64() / 1e6,
            interp_elapsed.as_secs_f64() / jit_elapsed.as_secs_f64(),
            jit.jit_fallback_reason(),
            jit.jit_stats()
        );
    }
}
