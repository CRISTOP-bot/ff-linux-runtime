//! Host function bridge: Rust implementations callable from guest
//! AArch64 code, used to resolve imported (Bionic) symbols.
//!
//! Mechanism: every registered host function gets a stub slot in a
//! dedicated guest page at [`HOST_STUB_BASE`]. The stub is
//!
//! ```text
//! movz x16, #<index>   ; intra-procedure-call scratch, args x0..x7 intact
//! svc  #0xFFFE         ; reserved bridge immediate
//! ret
//! ```
//!
//! [`GuestProcess::call`](crate::guest::GuestProcess::call) intercepts
//! that immediate, runs the Rust handler with mutable CPU + guest memory
//! access, writes the result to `x0` (and `x1` when provided) and
//! resumes at the stub's `ret`. Any other `SVC` is *not* consumed by the
//! bridge: it still reaches the caller's callback / is returned as a
//! trap. The stub page is pre-filled for all [`MAX_HOST_FUNCTIONS`]
//! slots when attached, so functions can also be registered after
//! loading.
//!
//! The guest heap lives at [`HOST_HEAP_BASE`] (64 MiB by default) and is
//! managed host-side (free list with splitting/coalescing), so guest
//! code cannot corrupt allocator metadata. All allocations are
//! 16-byte aligned.
//!
//! Honesty notes: `pthread_self` returns the fixed main-thread id `1`
//! (there is one guest thread today); `clock_gettime` returns `-1` for
//! unsupported clock ids without setting `errno` (no TLS/`errno` yet);
//! `__android_log_print` supports `%s %d %i %u %x %X %p %c %%` and the
//! `l` length modifier, reading variadic args from `x3..x7` then the
//! guest stack, per AAPCS64.

use std::collections::HashMap;
use std::fmt;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use ff_aarch64::{Cpu, Memory, Permissions};
use ff_android_compat::bionic::{LogBuffer, LogPriority};

use crate::guest::{GuestError, GuestResult, SymbolResolver};

/// Guest address of the host stub page.
pub const HOST_STUB_BASE: u64 = 0x7000_0000;
/// Bytes per stub slot (`movz` + `svc` + `ret` + padding).
pub const HOST_STUB_SIZE: u64 = 16;
/// Maximum number of host functions (stub page capacity).
pub const MAX_HOST_FUNCTIONS: usize = 4096;
/// Reserved `SVC` immediate identifying a bridge call; the function
/// index travels in `x16`.
pub const HOST_SVC_IMM: u16 = 0xFFFE;
/// Guest address of the heap region.
pub const HOST_HEAP_BASE: u64 = 0x4000_0000;
/// Default heap size: 64 MiB.
pub const DEFAULT_HEAP_SIZE: usize = 64 * 1024 * 1024;
/// Fixed id returned by `pthread_self`/`gettid` for the main guest
/// thread. There is exactly one guest thread until threading lands.
pub const MAIN_THREAD_ID: u64 = 1;
/// Exit code reported for guest `abort()` (128 + SIGABRT), matching the
/// shell convention; no signal is actually delivered.
pub const ABORT_EXIT_CODE: i32 = 134;

const MAX_CSTRING: usize = 16 * 1024 * 1024;
const COPY_CHUNK: usize = 64 * 1024;

/// Error returned by a host handler. Surfaced to the caller as an
/// explicit call outcome; handlers never panic across the bridge.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HostError {
    pub message: String,
}

impl HostError {
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }
}

impl fmt::Display for HostError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "host function error: {}", self.message)
    }
}

impl std::error::Error for HostError {}

impl From<ff_aarch64::MemoryError> for HostError {
    fn from(error: ff_aarch64::MemoryError) -> Self {
        Self::new(error.to_string())
    }
}

pub type HostResult<T> = Result<T, HostError>;

/// Value a handler returns: written to `x0`, plus `x1` when present
/// (for the rare two-register return).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct HostReturn {
    pub x0: u64,
    pub x1: Option<u64>,
}

impl From<u64> for HostReturn {
    fn from(x0: u64) -> Self {
        Self { x0, x1: None }
    }
}

impl From<i64> for HostReturn {
    fn from(value: i64) -> Self {
        Self::from(value as u64)
    }
}

impl From<usize> for HostReturn {
    fn from(value: usize) -> Self {
        Self::from(value as u64)
    }
}

impl From<i32> for HostReturn {
    fn from(value: i32) -> Self {
        Self::from(i64::from(value))
    }
}

/// Everything a host handler may touch: guest CPU registers (args in
/// `x0..x7`), guest memory, the guest heap and the Android log buffer.
pub struct HostContext<'a> {
    pub cpu: &'a mut Cpu,
    pub memory: &'a mut Memory,
    pub heap: &'a mut GuestHeap,
    pub log: &'a mut LogBuffer,
    monotonic_start: Instant,
    exit_code: &'a mut Option<i32>,
}

impl HostContext<'_> {
    /// Argument register `x{index}` (0..=7 for AAPCS64 arguments).
    #[must_use]
    pub fn arg(&self, index: usize) -> u64 {
        self.cpu.x.get(index).copied().unwrap_or(0)
    }

    /// Ask the process to stop with `code` after this handler returns
    /// (guest `exit`/`abort` semantics).
    pub fn exit(&mut self, code: i32) {
        *self.exit_code = Some(code);
    }

    /// Read a NUL-terminated guest string as bytes (without the NUL).
    /// Bounded by [`MAX_CSTRING`]; unterminated strings are an error,
    /// never a host-side unbounded scan.
    pub fn read_cstring(&self, address: u64) -> HostResult<Vec<u8>> {
        if address == 0 {
            return Err(HostError::new("null guest string pointer"));
        }
        let mut out = Vec::new();
        let mut chunk = [0u8; 256];
        loop {
            let at = address + out.len() as u64;
            // Read byte-wise at region tails: a fixed chunk could cross
            // into unmapped memory past the NUL.
            let mut read = 0usize;
            while read < chunk.len() {
                match self
                    .memory
                    .read_bytes(at + read as u64, &mut chunk[read..=read])
                {
                    Ok(()) => {
                        if chunk[read] == 0 {
                            out.extend_from_slice(&chunk[..read]);
                            return Ok(out);
                        }
                        read += 1;
                    }
                    Err(error) => return Err(error.into()),
                }
            }
            out.extend_from_slice(&chunk);
            if out.len() > MAX_CSTRING {
                return Err(HostError::new("guest string exceeds 16 MiB bound"));
            }
        }
    }

    /// Read a guest C string lossily as UTF-8 (for log tag/message).
    pub fn read_cstring_lossy(&self, address: u64) -> HostResult<String> {
        Ok(String::from_utf8_lossy(&self.read_cstring(address)?).into_owned())
    }

    pub fn read_bytes(&self, address: u64, len: usize) -> HostResult<Vec<u8>> {
        let mut out = vec![0u8; len];
        self.memory.read_bytes(address, &mut out)?;
        Ok(out)
    }

    pub fn write_bytes(&mut self, address: u64, bytes: &[u8]) -> HostResult<()> {
        self.memory.write_bytes(address, bytes)?;
        Ok(())
    }
}

/// A host function callable from guest code.
pub type HostFn = Box<dyn FnMut(&mut HostContext<'_>) -> HostResult<HostReturn>>;

struct HostFunction {
    name: String,
    handler: HostFn,
}

/// Guest heap allocator: free list over a mapped region, metadata kept
/// host-side. First-fit with splitting and coalescing; every allocation
/// is 16-byte aligned and at least 16 bytes.
#[derive(Debug)]
pub struct GuestHeap {
    base: u64,
    size: usize,
    /// (offset, size, free), sorted by offset, covering the region.
    blocks: Vec<(usize, usize, bool)>,
}

impl GuestHeap {
    #[must_use]
    pub fn new(base: u64, size: usize) -> Self {
        let size = size & !0xf;
        Self {
            base,
            size,
            blocks: if size == 0 {
                Vec::new()
            } else {
                vec![(0, size, true)]
            },
        }
    }

    #[must_use]
    pub const fn base(&self) -> u64 {
        self.base
    }

    #[must_use]
    pub const fn size(&self) -> usize {
        self.size
    }

    #[must_use]
    pub fn used_bytes(&self) -> usize {
        self.blocks
            .iter()
            .filter(|(_, _, free)| !free)
            .map(|(_, size, _)| size)
            .sum()
    }

    #[must_use]
    pub fn free_bytes(&self) -> usize {
        self.size - self.used_bytes()
    }

    /// Allocate `size` bytes (0 allocates a minimal unique block, like
    /// glibc/Bionic `malloc(0)`). Returns `None` on exhaustion.
    pub fn alloc(&mut self, size: usize) -> Option<u64> {
        let wanted = size.max(16).checked_add(15)? & !0xf;
        for index in 0..self.blocks.len() {
            let (offset, block_size, free) = self.blocks[index];
            if !free || block_size < wanted {
                continue;
            }
            if block_size - wanted >= 16 {
                self.blocks[index] = (offset, wanted, false);
                self.blocks
                    .insert(index + 1, (offset + wanted, block_size - wanted, true));
            } else {
                self.blocks[index].2 = false;
            }
            return Some(self.base + offset as u64);
        }
        None
    }

    /// Size of the live allocation starting at `address`, if any.
    #[must_use]
    pub fn allocation_size(&self, address: u64) -> Option<usize> {
        let offset = usize::try_from(address.checked_sub(self.base)?).ok()?;
        self.blocks
            .iter()
            .find(|(o, _, free)| *o == offset && !free)
            .map(|(_, size, _)| *size)
    }

    /// Free a live allocation. `free(0)` is a no-op success; freeing a
    /// pointer this heap did not hand out (or double-free) returns
    /// `false` instead of corrupting state.
    pub fn free(&mut self, address: u64) -> bool {
        if address == 0 {
            return true;
        }
        let Some(offset) = address
            .checked_sub(self.base)
            .and_then(|o| usize::try_from(o).ok())
        else {
            return false;
        };
        let Some(index) = self
            .blocks
            .iter()
            .position(|(o, _, free)| *o == offset && !free)
        else {
            return false;
        };
        self.blocks[index].2 = true;
        // Coalesce with neighbours.
        if index + 1 < self.blocks.len() && self.blocks[index + 1].2 {
            let (_, next_size, _) = self.blocks.remove(index + 1);
            self.blocks[index].1 += next_size;
        }
        if index > 0 && self.blocks[index - 1].2 {
            let (_, size, _) = self.blocks.remove(index);
            self.blocks[index - 1].1 += size;
        }
        true
    }
}

/// Outcome of dispatching one bridge `SVC`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum DispatchOutcome {
    Continue,
    Exited(i32),
    Error { name: String, message: String },
}

/// Registry of host functions plus the guest heap and Android log they
/// operate on. Attach to a process with
/// [`GuestProcess::attach_bridge`](crate::guest::GuestProcess::attach_bridge)
/// or load in one step with
/// [`GuestProcess::load_with_bridge`](crate::guest::GuestProcess::load_with_bridge).
pub struct HostBridge {
    functions: Vec<HostFunction>,
    by_name: HashMap<String, usize>,
    heap: GuestHeap,
    log: LogBuffer,
    monotonic_start: Instant,
}

impl fmt::Debug for HostBridge {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HostBridge")
            .field(
                "functions",
                &self
                    .functions
                    .iter()
                    .map(|function| function.name.as_str())
                    .collect::<Vec<_>>(),
            )
            .field("heap", &self.heap)
            .finish_non_exhaustive()
    }
}

impl Default for HostBridge {
    fn default() -> Self {
        Self::with_bionic_defaults()
    }
}

impl HostBridge {
    /// Empty bridge (no functions) with the default 64 MiB heap.
    #[must_use]
    pub fn new() -> Self {
        Self::with_heap_size(DEFAULT_HEAP_SIZE)
    }

    /// Empty bridge with a custom heap size (tests, constrained hosts).
    #[must_use]
    pub fn with_heap_size(heap_size: usize) -> Self {
        Self {
            functions: Vec::new(),
            by_name: HashMap::new(),
            heap: GuestHeap::new(HOST_HEAP_BASE, heap_size),
            log: LogBuffer::default(),
            monotonic_start: Instant::now(),
        }
    }

    /// Bridge pre-loaded with the implemented Bionic subset:
    /// `malloc/calloc/realloc/free`, `memcpy/memmove/memset/memcmp`,
    /// `strlen/strcmp/strcpy/strncpy/strdup`,
    /// `__android_log_print/__android_log_write`, `abort/exit/_exit`,
    /// `clock_gettime`, `getpid/gettid`, `sched_yield`, `pthread_self`.
    #[must_use]
    pub fn with_bionic_defaults() -> Self {
        let mut bridge = Self::new();
        bridge.register_bionic_defaults();
        bridge
    }

    /// Like [`Self::with_bionic_defaults`] with a custom heap size.
    #[must_use]
    pub fn with_bionic_defaults_and_heap(heap_size: usize) -> Self {
        let mut bridge = Self::with_heap_size(heap_size);
        bridge.register_bionic_defaults();
        bridge
    }

    fn register_bionic_defaults(&mut self) {
        type Builtin = fn(&mut HostContext<'_>) -> HostResult<HostReturn>;
        let builtins: &[(&str, Builtin)] = &[
            ("malloc", builtin_malloc),
            ("calloc", builtin_calloc),
            ("realloc", builtin_realloc),
            ("free", builtin_free),
            ("memcpy", builtin_memcpy),
            ("memmove", builtin_memmove),
            ("memset", builtin_memset),
            ("memcmp", builtin_memcmp),
            ("strlen", builtin_strlen),
            ("strcmp", builtin_strcmp),
            ("strcpy", builtin_strcpy),
            ("strncpy", builtin_strncpy),
            ("strdup", builtin_strdup),
            ("__android_log_print", builtin_android_log_print),
            ("__android_log_write", builtin_android_log_write),
            ("abort", builtin_abort),
            ("exit", builtin_exit),
            ("_exit", builtin_exit),
            ("_Exit", builtin_exit),
            ("clock_gettime", builtin_clock_gettime),
            ("getpid", builtin_getpid),
            ("gettid", builtin_gettid),
            ("sched_yield", builtin_sched_yield),
            ("pthread_self", builtin_pthread_self),
        ];
        for (name, handler) in builtins {
            // Fresh bridge: registration cannot fail.
            let _ = self.register(name, Box::new(*handler));
        }
    }

    /// Register `handler` under `name`; returns its guest stub address.
    /// Duplicate names and exceeding [`MAX_HOST_FUNCTIONS`] are errors,
    /// never silent overwrites.
    pub fn register(&mut self, name: &str, handler: HostFn) -> HostResult<u64> {
        if self.by_name.contains_key(name) {
            return Err(HostError::new(format!(
                "host function {name} already registered"
            )));
        }
        if self.functions.len() >= MAX_HOST_FUNCTIONS {
            return Err(HostError::new("host stub page is full"));
        }
        let index = self.functions.len();
        self.by_name.insert(name.to_owned(), index);
        self.functions.push(HostFunction {
            name: name.to_owned(),
            handler,
        });
        Ok(stub_address(index))
    }

    /// Guest stub address for a registered name, if any.
    #[must_use]
    pub fn stub_address(&self, name: &str) -> Option<u64> {
        self.by_name.get(name).map(|index| stub_address(*index))
    }

    #[must_use]
    pub fn function_names(&self) -> Vec<&str> {
        self.functions
            .iter()
            .map(|function| function.name.as_str())
            .collect()
    }

    #[must_use]
    pub fn heap(&self) -> &GuestHeap {
        &self.heap
    }

    /// Android log entries captured from guest `__android_log_print`.
    #[must_use]
    pub fn log(&self) -> &LogBuffer {
        &self.log
    }

    /// A [`SymbolResolver`] for `GuestProcess::load`: registered names
    /// resolve to their stub addresses, everything else to `None`
    /// (which fails the load for strong imports, as it should).
    #[must_use]
    pub fn resolver(&self) -> HostResolver<'_> {
        HostResolver(self)
    }

    /// Map the stub page and heap into guest memory. Called by
    /// `GuestProcess::attach_bridge`.
    pub(crate) fn map_into(&self, memory: &mut Memory) -> GuestResult<()> {
        let mut stubs = Vec::with_capacity(MAX_HOST_FUNCTIONS * HOST_STUB_SIZE as usize);
        for index in 0..MAX_HOST_FUNCTIONS {
            // movz x16, #index ; svc #HOST_SVC_IMM ; ret ; nop padding
            let movz = 0xD280_0010u32 | ((index as u32 & 0xffff) << 5);
            let svc = 0xD400_0001u32 | (u32::from(HOST_SVC_IMM) << 5);
            stubs.extend_from_slice(&movz.to_le_bytes());
            stubs.extend_from_slice(&svc.to_le_bytes());
            stubs.extend_from_slice(&0xD65F_03C0u32.to_le_bytes()); // ret
            stubs.extend_from_slice(&0xD503_201Fu32.to_le_bytes()); // nop
        }
        memory
            .map_bytes(HOST_STUB_BASE, stubs, Permissions::RX)
            .map_err(GuestError::Memory)?;
        memory
            .map(HOST_HEAP_BASE, self.heap.size(), Permissions::RW)
            .map_err(GuestError::Memory)?;
        Ok(())
    }

    /// Run the handler selected by `x16`. The caller has already
    /// verified the `SVC` immediate is [`HOST_SVC_IMM`].
    pub(crate) fn dispatch(&mut self, cpu: &mut Cpu, memory: &mut Memory) -> DispatchOutcome {
        let index = cpu.x[16] as usize;
        let Self {
            functions,
            heap,
            log,
            monotonic_start,
            ..
        } = self;
        let Some(function) = functions.get_mut(index) else {
            return DispatchOutcome::Error {
                name: format!("<bridge index {index}>"),
                message: "no host function registered at this stub index".into(),
            };
        };
        let mut exit_code = None;
        let mut context = HostContext {
            cpu,
            memory,
            heap,
            log,
            monotonic_start: *monotonic_start,
            exit_code: &mut exit_code,
        };
        match (function.handler)(&mut context) {
            Ok(value) => {
                context.cpu.x[0] = value.x0;
                if let Some(x1) = value.x1 {
                    context.cpu.x[1] = x1;
                }
                match exit_code {
                    Some(code) => DispatchOutcome::Exited(code),
                    None => DispatchOutcome::Continue,
                }
            }
            Err(error) => DispatchOutcome::Error {
                name: function.name.clone(),
                message: error.message,
            },
        }
    }
}

const fn stub_address(index: usize) -> u64 {
    HOST_STUB_BASE + index as u64 * HOST_STUB_SIZE
}

/// [`SymbolResolver`] borrowing a [`HostBridge`]; see
/// [`HostBridge::resolver`].
pub struct HostResolver<'a>(&'a HostBridge);

impl SymbolResolver for HostResolver<'_> {
    fn resolve(&mut self, name: &str) -> Option<u64> {
        self.0.stub_address(name)
    }
}

// ---------------------------------------------------------------------------
// Bionic builtins. Args follow AAPCS64 (x0..x7); returns go to x0.
// ---------------------------------------------------------------------------

#[allow(clippy::unnecessary_wraps)] // uniform handler signature
fn builtin_malloc(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let size = usize::try_from(context.arg(0)).unwrap_or(usize::MAX);
    Ok(context.heap.alloc(size).unwrap_or(0).into())
}

fn builtin_calloc(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let count = usize::try_from(context.arg(0)).unwrap_or(usize::MAX);
    let size = usize::try_from(context.arg(1)).unwrap_or(usize::MAX);
    let Some(total) = count.checked_mul(size) else {
        return Ok(0u64.into());
    };
    let Some(address) = context.heap.alloc(total) else {
        return Ok(0u64.into());
    };
    // Heap memory may hold a previous allocation's bytes: zero it.
    let zeros = vec![0u8; COPY_CHUNK];
    let mut done = 0usize;
    while done < total {
        let step = (total - done).min(COPY_CHUNK);
        context.write_bytes(address + done as u64, &zeros[..step])?;
        done += step;
    }
    Ok(address.into())
}

fn builtin_realloc(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let pointer = context.arg(0);
    let size = usize::try_from(context.arg(1)).unwrap_or(usize::MAX);
    if pointer == 0 {
        return builtin_malloc(context);
    }
    if size == 0 {
        context.heap.free(pointer);
        return Ok(0u64.into());
    }
    let Some(old_size) = context.heap.allocation_size(pointer) else {
        return Err(HostError::new(format!(
            "realloc of pointer {pointer:#x} not owned by the guest heap"
        )));
    };
    if size <= old_size {
        // Shrink in place; the block keeps its recorded size.
        return Ok(pointer.into());
    }
    let Some(new_address) = context.heap.alloc(size) else {
        return Ok(0u64.into()); // old block untouched, per C semantics
    };
    let copy = old_size.min(size);
    let mut done = 0usize;
    while done < copy {
        let step = (copy - done).min(COPY_CHUNK);
        let bytes = context.read_bytes(pointer + done as u64, step)?;
        context.write_bytes(new_address + done as u64, &bytes)?;
        done += step;
    }
    context.heap.free(pointer);
    Ok(new_address.into())
}

fn builtin_free(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let pointer = context.arg(0);
    if !context.heap.free(pointer) {
        return Err(HostError::new(format!(
            "free of pointer {pointer:#x} not owned by the guest heap (double-free?)"
        )));
    }
    Ok(0u64.into())
}

fn copy_guest(context: &mut HostContext<'_>, dst: u64, src: u64, len: usize) -> HostResult<()> {
    let mut done = 0usize;
    while done < len {
        let step = (len - done).min(COPY_CHUNK);
        let bytes = context.read_bytes(src + done as u64, step)?;
        context.write_bytes(dst + done as u64, &bytes)?;
        done += step;
    }
    Ok(())
}

fn builtin_memcpy(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let (dst, src) = (context.arg(0), context.arg(1));
    let len = usize::try_from(context.arg(2)).unwrap_or(usize::MAX);
    copy_guest(context, dst, src, len)?;
    Ok(dst.into())
}

fn builtin_memmove(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let (dst, src) = (context.arg(0), context.arg(1));
    let len = usize::try_from(context.arg(2)).unwrap_or(usize::MAX);
    if dst > src && dst < src + len as u64 {
        // Overlapping with dst above src: copy backwards chunk-wise.
        let mut remaining = len;
        while remaining > 0 {
            let step = remaining.min(COPY_CHUNK);
            let start = remaining - step;
            let bytes = context.read_bytes(src + start as u64, step)?;
            context.write_bytes(dst + start as u64, &bytes)?;
            remaining -= step;
        }
    } else {
        copy_guest(context, dst, src, len)?;
    }
    Ok(dst.into())
}

fn builtin_memset(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let dst = context.arg(0);
    let byte = context.arg(1) as u8;
    let len = usize::try_from(context.arg(2)).unwrap_or(usize::MAX);
    let fill = vec![byte; COPY_CHUNK];
    let mut done = 0usize;
    while done < len {
        let step = (len - done).min(COPY_CHUNK);
        context.write_bytes(dst + done as u64, &fill[..step])?;
        done += step;
    }
    Ok(dst.into())
}

fn builtin_memcmp(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let (a, b) = (context.arg(0), context.arg(1));
    let len = usize::try_from(context.arg(2)).unwrap_or(usize::MAX);
    let mut done = 0usize;
    while done < len {
        let step = (len - done).min(COPY_CHUNK);
        let left = context.read_bytes(a + done as u64, step)?;
        let right = context.read_bytes(b + done as u64, step)?;
        for (x, y) in left.iter().zip(&right) {
            if x != y {
                return Ok(HostReturn::from(i32::from(*x) - i32::from(*y)));
            }
        }
        done += step;
    }
    Ok(0i32.into())
}

fn builtin_strlen(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    Ok(context.read_cstring(context.arg(0))?.len().into())
}

fn builtin_strcmp(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let left = context.read_cstring(context.arg(0))?;
    let right = context.read_cstring(context.arg(1))?;
    for index in 0..left.len().max(right.len()) {
        let x = left.get(index).copied().unwrap_or(0);
        let y = right.get(index).copied().unwrap_or(0);
        if x != y {
            return Ok(HostReturn::from(i32::from(x) - i32::from(y)));
        }
    }
    Ok(0i32.into())
}

fn builtin_strcpy(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let dst = context.arg(0);
    let mut bytes = context.read_cstring(context.arg(1))?;
    bytes.push(0);
    context.write_bytes(dst, &bytes)?;
    Ok(dst.into())
}

fn builtin_strncpy(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let dst = context.arg(0);
    let len = usize::try_from(context.arg(2)).unwrap_or(usize::MAX);
    let source = context.read_cstring(context.arg(1))?;
    let mut out = vec![0u8; len];
    let copy = source.len().min(len);
    out[..copy].copy_from_slice(&source[..copy]);
    context.write_bytes(dst, &out)?;
    Ok(dst.into())
}

fn builtin_strdup(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let mut bytes = context.read_cstring(context.arg(0))?;
    bytes.push(0);
    let Some(address) = context.heap.alloc(bytes.len()) else {
        return Ok(0u64.into());
    };
    context.write_bytes(address, &bytes)?;
    Ok(address.into())
}

fn builtin_android_log_write(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let priority = LogPriority::from_i32(context.arg(0) as i32).unwrap_or(LogPriority::Info);
    let tag = context.read_cstring_lossy(context.arg(1))?;
    let text = context.read_cstring_lossy(context.arg(2))?;
    Ok(context.log.android_log_print(priority, &tag, &text).into())
}

fn builtin_android_log_print(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let priority = LogPriority::from_i32(context.arg(0) as i32).unwrap_or(LogPriority::Info);
    let tag = context.read_cstring_lossy(context.arg(1))?;
    let format = context.read_cstring_lossy(context.arg(2))?;
    // Variadic args: x3..x7, then the guest stack (AAPCS64).
    let mut args: Vec<u64> = (3..8).map(|index| context.arg(index)).collect();
    for slot in 0..8u64 {
        let value = context
            .memory
            .read_int(context.cpu.sp + slot * 8, 8)
            .unwrap_or(0);
        args.push(value);
    }
    let message = format_guest(context, &format, &args)?;
    Ok(context
        .log
        .android_log_print(priority, &tag, &message)
        .into())
}

/// Minimal printf for guest log lines: `%s %d %i %u %x %X %p %c %%`,
/// optional `l`/`ll`/`z` length and simple width/zero-pad. Unknown
/// conversions are emitted literally instead of guessing.
fn format_guest(context: &HostContext<'_>, format: &str, args: &[u64]) -> HostResult<String> {
    let mut out = String::new();
    let mut next_arg = 0usize;
    let mut chars = format.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch != '%' {
            out.push(ch);
            continue;
        }
        let mut spec = String::from("%");
        // Flags / width.
        while let Some(&next) = chars.peek() {
            if next.is_ascii_digit() || matches!(next, '-' | '+' | ' ' | '#' | '0') {
                spec.push(next);
                chars.next();
            } else {
                break;
            }
        }
        // Length modifiers.
        while let Some(&next) = chars.peek() {
            if matches!(next, 'l' | 'h' | 'z' | 't' | 'j') {
                spec.push(next);
                chars.next();
            } else {
                break;
            }
        }
        let Some(conversion) = chars.next() else {
            out.push_str(&spec);
            break;
        };
        if conversion == '%' {
            out.push('%');
            continue;
        }
        let value = args.get(next_arg).copied().unwrap_or(0);
        next_arg += 1;
        let rendered = match conversion {
            's' => {
                if value == 0 {
                    "(null)".to_owned()
                } else {
                    context.read_cstring_lossy(value)?
                }
            }
            'd' | 'i' => format!("{}", value as i64),
            'u' => format!("{value}"),
            'x' => format!("{value:x}"),
            'X' => format!("{value:X}"),
            'p' => format!("{value:#x}"),
            'c' => char::from_u32(value as u32).unwrap_or('?').to_string(),
            other => format!("%{other}"),
        };
        out.push_str(&rendered);
    }
    Ok(out)
}

#[allow(clippy::unnecessary_wraps)] // uniform handler signature
fn builtin_abort(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    context.exit(ABORT_EXIT_CODE);
    Ok(0u64.into())
}

#[allow(clippy::unnecessary_wraps)] // uniform handler signature
fn builtin_exit(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    context.exit(context.arg(0) as i32);
    Ok(0u64.into())
}

fn builtin_clock_gettime(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    const CLOCK_REALTIME: u64 = 0;
    const CLOCK_MONOTONIC: u64 = 1;
    let (seconds, nanos) = match context.arg(0) {
        CLOCK_REALTIME => {
            let now = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default();
            (now.as_secs() as i64, i64::from(now.subsec_nanos()))
        }
        CLOCK_MONOTONIC => {
            let elapsed = context.monotonic_start.elapsed();
            (elapsed.as_secs() as i64, i64::from(elapsed.subsec_nanos()))
        }
        // Unsupported clock: -1, errno not set (no TLS yet, documented).
        _ => return Ok(HostReturn::from(-1i64)),
    };
    let timespec = context.arg(1);
    if timespec == 0 {
        return Ok(HostReturn::from(-1i64));
    }
    context
        .memory
        .write_int(timespec, 8, seconds as u64)
        .map_err(HostError::from)?;
    context
        .memory
        .write_int(timespec + 8, 8, nanos as u64)
        .map_err(HostError::from)?;
    Ok(0i64.into())
}

#[allow(clippy::unnecessary_wraps)] // uniform handler signature
fn builtin_getpid(_context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    Ok(u64::from(std::process::id()).into())
}

#[allow(clippy::unnecessary_wraps)] // uniform handler signature
fn builtin_gettid(_context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    Ok(MAIN_THREAD_ID.into())
}

#[allow(clippy::unnecessary_wraps)] // uniform handler signature
fn builtin_sched_yield(_context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    std::thread::yield_now();
    Ok(0i64.into())
}

#[allow(clippy::unnecessary_wraps)] // uniform handler signature
fn builtin_pthread_self(_context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    Ok(MAIN_THREAD_ID.into())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::guest::{CallOutcome, GuestError, GuestProcess, SvcDecision};

    // Synthetic AArch64 ET_DYN ELF (file offset == vaddr):
    //   RX 0x0000..0x1000 code, RW 0x1000..0x2000 (GOT at 0x1000,
    //   strings at 0x1300, dynstr/dynsym/hash/rela/dynamic from 0x1400).
    // Guest entry points (offsets):
    //   0x100 use_imports: malloc(32); memcpy(p, "hello", 6); strlen(p)
    //   0x160 log_line:    __android_log_print(4, "FF", "len=%d %s", 42, "ok")
    //   0x1c0 exit_now:    exit(7); return 99 (unreachable)
    //   0x200 foreign_svc: svc #0; x0 += 1; ret
    //   0x220 call_first:  tail-call GOT[0] with x0 unchanged
    const USE_IMPORTS: u64 = 0x100;
    const LOG_LINE: u64 = 0x160;
    const EXIT_NOW: u64 = 0x1c0;
    const FOREIGN_SVC: u64 = 0x200;
    const CALL_FIRST: u64 = 0x220;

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

    // Call GOT slot `slot` (at guest 0x1000 + slot*8), preserving x30 via
    // the caller's frame: adrp x16, 0x1000; ldr x16, [x16, #slot*8]; blr x16
    fn call_got(slot: u32) -> [u32; 3] {
        [0xB000_0010, 0xF940_0210 | (slot << 10), 0xD63F_0200]
    }

    fn build_elf(imports: &[&str]) -> Vec<u8> {
        let mut buf = vec![0u8; 0x2000];
        buf[0..4].copy_from_slice(b"\x7fELF");
        buf[4] = 2;
        buf[5] = 1;
        buf[6] = 1;
        put_u16(&mut buf, 16, 3); // ET_DYN
        put_u16(&mut buf, 18, 183); // AArch64
        put_u32(&mut buf, 20, 1);
        put_u64(&mut buf, 24, USE_IMPORTS);
        put_u64(&mut buf, 32, 64);
        put_u16(&mut buf, 52, 64);
        put_u16(&mut buf, 54, 56);
        put_u16(&mut buf, 56, 3);
        let phdr = |buf: &mut [u8], index: usize, kind: u32, flags: u32, off: u64, size: u64| {
            let at = 64 + index * 56;
            put_u32(buf, at, kind);
            put_u32(buf, at + 4, flags);
            put_u64(buf, at + 8, off);
            put_u64(buf, at + 16, off);
            put_u64(buf, at + 24, off);
            put_u64(buf, at + 32, size);
            put_u64(buf, at + 40, size);
            put_u64(buf, at + 48, 0x1000);
        };
        phdr(&mut buf, 0, 1, 5, 0, 0x1000);
        phdr(&mut buf, 1, 1, 6, 0x1000, 0x1000);
        phdr(&mut buf, 2, 2, 6, 0x1c00, 10 * 16);

        let code = |buf: &mut [u8], at: u64, insns: &[u32]| {
            for (i, insn) in insns.iter().enumerate() {
                put_u32(buf, at as usize + i * 4, *insn);
            }
        };
        // use_imports: stp x19,x30,[sp,#-16]!; movz x0,#32; bl malloc;
        //   orr x19,xzr,x0; orr x0,xzr,x19; adrp x1,0x1000; add x1,#0x300;
        //   movz x2,#6; bl memcpy; orr x0,xzr,x19; bl strlen;
        //   ldp x19,x30,[sp],#16; ret
        let mut insns = vec![0xA9BF_7BF3, 0xD280_0400];
        insns.extend(call_got(0)); // malloc
        insns.extend([
            0xAA00_03F3,
            0xAA13_03E0,
            0xB000_0001,
            0x910C_0021,
            0xD280_00C2,
        ]);
        insns.extend(call_got(1)); // memcpy
        insns.push(0xAA13_03E0);
        insns.extend(call_got(2)); // strlen
        insns.extend([0xA8C1_7BF3, 0xD65F_03C0]);
        code(&mut buf, USE_IMPORTS, &insns);
        // log_line: stp x19,x30,[sp,#-16]!; movz x0,#4; adrp x1; add x1,#0x310;
        //   adrp x2; add x2,#0x320; movz x3,#42; adrp x4; add x4,#0x330;
        //   bl __android_log_print; ldp; ret
        let mut insns = vec![
            0xA9BF_7BF3,
            0xD280_0080, // movz x0, #4 (ANDROID_LOG_INFO)
            0xB000_0001,
            0x910C_4021, // add x1, x1, #0x310
            0xB000_0002,
            0x910C_8042, // add x2, x2, #0x320
            0xD280_0543, // movz x3, #42
            0xB000_0004,
            0x910C_C084, // add x4, x4, #0x330
        ];
        insns.extend(call_got(3)); // __android_log_print
        insns.extend([0xA8C1_7BF3, 0xD65F_03C0]);
        code(&mut buf, LOG_LINE, &insns);
        // exit_now: stp; movz x0,#7; bl exit; movz x0,#99; ldp; ret
        let mut insns = vec![0xA9BF_7BF3, 0xD280_00E0];
        insns.extend(call_got(4)); // exit
        insns.extend([0xD280_0C60, 0xA8C1_7BF3, 0xD65F_03C0]);
        code(&mut buf, EXIT_NOW, &insns);
        // foreign_svc: svc #0; add x0,x0,#1; ret
        code(
            &mut buf,
            FOREIGN_SVC,
            &[0xD400_0001, 0x9100_0400, 0xD65F_03C0],
        );
        // call_first: adrp x16,0x1000; ldr x16,[x16]; br x16
        code(
            &mut buf,
            CALL_FIRST,
            &[0xB000_0010, 0xF940_0210, 0xD61F_0200],
        );

        // Strings.
        buf[0x1300..0x1306].copy_from_slice(b"hello\0");
        buf[0x1310..0x1313].copy_from_slice(b"FF\0");
        buf[0x1320..0x132a].copy_from_slice(b"len=%d %s\0");
        buf[0x1330..0x1333].copy_from_slice(b"ok\0");

        // dynstr + dynsym + hash + rela + dynamic, laid out from 0x1400.
        let mut dynstr = vec![0u8];
        let mut name_offsets = Vec::new();
        for name in imports {
            name_offsets.push(dynstr.len() as u32);
            dynstr.extend_from_slice(name.as_bytes());
            dynstr.push(0);
        }
        let strtab = 0x1400usize;
        buf[strtab..strtab + dynstr.len()].copy_from_slice(&dynstr);
        let symtab = 0x1500usize;
        for (i, name_offset) in name_offsets.iter().enumerate() {
            let at = symtab + (i + 1) * 24;
            put_u32(&mut buf, at, *name_offset);
            buf[at + 4] = 0x12; // GLOBAL FUNC
        }
        let hash = 0x1700usize;
        put_u32(&mut buf, hash, 1);
        put_u32(&mut buf, hash + 4, (imports.len() + 1) as u32);
        let rela = 0x1800usize;
        for i in 0..imports.len() {
            let at = rela + i * 24;
            put_u64(&mut buf, at, 0x1000 + (i as u64) * 8); // GOT slot
            put_u64(&mut buf, at + 8, (((i + 1) as u64) << 32) | 0x402); // JUMP_SLOT (1026)
            put_i64(&mut buf, at + 16, 0);
        }
        let dynamic: [(i64, u64); 10] = [
            (4, hash as u64),
            (5, strtab as u64),
            (6, symtab as u64),
            (10, dynstr.len() as u64),
            (11, 24),
            (7, rela as u64),
            (8, (imports.len() * 24) as u64),
            (9, 24),
            (0, 0),
            (0, 0),
        ];
        for (i, (tag, value)) in dynamic.iter().enumerate() {
            put_i64(&mut buf, 0x1c00 + i * 16, *tag);
            put_u64(&mut buf, 0x1c00 + i * 16 + 8, *value);
        }
        buf
    }

    fn load_with_defaults() -> GuestProcess {
        let elf = build_elf(&["malloc", "memcpy", "strlen", "__android_log_print", "exit"]);
        GuestProcess::load_with_bridge(&elf, HostBridge::with_bionic_defaults_and_heap(1024 * 1024))
            .expect("guest ELF loads with bridge")
    }

    #[test]
    fn guest_malloc_memcpy_strlen_through_bridge() {
        let mut process = load_with_defaults();
        let base = process.config().load_base;
        let outcome = process.call(base + USE_IMPORTS, [0; 8], 10_000);
        assert_eq!(outcome, CallOutcome::Returned(5)); // strlen("hello")
                                                       // The allocation is live in the guest heap and 16-byte aligned.
        let bridge = process.bridge().expect("bridge attached");
        assert!(bridge.heap().used_bytes() >= 32);
        assert_eq!(bridge.heap().base(), HOST_HEAP_BASE);
    }

    #[test]
    fn guest_log_is_captured_with_formatting() {
        let mut process = load_with_defaults();
        let base = process.config().load_base;
        let outcome = process.call(base + LOG_LINE, [0; 8], 10_000);
        assert!(matches!(outcome, CallOutcome::Returned(n) if n > 0));
        let entries = process.bridge().expect("bridge").log().entries();
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].render(), "I/FF: len=42 ok");
    }

    #[test]
    fn guest_exit_stops_process_with_code() {
        let mut process = load_with_defaults();
        let base = process.config().load_base;
        let outcome = process.call(base + EXIT_NOW, [0; 8], 10_000);
        assert_eq!(outcome, CallOutcome::Exited(7));
    }

    #[test]
    fn unknown_host_symbol_still_fails_load() {
        let elf = build_elf(&[
            "malloc",
            "memcpy",
            "strlen",
            "__android_log_print",
            "definitely_missing_fn",
        ]);
        // GOT slots in code don't matter: load must fail on the import.
        let result = GuestProcess::load_with_bridge(
            &elf,
            HostBridge::with_bionic_defaults_and_heap(64 * 1024),
        );
        match result {
            Err(GuestError::UnresolvedSymbols(names)) => {
                assert_eq!(names, vec!["definitely_missing_fn".to_owned()]);
            }
            other => panic!("expected UnresolvedSymbols, got {other:?}"),
        }
    }

    #[test]
    fn foreign_svc_still_reaches_callback() {
        let mut process = load_with_defaults();
        let base = process.config().load_base;
        // Plain call(): bridge must not swallow svc #0.
        let outcome = process.call(base + FOREIGN_SVC, [41, 0, 0, 0, 0, 0, 0, 0], 1000);
        assert_eq!(
            outcome,
            CallOutcome::TrapSvc {
                imm: 0,
                pc: base + FOREIGN_SVC
            }
        );
        let mut seen = Vec::new();
        let outcome = process.call_with_svc(
            base + FOREIGN_SVC,
            [41, 0, 0, 0, 0, 0, 0, 0],
            1000,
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
    fn custom_handler_and_direct_stub_calls() {
        let mut bridge = HostBridge::with_bionic_defaults_and_heap(64 * 1024);
        let answer = bridge
            .register(
                "answer",
                Box::new(|context| Ok((context.arg(0) + 42).into())),
            )
            .expect("register");
        assert_eq!(bridge.stub_address("answer"), Some(answer));
        assert!(bridge
            .register("answer", Box::new(|_| Ok(0u64.into())))
            .is_err());
        let elf = build_elf(&["answer"]);
        let mut process = GuestProcess::load_with_bridge(&elf, bridge).expect("loads");
        let base = process.config().load_base;
        // Guest tail-calls the import; x0 flows through the handler.
        assert_eq!(
            process.call(base + CALL_FIRST, [8, 0, 0, 0, 0, 0, 0, 0], 1000),
            CallOutcome::Returned(50)
        );
        // Direct stub calls from the host side work too (clock_gettime).
        let bridge = process.bridge().expect("bridge");
        let malloc = bridge.stub_address("malloc").unwrap();
        let clock = bridge.stub_address("clock_gettime").unwrap();
        let getpid = bridge.stub_address("getpid").unwrap();
        let CallOutcome::Returned(buffer) = process.call(malloc, [16, 0, 0, 0, 0, 0, 0, 0], 1000)
        else {
            panic!("malloc stub call failed");
        };
        assert_eq!(buffer % 16, 0);
        assert_eq!(
            process.call(clock, [0, buffer, 0, 0, 0, 0, 0, 0], 1000),
            CallOutcome::Returned(0)
        );
        assert!(process.read_u64(buffer).unwrap() > 1_700_000_000);
        assert_eq!(
            process.call(getpid, [0; 8], 1000),
            CallOutcome::Returned(u64::from(std::process::id()))
        );
    }

    #[test]
    fn handler_error_is_explicit_outcome() {
        let mut bridge = HostBridge::with_heap_size(64 * 1024);
        bridge
            .register(
                "boom",
                Box::new(|_| Err(HostError::new("deliberate failure"))),
            )
            .expect("register");
        let elf = build_elf(&["boom"]);
        let mut process = GuestProcess::load_with_bridge(&elf, bridge).expect("loads");
        let base = process.config().load_base;
        assert_eq!(
            process.call(base + CALL_FIRST, [0; 8], 1000),
            CallOutcome::HostError {
                name: "boom".to_owned(),
                message: "deliberate failure".to_owned(),
            }
        );
    }

    #[test]
    fn heap_alignment_reuse_and_coalescing() {
        let mut heap = GuestHeap::new(HOST_HEAP_BASE, 4096);
        let a = heap.alloc(24).expect("a");
        let b = heap.alloc(100).expect("b");
        assert_eq!(a % 16, 0);
        assert_eq!(b % 16, 0);
        assert_ne!(a, b);
        // Freed block is reused for a same-or-smaller request.
        assert!(heap.free(a));
        let c = heap.alloc(16).expect("c");
        assert_eq!(c, a);
        // Double-free and foreign pointers are rejected, free(0) is fine.
        assert!(heap.free(c));
        assert!(!heap.free(c));
        assert!(!heap.free(0x1234));
        assert!(heap.free(0));
        // After freeing everything, coalescing allows a near-full alloc.
        assert!(heap.free(b));
        assert_eq!(heap.free_bytes(), 4096);
        assert!(heap.alloc(4096).is_some());
        assert!(heap.alloc(16).is_none());
    }
}
