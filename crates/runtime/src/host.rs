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
//! Threading is *cooperative and single-threaded*: `pthread_create`
//! only enqueues a job; it runs when the current job calls
//! `pthread_join`, `sched_yield` or `pthread_cond_wait` (yield
//! points), executed by re-entering the interpreter from the bridge
//! dispatch. There are no real host threads and no preemption: a job
//! that waits without yielding (or spins) blocks everything, a mutex
//! held by a job that is not running yields `EDEADLK` instead of
//! blocking forever, and `futex` is not provided. `pthread_self`
//! returns the running job's real id (main = [`MAIN_THREAD_ID`]).
//! `dlopen` resolves already-loaded guest libraries registered via
//! [`HostBridge::register_guest_library`] and known system library
//! names (served by bridge stubs); it does not load new ELF files
//! from disk, and `dlclose` is a documented no-op (libraries stay
//! loaded). `__android_log_print` supports
//! `%s %d %i %u %x %X %p %c %%` and the `l` length modifier, reading
//! variadic args from `x3..x7` then the guest stack, per AAPCS64.
//!
//! File I/O is sandboxed under a guest root directory (see
//! [`HostBridge::set_files_root`]; a per-process temp directory by
//! default). Path rule: known Android app prefixes
//! (`/data/data/<pkg>/`, `/data/user/<uid>/<pkg>/`,
//! `/data/user_de/<uid>/<pkg>/`,
//! `/storage/emulated/<uid>/Android/data/<pkg>/`,
//! `/sdcard/Android/data/<pkg>/`) are stripped and the remainder is
//! resolved under the root; any other absolute path is treated as
//! relative to the root (leading `/` dropped); relative paths resolve
//! against the guest cwd (initially `/`, i.e. the root). `..` may move
//! within the root but escaping it is `EACCES`, and symlink escapes are
//! rejected the same way. Guest fd 0/1/2 are captured stdin/stdout/
//! stderr buffers; `errno` lives in a dedicated guest cell returned by
//! `__errno()` (one guest thread, so no real TLS yet). `fsync` is a
//! documented no-op returning success for a valid fd: writes already go
//! to the host filesystem synchronously through `std::fs`, and we do
//! not claim durability guarantees beyond that.

use std::collections::{HashMap, VecDeque};
use std::fmt;
use std::fs;
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::{FileExt, MetadataExt, OpenOptionsExt, PermissionsExt};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use ff_aarch64::{Cpu, Interpreter, Memory, Permissions, StepOutcome, HALT_ADDRESS};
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
/// Guest address of the `errno` cell returned by `__errno()`. One
/// guest thread today, so a single process-wide cell is honest; real
/// per-thread TLS replaces it when threading lands.
pub const ERRNO_ADDRESS: u64 = HOST_STUB_BASE + MAX_HOST_FUNCTIONS as u64 * HOST_STUB_SIZE;

// Linux/Android errno values used by the file/environment builtins.
pub const ENOENT: i32 = 2;
pub const EIO: i32 = 5;
pub const EBADF: i32 = 9;
pub const EACCES: i32 = 13;
pub const EEXIST: i32 = 17;
pub const ENOTDIR: i32 = 20;
pub const EISDIR: i32 = 21;
pub const EINVAL: i32 = 22;
pub const ENOSPC: i32 = 28;
pub const ESPIPE: i32 = 29;
pub const ERANGE: i32 = 34;
pub const ENOTEMPTY: i32 = 39;
pub const EPERM: i32 = 1;
pub const ESRCH: i32 = 3;
pub const EBUSY: i32 = 16;
pub const EDEADLK: i32 = 35;
pub const ENOSYS: i32 = 38;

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
/// `x0..x7`), guest memory, the guest heap, the Android log buffer and
/// the guest file/environment state.
pub struct HostContext<'a> {
    pub cpu: &'a mut Cpu,
    pub memory: &'a mut Memory,
    pub heap: &'a mut GuestHeap,
    pub log: &'a mut LogBuffer,
    pub files: &'a mut GuestFiles,
    /// Cooperative-threading / dlopen / libc state of the bridge.
    pub state: &'a mut BridgeState,
    monotonic_start: Instant,
    exit_code: &'a mut Option<i32>,
    guest_call: &'a mut GuestCallFn<'a>,
}

/// Parts handed to the nested-guest-call machinery (internal).
struct CallParts<'a> {
    cpu: &'a mut Cpu,
    memory: &'a mut Memory,
    heap: &'a mut GuestHeap,
    log: &'a mut LogBuffer,
    files: &'a mut GuestFiles,
    state: &'a mut BridgeState,
}

type GuestCallFn<'a> = dyn FnMut(u64, [u64; 8], CallParts<'_>) -> HostResult<u64> + 'a;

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

    /// Call a guest function synchronously by re-entering the
    /// interpreter (bridge `SVC`s inside it dispatch recursively).
    /// The caller's CPU state is saved and restored; the nested call
    /// gets a fresh heap-allocated stack. Foreign `SVC`s inside the
    /// nested call are an explicit error (no user callback exists at
    /// this depth), and guest `exit`/`abort` inside it stops the
    /// whole process. This is what makes cooperative `pthread_join`,
    /// `qsort` comparators and `pthread_once` real.
    pub fn call_guest(&mut self, address: u64, args: [u64; 8]) -> HostResult<u64> {
        (self.guest_call)(
            address,
            args,
            CallParts {
                cpu: self.cpu,
                memory: self.memory,
                heap: self.heap,
                log: self.log,
                files: self.files,
                state: self.state,
            },
        )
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

    /// Set the guest `errno` cell (the one `__errno()` points at).
    pub fn set_errno(&mut self, errno: i32) {
        let _ = self
            .memory
            .write_int(ERRNO_ADDRESS, 4, u64::from(errno as u32));
    }

    /// Current guest `errno` value.
    #[must_use]
    pub fn errno(&self) -> i32 {
        self.memory.read_int(ERRNO_ADDRESS, 4).unwrap_or(0) as u32 as i32
    }

    /// POSIX-style failure: set `errno` and return `-1`.
    pub fn fail(&mut self, errno: i32) -> HostResult<HostReturn> {
        self.set_errno(errno);
        Ok(HostReturn::from(-1i64))
    }

    /// POSIX-style failure from a host I/O error (Linux errno numbers
    /// are shared with Android, so the raw OS error passes through).
    pub fn fail_io(&mut self, error: &io::Error) -> HostResult<HostReturn> {
        self.fail(error.raw_os_error().unwrap_or(EIO))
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

/// One open guest descriptor.
enum GuestFd {
    Stdin,
    Stdout,
    Stderr,
    File { file: fs::File, path: PathBuf },
}

impl GuestFd {
    fn try_clone(&self) -> io::Result<Self> {
        Ok(match self {
            Self::Stdin => Self::Stdin,
            Self::Stdout => Self::Stdout,
            Self::Stderr => Self::Stderr,
            Self::File { file, path } => Self::File {
                file: file.try_clone()?,
                path: path.clone(),
            },
        })
    }
}

static TEMP_ROOT_COUNTER: AtomicU64 = AtomicU64::new(0);

impl fmt::Debug for GuestFd {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Stdin => f.write_str("Stdin"),
            Self::Stdout => f.write_str("Stdout"),
            Self::Stderr => f.write_str("Stderr"),
            Self::File { path, .. } => write!(f, "File({path:?})"),
        }
    }
}

/// Guest file/environment state: descriptor table (0/1/2 captured
/// stdio, new fds from 3), sandboxed root directory, guest cwd and
/// environment map. See the module docs for the path rule.
#[derive(Debug)]
pub struct GuestFiles {
    root: Option<PathBuf>,
    fds: Vec<Option<GuestFd>>,
    stdin: VecDeque<u8>,
    stdout: Vec<u8>,
    stderr: Vec<u8>,
    /// Guest cwd as components under the root (empty = `/`).
    cwd: Vec<std::ffi::OsString>,
    env: HashMap<String, String>,
    /// Cached guest pointers for `getenv` results, invalidated on change.
    env_ptrs: HashMap<String, u64>,
}

impl Default for GuestFiles {
    fn default() -> Self {
        Self::new()
    }
}

impl GuestFiles {
    #[must_use]
    pub fn new() -> Self {
        Self {
            root: None,
            fds: vec![
                Some(GuestFd::Stdin),
                Some(GuestFd::Stdout),
                Some(GuestFd::Stderr),
            ],
            stdin: VecDeque::new(),
            stdout: Vec::new(),
            stderr: Vec::new(),
            cwd: Vec::new(),
            env: HashMap::new(),
            env_ptrs: HashMap::new(),
        }
    }

    /// Fix the sandbox root (created if missing). Guest paths resolve
    /// under it per the module-doc rule.
    pub fn set_root(&mut self, root: impl Into<PathBuf>) -> HostResult<()> {
        let root = root.into();
        fs::create_dir_all(&root)
            .map_err(|e| HostError::new(format!("cannot create files root: {e}")))?;
        self.root = Some(root);
        Ok(())
    }

    /// Current root, if fixed or already materialised.
    #[must_use]
    pub fn root(&self) -> Option<&Path> {
        self.root.as_deref()
    }

    /// Root, materialising a per-process temp directory on first use.
    fn ensure_root(&mut self) -> Result<PathBuf, i32> {
        if let Some(root) = &self.root {
            return Ok(root.clone());
        }
        let unique = TEMP_ROOT_COUNTER.fetch_add(1, Ordering::Relaxed);
        let root =
            std::env::temp_dir().join(format!("ff-linux-runtime-{}-{unique}", std::process::id()));
        fs::create_dir_all(&root).map_err(|e| e.raw_os_error().unwrap_or(EIO))?;
        self.root = Some(root.clone());
        Ok(root)
    }

    #[must_use]
    pub fn stdout(&self) -> &[u8] {
        &self.stdout
    }

    #[must_use]
    pub fn stderr(&self) -> &[u8] {
        &self.stderr
    }

    /// Queue bytes for guest reads on fd 0.
    pub fn push_stdin(&mut self, bytes: &[u8]) {
        self.stdin.extend(bytes.iter().copied());
    }

    #[must_use]
    pub fn stdin_remaining(&self) -> usize {
        self.stdin.len()
    }

    pub fn set_env(&mut self, name: &str, value: &str) {
        self.env.insert(name.to_owned(), value.to_owned());
        self.env_ptrs.remove(name);
    }

    #[must_use]
    pub fn env(&self, name: &str) -> Option<&str> {
        self.env.get(name).map(String::as_str)
    }

    fn alloc_fd(&mut self, fd: GuestFd) -> i32 {
        for (index, slot) in self.fds.iter_mut().enumerate() {
            if slot.is_none() {
                *slot = Some(fd);
                return index as i32;
            }
        }
        self.fds.push(Some(fd));
        (self.fds.len() - 1) as i32
    }

    fn get_fd(&self, fd: i32) -> Option<&GuestFd> {
        usize::try_from(fd)
            .ok()
            .and_then(|i| self.fds.get(i))
            .and_then(Option::as_ref)
    }

    fn get_fd_mut(&mut self, fd: i32) -> Option<&mut GuestFd> {
        usize::try_from(fd)
            .ok()
            .and_then(move |i| self.fds.get_mut(i))
            .and_then(Option::as_mut)
    }

    /// Normalise a guest path to components under the root, applying
    /// the documented Android-prefix / absolute / relative rule.
    /// `base` is the starting components for relative paths (cwd, or a
    /// dirfd's directory). Escaping the root is `EACCES`.
    fn normalise(
        guest_path: &Path,
        base: &[std::ffi::OsString],
    ) -> Result<Vec<std::ffi::OsString>, i32> {
        let raw: Vec<std::ffi::OsString> = guest_path
            .components()
            .filter_map(|component| match component {
                Component::Normal(part) => Some(part.to_owned()),
                Component::ParentDir => Some(std::ffi::OsString::from("..")),
                Component::CurDir => Some(std::ffi::OsString::from(".")),
                Component::RootDir | Component::Prefix(_) => None,
            })
            .collect();
        let text: Vec<String> = raw
            .iter()
            .map(|part| part.to_string_lossy().into_owned())
            .collect();
        let mut components: Vec<std::ffi::OsString> = Vec::new();
        let mut rest: &[std::ffi::OsString] = &raw;
        if guest_path.is_absolute() {
            // Strip known Android app prefixes (see module docs).
            let strip = match text
                .iter()
                .map(String::as_str)
                .collect::<Vec<_>>()
                .as_slice()
            {
                ["data", "data", _, ..] => 3,
                ["data", "user" | "user_de", _, _, ..] => 4,
                ["storage", "emulated", _, "Android", "data", _, ..] => 6,
                ["sdcard", "Android", "data", _, ..]
                | ["mnt", "sdcard", "Android", "data", _, ..] => {
                    if text[0] == "mnt" {
                        5
                    } else {
                        4
                    }
                }
                ["data", "local", "tmp", ..] => {
                    components.push(std::ffi::OsString::from("tmp"));
                    3
                }
                _ => 0,
            };
            rest = &raw[strip.min(raw.len())..];
        } else {
            components.extend(base.iter().cloned());
        }
        for part in rest {
            match part.to_string_lossy().as_ref() {
                "." => {}
                ".." => {
                    if components.pop().is_none() {
                        return Err(EACCES);
                    }
                }
                _ => components.push(part.clone()),
            }
        }
        Ok(components)
    }

    /// Resolve a guest path to a host path under the root, rejecting
    /// symlink escapes. `base` overrides the cwd for relative paths
    /// (openat dirfd).
    fn resolve(
        &mut self,
        guest_path: &Path,
        base: Option<Vec<std::ffi::OsString>>,
    ) -> Result<PathBuf, i32> {
        let root = self.ensure_root()?;
        let base = base.unwrap_or_else(|| self.cwd.clone());
        let components = Self::normalise(guest_path, &base)?;
        let mut candidate = root.clone();
        candidate.extend(&components);
        // Symlink escape check on the longest existing ancestor.
        let canonical_root = root.canonicalize().unwrap_or(root);
        let mut ancestor: &Path = &candidate;
        loop {
            match ancestor.canonicalize() {
                Ok(real) => {
                    if !real.starts_with(&canonical_root) {
                        return Err(EACCES);
                    }
                    break;
                }
                Err(_) => match ancestor.parent() {
                    Some(parent) if parent != ancestor => ancestor = parent,
                    _ => break,
                },
            }
        }
        Ok(candidate)
    }

    /// Components of a host path relative to the root (for dirfd).
    fn relative_components(&mut self, host_path: &Path) -> Vec<std::ffi::OsString> {
        let Ok(root) = self.ensure_root() else {
            return Vec::new();
        };
        host_path
            .strip_prefix(&root)
            .map(|relative| {
                relative
                    .components()
                    .filter_map(|c| match c {
                        Component::Normal(part) => Some(part.to_owned()),
                        _ => None,
                    })
                    .collect()
            })
            .unwrap_or_default()
    }
}

/// Outcome of dispatching one bridge `SVC`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum DispatchOutcome {
    Continue,
    Exited(i32),
    Error { name: String, message: String },
}

/// Cooperative job (guest "thread") state. See module docs for the
/// single-threaded cooperative model and its limits.
#[derive(Debug, Clone, PartialEq, Eq)]
enum JobState {
    Queued,
    Running,
    Done(u64),
    Joined,
    DetachedQueued,
    DetachedDone,
}

#[derive(Debug)]
struct GuestJob {
    id: u64,
    start: u64,
    arg: u64,
    state: JobState,
    specific: HashMap<u64, u64>,
}

#[derive(Debug, Clone)]
enum DlHandle {
    Global,
    System,
    Guest(usize),
}

/// Bridge state for cooperative threading, `dlopen`, `rand`, signal
/// handler registry and other libc globals. Fields are private;
/// handlers reach it through [`HostContext::state`].
#[derive(Debug)]
pub struct BridgeState {
    jobs: Vec<GuestJob>,
    next_thread_id: u64,
    current_thread: u64,
    thread_exit: Option<u64>,
    process_exit: Option<i32>,
    draining: bool,
    next_key: u64,
    key_destructors: HashMap<u64, u64>,
    main_specific: HashMap<u64, u64>,
    guest_libraries: Vec<(String, Vec<(String, u64)>)>,
    dl_handles: Vec<DlHandle>,
    dl_error: Option<String>,
    dl_error_buffer: u64,
    stub_by_name: HashMap<String, u64>,
    rand_state: u64,
    signal_handlers: HashMap<i32, u64>,
}

impl Default for BridgeState {
    fn default() -> Self {
        Self {
            jobs: Vec::new(),
            next_thread_id: MAIN_THREAD_ID + 1,
            current_thread: MAIN_THREAD_ID,
            thread_exit: None,
            process_exit: None,
            draining: false,
            next_key: 1,
            key_destructors: HashMap::new(),
            main_specific: HashMap::new(),
            guest_libraries: Vec::new(),
            dl_handles: Vec::new(),
            dl_error: None,
            dl_error_buffer: 0,
            stub_by_name: HashMap::new(),
            // ANSI C example LCG seed; `srand` reseeds. Not cryptographic.
            rand_state: 1,
            signal_handlers: HashMap::new(),
        }
    }
}

impl BridgeState {
    /// Id of the job currently executing (main = [`MAIN_THREAD_ID`]).
    #[must_use]
    pub fn current_thread(&self) -> u64 {
        self.current_thread
    }

    /// Jobs created but not yet run to completion.
    #[must_use]
    pub fn pending_jobs(&self) -> usize {
        self.jobs
            .iter()
            .filter(|job| {
                matches!(
                    job.state,
                    JobState::Queued | JobState::DetachedQueued | JobState::Running
                )
            })
            .count()
    }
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
    files: GuestFiles,
    state: BridgeState,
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
            files: GuestFiles::new(),
            state: BridgeState::default(),
            monotonic_start: Instant::now(),
        }
    }

    /// Bridge pre-loaded with the implemented Bionic subset:
    /// `malloc/calloc/realloc/free`, `memcpy/memmove/memset/memcmp`,
    /// `strlen/strcmp/strcpy/strncpy/strdup`,
    /// `__android_log_print/__android_log_write`, `abort/exit/_exit`,
    /// `clock_gettime`, `getpid/gettid`, `sched_yield`, `pthread_self`,
    /// `__tls_get_addr` (general-dynamic TLS via the guest DTV),
    /// file I/O (`open/openat/close/read/write/lseek/pread/pwrite/
    /// access/unlink/mkdir/rmdir/rename/stat/fstat/lstat/ftruncate/
    /// fsync/dup/dup2`, plus `64` aliases) sandboxed under the guest
    /// root, `__errno`, `getenv/setenv/unsetenv`, `getcwd/chdir` and
    /// `sysconf`, cooperative `pthread_*` (module docs), `dlopen/dlsym`
    /// over loaded libraries + stubs, and common libc (`snprintf`,
    /// `strtol`, `rand`, `qsort`, ctype, string search...). `pipe` is
    /// deliberately not registered.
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
            ("__tls_get_addr", builtin_tls_get_addr),
            ("__errno", builtin_errno),
            ("open", builtin_open),
            ("open64", builtin_open),
            ("openat", builtin_openat),
            ("openat64", builtin_openat),
            ("close", builtin_close),
            ("read", builtin_read),
            ("write", builtin_write),
            ("lseek", builtin_lseek),
            ("lseek64", builtin_lseek),
            ("pread", builtin_pread),
            ("pread64", builtin_pread),
            ("pwrite", builtin_pwrite),
            ("pwrite64", builtin_pwrite),
            ("access", builtin_access),
            ("faccessat", builtin_faccessat),
            ("unlink", builtin_unlink),
            ("mkdir", builtin_mkdir),
            ("rmdir", builtin_rmdir),
            ("rename", builtin_rename),
            ("stat", builtin_stat),
            ("stat64", builtin_stat),
            ("lstat", builtin_lstat),
            ("lstat64", builtin_lstat),
            ("fstat", builtin_fstat),
            ("fstat64", builtin_fstat),
            ("ftruncate", builtin_ftruncate),
            ("ftruncate64", builtin_ftruncate),
            ("fsync", builtin_fsync),
            ("fdatasync", builtin_fsync),
            ("dup", builtin_dup),
            ("dup2", builtin_dup2),
            ("getenv", builtin_getenv),
            ("setenv", builtin_setenv),
            ("unsetenv", builtin_unsetenv),
            ("getcwd", builtin_getcwd),
            ("chdir", builtin_chdir),
            ("sysconf", builtin_sysconf),
            ("getpagesize", builtin_getpagesize),
            // Cooperative pthread (see module docs for the model).
            ("pthread_create", builtin_pthread_create),
            ("pthread_join", builtin_pthread_join),
            ("pthread_detach", builtin_pthread_detach),
            ("pthread_exit", builtin_pthread_exit),
            ("pthread_equal", builtin_pthread_equal),
            ("pthread_mutex_init", builtin_pthread_mutex_init),
            ("pthread_mutex_lock", builtin_pthread_mutex_lock),
            ("pthread_mutex_trylock", builtin_pthread_mutex_trylock),
            ("pthread_mutex_unlock", builtin_pthread_mutex_unlock),
            ("pthread_mutex_destroy", builtin_pthread_mutex_destroy),
            ("pthread_cond_init", builtin_pthread_cond_init),
            ("pthread_cond_wait", builtin_pthread_cond_wait),
            ("pthread_cond_signal", builtin_pthread_cond_signal),
            ("pthread_cond_broadcast", builtin_pthread_cond_broadcast),
            ("pthread_cond_destroy", builtin_pthread_cond_destroy),
            ("pthread_key_create", builtin_pthread_key_create),
            ("pthread_key_delete", builtin_pthread_key_delete),
            ("pthread_setspecific", builtin_pthread_setspecific),
            ("pthread_getspecific", builtin_pthread_getspecific),
            ("pthread_once", builtin_pthread_once),
            ("pthread_attr_init", builtin_pthread_attr_noop),
            ("pthread_attr_destroy", builtin_pthread_attr_noop),
            ("pthread_attr_setdetachstate", builtin_pthread_attr_noop),
            ("pthread_attr_setstacksize", builtin_pthread_attr_noop),
            ("pthread_attr_setguardsize", builtin_pthread_attr_noop),
            (
                "pthread_attr_getdetachstate",
                builtin_pthread_attr_getdetachstate,
            ),
            ("pthread_kill", builtin_pthread_kill),
            ("pthread_cancel", builtin_pthread_cancel),
            // dlopen over already-loaded libraries + bridge stubs.
            ("dlopen", builtin_dlopen),
            ("dlsym", builtin_dlsym),
            ("dlclose", builtin_dlclose),
            ("dlerror", builtin_dlerror),
            // More libc.
            ("snprintf", builtin_snprintf),
            ("vsnprintf", builtin_vsnprintf),
            ("sprintf", builtin_sprintf),
            ("vsprintf", builtin_vsprintf),
            ("printf", builtin_printf),
            ("vprintf", builtin_vprintf),
            ("fprintf", builtin_fprintf),
            ("atoi", builtin_atoi),
            ("atol", builtin_atol),
            ("atoll", builtin_atol),
            ("strtol", builtin_strtol),
            ("strtoll", builtin_strtol),
            ("strtoul", builtin_strtoul),
            ("strtoull", builtin_strtoul),
            ("strtod", builtin_strtod),
            ("strtof", builtin_strtod),
            ("rand", builtin_rand),
            ("srand", builtin_srand),
            ("qsort", builtin_qsort),
            ("bsearch", builtin_bsearch),
            ("abs", builtin_abs),
            ("labs", builtin_labs),
            ("llabs", builtin_labs),
            ("div", builtin_div),
            ("ldiv", builtin_ldiv),
            ("mblen", builtin_mblen),
            ("isalpha", builtin_isalpha),
            ("isdigit", builtin_isdigit),
            ("isalnum", builtin_isalnum),
            ("isspace", builtin_isspace),
            ("isupper", builtin_isupper),
            ("islower", builtin_islower),
            ("isprint", builtin_isprint),
            ("ispunct", builtin_ispunct),
            ("isxdigit", builtin_isxdigit),
            ("iscntrl", builtin_iscntrl),
            ("isgraph", builtin_isgraph),
            ("isblank", builtin_isblank),
            ("tolower", builtin_tolower),
            ("toupper", builtin_toupper),
            ("strchr", builtin_strchr),
            ("strrchr", builtin_strrchr),
            ("strstr", builtin_strstr),
            ("strcat", builtin_strcat),
            ("strncat", builtin_strncat),
            ("strncmp", builtin_strncmp),
            ("strcasecmp", builtin_strcasecmp),
            ("strncasecmp", builtin_strncasecmp),
            ("memchr", builtin_memchr),
            ("strerror_r", builtin_strerror_r),
            ("strerror", builtin_strerror),
            ("perror", builtin_perror),
            ("signal", builtin_signal),
            ("sigaction", builtin_sigaction),
            ("raise", builtin_raise),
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
        self.state
            .stub_by_name
            .insert(name.to_owned(), stub_address(index));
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

    /// Guest file/environment state (fd table, captured stdio, env).
    #[must_use]
    pub fn files(&self) -> &GuestFiles {
        &self.files
    }

    pub fn files_mut(&mut self) -> &mut GuestFiles {
        &mut self.files
    }

    /// Fix the sandbox root for guest file I/O (created if missing).
    /// Without this, a per-process temp directory is used on first use.
    pub fn set_files_root(&mut self, root: impl Into<PathBuf>) -> HostResult<()> {
        self.files.set_root(root)
    }

    /// Bytes the guest wrote to fd 1.
    #[must_use]
    pub fn stdout(&self) -> &[u8] {
        self.files.stdout()
    }

    /// Bytes the guest wrote to fd 2.
    #[must_use]
    pub fn stderr(&self) -> &[u8] {
        self.files.stderr()
    }

    /// Queue bytes for guest reads on fd 0.
    pub fn push_stdin(&mut self, bytes: &[u8]) {
        self.files.push_stdin(bytes);
    }

    /// Cooperative-threading / dlopen state (diagnostics).
    #[must_use]
    pub fn state(&self) -> &BridgeState {
        &self.state
    }

    /// Tell `dlopen`/`dlsym` about an already-loaded guest library:
    /// its name (or `DT_SONAME`) and defined symbols with guest
    /// addresses. The bridge cannot see the process's library list by
    /// itself, so the loader side registers each library here;
    /// unregistered guest libraries are honestly reported by
    /// `dlerror` as not loaded instead of being fabricated.
    pub fn register_guest_library(&mut self, name: &str, symbols: Vec<(String, u64)>) {
        self.state.guest_libraries.push((name.to_owned(), symbols));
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
        // errno cell page right after the stub page.
        memory
            .map(ERRNO_ADDRESS, 4096, Permissions::RW)
            .map_err(GuestError::Memory)?;
        Ok(())
    }

    /// Run the handler selected by `x16`. The caller has already
    /// verified the `SVC` immediate is [`HOST_SVC_IMM`].
    pub(crate) fn dispatch(&mut self, cpu: &mut Cpu, memory: &mut Memory) -> DispatchOutcome {
        let Self {
            functions,
            heap,
            log,
            files,
            state,
            monotonic_start,
            ..
        } = self;
        let mut parts = BridgeParts {
            heap,
            log,
            files,
            state,
            monotonic_start: *monotonic_start,
        };
        dispatch_inner(functions, &mut parts, cpu, memory)
    }
}

/// Mutable bridge parts shared by dispatch and nested guest calls.
struct BridgeParts<'a> {
    heap: &'a mut GuestHeap,
    log: &'a mut LogBuffer,
    files: &'a mut GuestFiles,
    state: &'a mut BridgeState,
    monotonic_start: Instant,
}

fn dispatch_inner(
    functions: &mut Vec<HostFunction>,
    parts: &mut BridgeParts<'_>,
    cpu: &mut Cpu,
    memory: &mut Memory,
) -> DispatchOutcome {
    let index = cpu.x[16] as usize;
    let Some(function) = functions.get_mut(index) else {
        return DispatchOutcome::Error {
            name: format!("<bridge index {index}>"),
            message: "no host function registered at this stub index".into(),
        };
    };
    let name = function.name.clone();
    // Take the handler out so it may re-enter guest code (which may
    // dispatch other bridge functions) without aliasing `functions`.
    let mut handler = std::mem::replace(
        &mut function.handler,
        Box::new(|_| {
            Err(HostError::new(
                "host function re-entered while already running",
            ))
        }),
    );
    let monotonic_start = parts.monotonic_start;
    let mut guest_call = |address: u64, args: [u64; 8], call: CallParts<'_>| {
        run_guest(functions, monotonic_start, address, args, call)
    };
    let mut exit_code = None;
    let result = {
        let mut context = HostContext {
            cpu,
            memory,
            heap: parts.heap,
            log: parts.log,
            files: parts.files,
            state: parts.state,
            monotonic_start,
            exit_code: &mut exit_code,
            guest_call: &mut guest_call,
        };
        let result = handler(&mut context);
        if let Ok(value) = &result {
            context.cpu.x[0] = value.x0;
            if let Some(x1) = value.x1 {
                context.cpu.x[1] = x1;
            }
        }
        result
    };
    if let Some(function) = functions.get_mut(index) {
        function.handler = handler;
    }
    if let Some(code) = parts.state.process_exit.take() {
        return DispatchOutcome::Exited(code);
    }
    match result {
        Ok(_) => match exit_code {
            Some(code) => DispatchOutcome::Exited(code),
            None => DispatchOutcome::Continue,
        },
        Err(error) => DispatchOutcome::Error {
            name,
            message: error.message,
        },
    }
}

/// Execute guest code from inside a host handler. See
/// [`HostContext::call_guest`] for the contract.
fn run_guest(
    functions: &mut Vec<HostFunction>,
    monotonic_start: Instant,
    address: u64,
    args: [u64; 8],
    parts: CallParts<'_>,
) -> HostResult<u64> {
    const NESTED_STACK_SIZE: usize = 256 * 1024;
    const NESTED_INSTRUCTION_LIMIT: u64 = 200_000_000;
    if address == 0 {
        return Err(HostError::new("nested guest call to null address"));
    }
    let CallParts {
        cpu,
        memory,
        heap,
        log,
        files,
        state,
    } = parts;
    let Some(stack) = heap.alloc(NESTED_STACK_SIZE) else {
        return Err(HostError::new(
            "guest heap exhausted allocating nested-call stack",
        ));
    };
    let saved_cpu = cpu.clone();
    cpu.x[..8].copy_from_slice(&args);
    cpu.x[30] = HALT_ADDRESS;
    cpu.sp = (stack + NESTED_STACK_SIZE as u64) & !0xf;
    cpu.pc = address;
    cpu.halted = false;
    let mut interpreter = Interpreter {
        cpu: cpu.clone(),
        memory: std::mem::take(memory),
    };
    let mut remaining = NESTED_INSTRUCTION_LIMIT;
    let outcome = loop {
        let run = interpreter.run(remaining.min(1_000_000));
        remaining = remaining.saturating_sub(run.instructions);
        match run.outcome {
            StepOutcome::Halted => break Ok(interpreter.cpu.x[0]),
            StepOutcome::TrapSvc { imm, .. } if imm == HOST_SVC_IMM => {
                let mut bridge_parts = BridgeParts {
                    heap: &mut *heap,
                    log: &mut *log,
                    files: &mut *files,
                    state: &mut *state,
                    monotonic_start,
                };
                match dispatch_inner(
                    functions,
                    &mut bridge_parts,
                    &mut interpreter.cpu,
                    &mut interpreter.memory,
                ) {
                    DispatchOutcome::Continue => {}
                    DispatchOutcome::Exited(code) => {
                        state.process_exit = Some(code);
                        break Err(HostError::new(format!(
                            "guest exit({code}) during nested guest call"
                        )));
                    }
                    DispatchOutcome::Error { name, message } => {
                        break Err(HostError::new(format!("{name}: {message}")));
                    }
                }
            }
            StepOutcome::TrapSvc { imm, pc } => {
                break Err(HostError::new(format!(
                    "foreign SVC #{imm} at {pc:#x} inside nested guest call \
                     (no user SVC callback at this depth)"
                )));
            }
            StepOutcome::Breakpoint { imm, pc } => {
                break Err(HostError::new(format!(
                    "BRK #{imm} at {pc:#x} inside nested guest call"
                )));
            }
            StepOutcome::Unsupported { pc, encoding } => {
                break Err(HostError::new(format!(
                    "unsupported instruction {encoding:#010x} at {pc:#x} \
                     inside nested guest call"
                )));
            }
            StepOutcome::MemoryFault(error) => break Err(HostError::from(error)),
            StepOutcome::Executed => {
                if remaining == 0 {
                    break Err(HostError::new(
                        "nested guest call exceeded instruction limit",
                    ));
                }
            }
        }
    };
    *memory = interpreter.memory;
    *cpu = saved_cpu;
    heap.free(stack);
    // `pthread_exit` in the nested job: its retval wins over x0.
    if let Some(retval) = state.thread_exit.take() {
        return Ok(retval);
    }
    outcome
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
        _ => return context.fail(EINVAL),
    };
    let timespec = context.arg(1);
    if timespec == 0 {
        return context.fail(EINVAL);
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
fn builtin_gettid(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    Ok(context.state.current_thread.into())
}

/// Cooperative yield point: runs every queued job to completion (in
/// creation order) before returning. See module docs.
fn builtin_sched_yield(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    drain_queue(context)?;
    std::thread::yield_now();
    Ok(0i64.into())
}

#[allow(clippy::unnecessary_wraps)] // uniform handler signature
fn builtin_pthread_self(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    Ok(context.state.current_thread.into())
}

/// `__tls_get_addr({module, offset})`: the general-dynamic TLS model.
/// The argument points at a two-word descriptor the loader filled with
/// `R_AARCH64_TLS_DTPMOD64` / `R_AARCH64_TLS_DTPREL64`. The DTV pointer
/// lives in the first TCB word at `TPIDR_EL0`; `DTV[0]` is the module
/// count and `DTV[module]` the base of that module's TLS block for the
/// current (only) thread. Layout is set up by the guest loader; an
/// out-of-range module or unallocated block is an explicit host error,
/// never a fabricated address.
fn builtin_tls_get_addr(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let descriptor = context.arg(0);
    if descriptor == 0 {
        return Err(HostError::new("__tls_get_addr called with null descriptor"));
    }
    let module = context.memory.read_int(descriptor, 8)?;
    let offset = context.memory.read_int(descriptor + 8, 8)? as i64;
    let tpidr = context.cpu.tpidr_el0;
    if tpidr == 0 {
        return Err(HostError::new(
            "__tls_get_addr before TLS setup (TPIDR_EL0 is null)",
        ));
    }
    let dtv = context.memory.read_int(tpidr, 8)?;
    if dtv == 0 {
        return Err(HostError::new("__tls_get_addr with null DTV in TCB"));
    }
    let count = context.memory.read_int(dtv, 8)?;
    if module == 0 || module > count {
        return Err(HostError::new(format!(
            "__tls_get_addr module {module} out of range (DTV holds {count})"
        )));
    }
    let block = context.memory.read_int(dtv + module * 8, 8)?;
    if block == 0 {
        return Err(HostError::new(format!(
            "__tls_get_addr module {module} has no TLS block allocated"
        )));
    }
    Ok(block.wrapping_add(offset as u64).into())
}

// ---------------------------------------------------------------------------
// File I/O + environment builtins. All paths are sandboxed under the
// guest root (see module docs); failures set errno and return -1.
// ---------------------------------------------------------------------------

#[allow(clippy::unnecessary_wraps)] // uniform handler signature
fn builtin_errno(_context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    Ok(ERRNO_ADDRESS.into())
}

/// Read a guest path argument as a host `PathBuf` (bytes preserved).
fn guest_path(context: &HostContext<'_>, address: u64) -> Result<PathBuf, i32> {
    let bytes = context.read_cstring(address).map_err(|_| EINVAL)?;
    if bytes.is_empty() {
        return Err(ENOENT);
    }
    Ok(PathBuf::from(std::ffi::OsStr::from_bytes(&bytes)))
}

fn resolve_arg(
    context: &mut HostContext<'_>,
    address: u64,
    base: Option<Vec<std::ffi::OsString>>,
) -> Result<PathBuf, i32> {
    let guest = guest_path(context, address)?;
    context.files.resolve(&guest, base)
}

/// Base components for `openat`-style dirfd: `None` = cwd (AT_FDCWD),
/// `Some` = the directory behind the fd.
fn dirfd_base(
    context: &mut HostContext<'_>,
    dirfd: i32,
) -> Result<Option<Vec<std::ffi::OsString>>, i32> {
    const AT_FDCWD: i32 = -100;
    if dirfd == AT_FDCWD {
        return Ok(None);
    }
    let path = match context.files.get_fd(dirfd) {
        Some(GuestFd::File { path, .. }) => path.clone(),
        Some(_) => return Err(ENOTDIR),
        None => return Err(EBADF),
    };
    Ok(Some(context.files.relative_components(&path)))
}

fn open_common(
    context: &mut HostContext<'_>,
    base: Option<Vec<std::ffi::OsString>>,
    path_address: u64,
    flags: i32,
    mode: u32,
) -> HostResult<HostReturn> {
    const O_ACCMODE: i32 = 0o3;
    const O_CREAT: i32 = 0o100;
    const O_EXCL: i32 = 0o200;
    const O_TRUNC: i32 = 0o1000;
    const O_APPEND: i32 = 0o2000;
    const O_DIRECTORY: i32 = 0o200_000;
    let access = flags & O_ACCMODE;
    if access == 3 {
        return context.fail(EINVAL);
    }
    let host_path = match resolve_arg(context, path_address, base) {
        Ok(path) => path,
        Err(errno) => return context.fail(errno),
    };
    if let Ok(metadata) = fs::metadata(&host_path) {
        if metadata.is_dir() {
            if access != 0 || flags & (O_TRUNC | O_APPEND) != 0 {
                return context.fail(EISDIR);
            }
        } else if flags & O_DIRECTORY != 0 {
            return context.fail(ENOTDIR);
        }
    }
    let mut options = fs::OpenOptions::new();
    options
        .read(access == 0 || access == 2)
        .write(access == 1 || access == 2)
        .append(flags & O_APPEND != 0)
        .truncate(flags & O_TRUNC != 0 && access != 0)
        .mode(mode & 0o777);
    if flags & O_CREAT != 0 {
        if flags & O_EXCL != 0 {
            options.create_new(true);
        } else {
            options.create(true);
        }
    }
    match options.open(&host_path) {
        Ok(file) => {
            let fd = context.files.alloc_fd(GuestFd::File {
                file,
                path: host_path,
            });
            Ok(HostReturn::from(i64::from(fd)))
        }
        Err(error) => context.fail_io(&error),
    }
}

fn builtin_open(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    open_common(
        context,
        None,
        context.arg(0),
        context.arg(1) as i32,
        context.arg(2) as u32,
    )
}

fn builtin_openat(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let base = match dirfd_base(context, context.arg(0) as i32) {
        Ok(base) => base,
        Err(errno) => return context.fail(errno),
    };
    open_common(
        context,
        base,
        context.arg(1),
        context.arg(2) as i32,
        context.arg(3) as u32,
    )
}

fn builtin_close(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let fd = context.arg(0) as i32;
    let slot = usize::try_from(fd)
        .ok()
        .and_then(|i| context.files.fds.get_mut(i));
    match slot {
        Some(slot) if slot.is_some() => {
            *slot = None;
            Ok(0i64.into())
        }
        _ => context.fail(EBADF),
    }
}

fn builtin_read(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let fd = context.arg(0) as i32;
    let buffer = context.arg(1);
    let count = usize::try_from(context.arg(2)).unwrap_or(usize::MAX);
    match context.files.get_fd_mut(fd) {
        None | Some(GuestFd::Stdout | GuestFd::Stderr) => context.fail(EBADF),
        Some(GuestFd::Stdin) => {
            let take = count.min(context.files.stdin.len());
            let bytes: Vec<u8> = context.files.stdin.drain(..take).collect();
            context.write_bytes(buffer, &bytes)?;
            Ok(take.into())
        }
        Some(GuestFd::File { file, .. }) => {
            // Cloned handle shares the file offset (dup semantics) and
            // frees the context borrow for guest-memory writes.
            let mut file = match file.try_clone() {
                Ok(file) => file,
                Err(error) => return context.fail_io(&error),
            };
            let mut done = 0usize;
            let mut chunk = vec![0u8; COPY_CHUNK];
            while done < count {
                let want = (count - done).min(COPY_CHUNK);
                match file.read(&mut chunk[..want]) {
                    Ok(0) => break,
                    Ok(read) => {
                        context.write_bytes(buffer + done as u64, &chunk[..read])?;
                        done += read;
                        if read < want {
                            break;
                        }
                    }
                    Err(error) if done == 0 => return context.fail_io(&error),
                    Err(_) => break,
                }
            }
            Ok(done.into())
        }
    }
}

fn builtin_write(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let fd = context.arg(0) as i32;
    let buffer = context.arg(1);
    let count = usize::try_from(context.arg(2)).unwrap_or(usize::MAX);
    // Validate the descriptor before touching guest memory.
    match context.files.get_fd(fd) {
        None | Some(GuestFd::Stdin) => return context.fail(EBADF),
        Some(_) => {}
    }
    let mut done = 0usize;
    while done < count {
        let step = (count - done).min(COPY_CHUNK);
        let bytes = context.read_bytes(buffer + done as u64, step)?;
        let written = match context.files.get_fd_mut(fd) {
            Some(GuestFd::Stdout) => {
                context.files.stdout.extend_from_slice(&bytes);
                bytes.len()
            }
            Some(GuestFd::Stderr) => {
                context.files.stderr.extend_from_slice(&bytes);
                bytes.len()
            }
            Some(GuestFd::File { file, .. }) => match file.write(&bytes) {
                Ok(written) => written,
                Err(error) if done == 0 => return context.fail_io(&error),
                Err(_) => break,
            },
            _ => return context.fail(EBADF),
        };
        done += written;
        if written < step {
            break;
        }
    }
    Ok(done.into())
}

fn builtin_lseek(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let fd = context.arg(0) as i32;
    let offset = context.arg(1) as i64;
    let whence = context.arg(2) as i32;
    let position = match whence {
        0 => SeekFrom::Start(u64::try_from(offset).map_err(|_| ()).unwrap_or(u64::MAX)),
        1 => SeekFrom::Current(offset),
        2 => SeekFrom::End(offset),
        _ => return context.fail(EINVAL),
    };
    if whence == 0 && offset < 0 {
        return context.fail(EINVAL);
    }
    match context.files.get_fd_mut(fd) {
        None => context.fail(EBADF),
        Some(GuestFd::File { file, .. }) => match file.seek(position) {
            Ok(at) => Ok(HostReturn::from(at as i64)),
            Err(error) => context.fail_io(&error),
        },
        Some(_) => context.fail(ESPIPE),
    }
}

fn builtin_pread(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let fd = context.arg(0) as i32;
    let buffer = context.arg(1);
    let count = usize::try_from(context.arg(2)).unwrap_or(usize::MAX);
    let offset = context.arg(3);
    match context.files.get_fd(fd) {
        None => context.fail(EBADF),
        Some(GuestFd::File { file, .. }) => {
            let file = match file.try_clone() {
                Ok(file) => file,
                Err(error) => return context.fail_io(&error),
            };
            let mut done = 0usize;
            let mut chunk = vec![0u8; COPY_CHUNK];
            while done < count {
                let want = (count - done).min(COPY_CHUNK);
                match file.read_at(&mut chunk[..want], offset + done as u64) {
                    Ok(0) => break,
                    Ok(read) => {
                        context.write_bytes(buffer + done as u64, &chunk[..read])?;
                        done += read;
                        if read < want {
                            break;
                        }
                    }
                    Err(error) if done == 0 => return context.fail_io(&error),
                    Err(_) => break,
                }
            }
            Ok(done.into())
        }
        Some(_) => context.fail(ESPIPE),
    }
}

fn builtin_pwrite(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let fd = context.arg(0) as i32;
    let buffer = context.arg(1);
    let count = usize::try_from(context.arg(2)).unwrap_or(usize::MAX);
    let offset = context.arg(3);
    if !matches!(context.files.get_fd(fd), Some(GuestFd::File { .. })) {
        return context.fail(if context.files.get_fd(fd).is_none() {
            EBADF
        } else {
            ESPIPE
        });
    }
    let mut done = 0usize;
    while done < count {
        let step = (count - done).min(COPY_CHUNK);
        let bytes = context.read_bytes(buffer + done as u64, step)?;
        let Some(GuestFd::File { file, .. }) = context.files.get_fd(fd) else {
            return context.fail(EBADF);
        };
        match file.write_at(&bytes, offset + done as u64) {
            Ok(written) => {
                done += written;
                if written < step {
                    break;
                }
            }
            Err(error) if done == 0 => return context.fail_io(&error),
            Err(_) => break,
        }
    }
    Ok(done.into())
}

fn access_common(
    context: &mut HostContext<'_>,
    base: Option<Vec<std::ffi::OsString>>,
    path_address: u64,
    mode: i32,
) -> HostResult<HostReturn> {
    const F_OK: i32 = 0;
    const X_OK: i32 = 1;
    const W_OK: i32 = 2;
    const R_OK: i32 = 4;
    if mode != F_OK && mode & !(R_OK | W_OK | X_OK) != 0 {
        return context.fail(EINVAL);
    }
    let host_path = match resolve_arg(context, path_address, base) {
        Ok(path) => path,
        Err(errno) => return context.fail(errno),
    };
    match fs::metadata(&host_path) {
        Ok(metadata) => {
            let permissions = metadata.permissions();
            if mode & W_OK != 0 && permissions.readonly() {
                return context.fail(EACCES);
            }
            if mode & X_OK != 0 && !metadata.is_dir() && permissions.mode() & 0o111 == 0 {
                return context.fail(EACCES);
            }
            Ok(0i64.into())
        }
        Err(error) => context.fail_io(&error),
    }
}

fn builtin_access(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    access_common(context, None, context.arg(0), context.arg(1) as i32)
}

fn builtin_faccessat(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let base = match dirfd_base(context, context.arg(0) as i32) {
        Ok(base) => base,
        Err(errno) => return context.fail(errno),
    };
    access_common(context, base, context.arg(1), context.arg(2) as i32)
}

fn builtin_unlink(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let host_path = match resolve_arg(context, context.arg(0), None) {
        Ok(path) => path,
        Err(errno) => return context.fail(errno),
    };
    if fs::metadata(&host_path).is_ok_and(|m| m.is_dir()) {
        return context.fail(EISDIR);
    }
    match fs::remove_file(&host_path) {
        Ok(()) => Ok(0i64.into()),
        Err(error) => context.fail_io(&error),
    }
}

fn builtin_mkdir(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let host_path = match resolve_arg(context, context.arg(0), None) {
        Ok(path) => path,
        Err(errno) => return context.fail(errno),
    };
    match fs::create_dir(&host_path) {
        Ok(()) => Ok(0i64.into()),
        Err(error) => context.fail_io(&error),
    }
}

fn builtin_rmdir(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let host_path = match resolve_arg(context, context.arg(0), None) {
        Ok(path) => path,
        Err(errno) => return context.fail(errno),
    };
    match fs::remove_dir(&host_path) {
        Ok(()) => Ok(0i64.into()),
        Err(error) => context.fail_io(&error),
    }
}

fn builtin_rename(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let from = match resolve_arg(context, context.arg(0), None) {
        Ok(path) => path,
        Err(errno) => return context.fail(errno),
    };
    let to = match resolve_arg(context, context.arg(1), None) {
        Ok(path) => path,
        Err(errno) => return context.fail(errno),
    };
    match fs::rename(&from, &to) {
        Ok(()) => Ok(0i64.into()),
        Err(error) => context.fail_io(&error),
    }
}

/// Write an AArch64 (asm-generic/Bionic) `struct stat`, 128 bytes:
/// `st_dev`@0, `st_ino`@8, `st_mode`@16, `st_nlink`@20, `st_uid`@24,
/// `st_gid`@28, `st_rdev`@32, pad@40, `st_size`@48, `st_blksize`@56,
/// pad@60, `st_blocks`@64, `st_atime`@72/`_nsec`@80, `st_mtime`@88/
/// `_nsec`@96, `st_ctime`@104/`_nsec`@112, unused@120.
fn write_stat(
    context: &mut HostContext<'_>,
    address: u64,
    metadata: Option<&fs::Metadata>,
) -> HostResult<()> {
    context.write_bytes(address, &[0u8; 128])?;
    let put = |context: &mut HostContext<'_>, offset: u64, size: u32, value: u64| {
        context
            .memory
            .write_int(address + offset, size, value)
            .map_err(HostError::from)
    };
    if let Some(metadata) = metadata {
        put(context, 0, 8, metadata.dev())?;
        put(context, 8, 8, metadata.ino())?;
        put(context, 16, 4, u64::from(metadata.mode()))?;
        put(context, 20, 4, u64::from(metadata.nlink() as u32))?;
        put(context, 24, 4, u64::from(metadata.uid()))?;
        put(context, 28, 4, u64::from(metadata.gid()))?;
        put(context, 32, 8, metadata.rdev())?;
        put(context, 48, 8, metadata.size())?;
        put(context, 56, 4, u64::from(metadata.blksize() as u32))?;
        put(context, 64, 8, metadata.blocks())?;
        put(context, 72, 8, metadata.atime() as u64)?;
        put(context, 80, 8, metadata.atime_nsec() as u64)?;
        put(context, 88, 8, metadata.mtime() as u64)?;
        put(context, 96, 8, metadata.mtime_nsec() as u64)?;
        put(context, 104, 8, metadata.ctime() as u64)?;
        put(context, 112, 8, metadata.ctime_nsec() as u64)?;
    } else {
        // Captured stdio: character device, size 0.
        put(context, 16, 4, 0o020_620)?;
        put(context, 20, 4, 1)?;
        put(context, 56, 4, 4096)?;
    }
    Ok(())
}

fn stat_common(context: &mut HostContext<'_>, follow: bool) -> HostResult<HostReturn> {
    let host_path = match resolve_arg(context, context.arg(0), None) {
        Ok(path) => path,
        Err(errno) => return context.fail(errno),
    };
    let metadata = if follow {
        fs::metadata(&host_path)
    } else {
        fs::symlink_metadata(&host_path)
    };
    match metadata {
        Ok(metadata) => {
            write_stat(context, context.arg(1), Some(&metadata))?;
            Ok(0i64.into())
        }
        Err(error) => context.fail_io(&error),
    }
}

fn builtin_stat(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    stat_common(context, true)
}

fn builtin_lstat(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    stat_common(context, false)
}

fn builtin_fstat(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let fd = context.arg(0) as i32;
    let address = context.arg(1);
    match context.files.get_fd(fd) {
        None => context.fail(EBADF),
        Some(GuestFd::File { file, .. }) => match file.metadata() {
            Ok(metadata) => {
                write_stat(context, address, Some(&metadata))?;
                Ok(0i64.into())
            }
            Err(error) => context.fail_io(&error),
        },
        Some(_) => {
            write_stat(context, address, None)?;
            Ok(0i64.into())
        }
    }
}

fn builtin_ftruncate(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let fd = context.arg(0) as i32;
    let length = context.arg(1);
    match context.files.get_fd(fd) {
        None => context.fail(EBADF),
        Some(GuestFd::File { file, .. }) => match file.set_len(length) {
            Ok(()) => Ok(0i64.into()),
            Err(error) => context.fail_io(&error),
        },
        Some(_) => context.fail(EINVAL),
    }
}

fn builtin_fsync(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    // Documented no-op: writes already reach the host filesystem via
    // std::fs; no extra durability is claimed (see module docs).
    if context.files.get_fd(context.arg(0) as i32).is_none() {
        return context.fail(EBADF);
    }
    Ok(0i64.into())
}

fn builtin_dup(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let fd = context.arg(0) as i32;
    let cloned = match context.files.get_fd(fd) {
        None => return context.fail(EBADF),
        Some(open) => open.try_clone(),
    };
    match cloned {
        Ok(open) => Ok(HostReturn::from(i64::from(context.files.alloc_fd(open)))),
        Err(error) => context.fail_io(&error),
    }
}

fn builtin_dup2(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let old = context.arg(0) as i32;
    let new = context.arg(1) as i32;
    if new < 0 {
        return context.fail(EBADF);
    }
    if context.files.get_fd(old).is_none() {
        return context.fail(EBADF);
    }
    if old == new {
        return Ok(HostReturn::from(i64::from(new)));
    }
    let cloned = match context.files.get_fd(old).expect("checked").try_clone() {
        Ok(open) => open,
        Err(error) => return context.fail_io(&error),
    };
    let index = new as usize;
    if index >= context.files.fds.len() {
        context.files.fds.resize_with(index + 1, || None);
    }
    context.files.fds[index] = Some(cloned);
    Ok(HostReturn::from(i64::from(new)))
}

fn env_name(context: &HostContext<'_>, address: u64) -> Result<String, i32> {
    let bytes = context.read_cstring(address).map_err(|_| EINVAL)?;
    let name = String::from_utf8(bytes).map_err(|_| EINVAL)?;
    if name.is_empty() || name.contains('=') {
        return Err(EINVAL);
    }
    Ok(name)
}

fn builtin_getenv(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let Ok(name) = env_name(context, context.arg(0)) else {
        return Ok(0u64.into());
    };
    let Some(value) = context.files.env.get(&name).cloned() else {
        return Ok(0u64.into());
    };
    if let Some(pointer) = context.files.env_ptrs.get(&name) {
        return Ok((*pointer).into());
    }
    let mut bytes = value.into_bytes();
    bytes.push(0);
    let Some(address) = context.heap.alloc(bytes.len()) else {
        return Ok(0u64.into());
    };
    context.write_bytes(address, &bytes)?;
    context.files.env_ptrs.insert(name, address);
    Ok(address.into())
}

fn builtin_setenv(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let name = match env_name(context, context.arg(0)) {
        Ok(name) => name,
        Err(errno) => return context.fail(errno),
    };
    let value = context.read_cstring_lossy(context.arg(1))?;
    let overwrite = context.arg(2) != 0;
    if overwrite || !context.files.env.contains_key(&name) {
        context.files.set_env(&name, &value);
    }
    Ok(0i64.into())
}

fn builtin_unsetenv(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let name = match env_name(context, context.arg(0)) {
        Ok(name) => name,
        Err(errno) => return context.fail(errno),
    };
    context.files.env.remove(&name);
    context.files.env_ptrs.remove(&name);
    Ok(0i64.into())
}

fn guest_cwd(context: &HostContext<'_>) -> String {
    if context.files.cwd.is_empty() {
        "/".to_owned()
    } else {
        let parts: Vec<String> = context
            .files
            .cwd
            .iter()
            .map(|part| part.to_string_lossy().into_owned())
            .collect();
        format!("/{}", parts.join("/"))
    }
}

fn builtin_getcwd(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let cwd = guest_cwd(context);
    let mut buffer = context.arg(0);
    let size = usize::try_from(context.arg(1)).unwrap_or(usize::MAX);
    if buffer == 0 {
        // Bionic/glibc allocate when buf is NULL.
        let Some(address) = context.heap.alloc(cwd.len() + 1) else {
            return context.fail(ENOSPC);
        };
        buffer = address;
    } else if size < cwd.len() + 1 {
        return context.fail(ERANGE);
    }
    let mut bytes = cwd.into_bytes();
    bytes.push(0);
    context.write_bytes(buffer, &bytes)?;
    Ok(buffer.into())
}

fn builtin_chdir(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let guest = match guest_path(context, context.arg(0)) {
        Ok(path) => path,
        Err(errno) => return context.fail(errno),
    };
    let components = match GuestFiles::normalise(&guest, &context.files.cwd.clone()) {
        Ok(components) => components,
        Err(errno) => return context.fail(errno),
    };
    let host_path = match context.files.resolve(&guest, None) {
        Ok(path) => path,
        Err(errno) => return context.fail(errno),
    };
    match fs::metadata(&host_path) {
        Ok(metadata) if metadata.is_dir() => {
            context.files.cwd = components;
            Ok(0i64.into())
        }
        Ok(_) => context.fail(ENOTDIR),
        Err(error) => context.fail_io(&error),
    }
}

fn builtin_sysconf(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    // Bionic _SC_* values (they differ from glibc): _SC_CLK_TCK=2,
    // _SC_PAGESIZE=39, _SC_PAGE_SIZE=40, _SC_NPROCESSORS_CONF=96,
    // _SC_NPROCESSORS_ONLN=97.
    match context.arg(0) as i32 {
        2 => Ok(100i64.into()),
        39 | 40 => Ok(4096i64.into()),
        96 | 97 => {
            let cores = std::thread::available_parallelism().map_or(1, |n| n.get() as i64);
            Ok(cores.into())
        }
        _ => context.fail(EINVAL),
    }
}

#[allow(clippy::unnecessary_wraps)] // uniform handler signature
fn builtin_getpagesize(_context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    Ok(4096i64.into())
}

// ---------------------------------------------------------------------------
// Cooperative pthread. Model (see module docs): `pthread_create` only
// enqueues; jobs run to completion at yield points (`pthread_join`,
// `sched_yield`, `pthread_cond_wait`) by re-entering the interpreter.
// No preemption, no real host threads. pthread functions return an
// errno number directly, per POSIX.
// ---------------------------------------------------------------------------

#[allow(clippy::unnecessary_wraps)] // uniform handler signature
fn pthread_return(code: i32) -> HostResult<HostReturn> {
    Ok(HostReturn::from(code))
}

/// Run one queued job to completion and return its retval.
fn run_job(context: &mut HostContext<'_>, id: u64) -> HostResult<u64> {
    let Some(job) = context.state.jobs.iter_mut().find(|job| job.id == id) else {
        return Err(HostError::new(format!("pthread job {id} does not exist")));
    };
    match &job.state {
        JobState::Done(retval) => return Ok(*retval),
        JobState::Queued | JobState::DetachedQueued => {}
        other => {
            return Err(HostError::new(format!(
                "pthread job {id} cannot run from state {other:?}"
            )));
        }
    }
    let (start, arg) = (job.start, job.arg);
    let detached = matches!(job.state, JobState::DetachedQueued);
    job.state = JobState::Running;
    let previous = context.state.current_thread;
    context.state.current_thread = id;
    let result = context.call_guest(start, [arg, 0, 0, 0, 0, 0, 0, 0]);
    context.state.current_thread = previous;
    let retval = result?;
    // Key destructors run in the finishing job's context, once, for
    // non-null values (POSIX allows repeated rounds; one is honest
    // here and documented).
    let destructors: Vec<(u64, u64)> = {
        let Some(job) = context.state.jobs.iter().find(|job| job.id == id) else {
            return Ok(retval);
        };
        job.specific
            .iter()
            .filter(|(_, value)| **value != 0)
            .filter_map(|(key, value)| {
                context
                    .state
                    .key_destructors
                    .get(key)
                    .copied()
                    .filter(|destructor| *destructor != 0)
                    .map(|destructor| (destructor, *value))
            })
            .collect()
    };
    for (destructor, value) in destructors {
        context.state.current_thread = id;
        let _ = context.call_guest(destructor, [value, 0, 0, 0, 0, 0, 0, 0]);
        context.state.current_thread = previous;
    }
    if let Some(job) = context.state.jobs.iter_mut().find(|job| job.id == id) {
        // Detached (before or during the run) keeps no retval.
        job.state = if detached || matches!(job.state, JobState::DetachedQueued) {
            JobState::DetachedDone
        } else {
            JobState::Done(retval)
        };
    }
    Ok(retval)
}

/// Yield point: run all queued jobs in creation order.
fn drain_queue(context: &mut HostContext<'_>) -> HostResult<()> {
    if context.state.draining {
        return Ok(());
    }
    context.state.draining = true;
    let result = (|| loop {
        let Some(id) = context
            .state
            .jobs
            .iter()
            .find(|job| matches!(job.state, JobState::Queued | JobState::DetachedQueued))
            .map(|job| job.id)
        else {
            return Ok(());
        };
        run_job(context, id)?;
    })();
    context.state.draining = false;
    result
}

fn builtin_pthread_create(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let thread_ptr = context.arg(0);
    // arg(1) attr: accepted and ignored (documented); stack size etc.
    // do not apply to cooperative jobs.
    let start = context.arg(2);
    let arg = context.arg(3);
    if thread_ptr == 0 || start == 0 {
        return pthread_return(EINVAL);
    }
    let id = context.state.next_thread_id;
    context.state.next_thread_id += 1;
    context.state.jobs.push(GuestJob {
        id,
        start,
        arg,
        state: JobState::Queued,
        specific: HashMap::new(),
    });
    context.memory.write_int(thread_ptr, 8, id)?;
    pthread_return(0)
}

fn builtin_pthread_join(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let id = context.arg(0);
    let retval_ptr = context.arg(1);
    if id == context.state.current_thread {
        return pthread_return(EDEADLK);
    }
    let Some(job) = context.state.jobs.iter().find(|job| job.id == id) else {
        return pthread_return(ESRCH);
    };
    match job.state {
        JobState::DetachedQueued | JobState::DetachedDone | JobState::Joined => {
            return pthread_return(EINVAL);
        }
        JobState::Running => return pthread_return(EDEADLK),
        JobState::Queued | JobState::Done(_) => {}
    }
    let retval = run_job(context, id)?;
    if retval_ptr != 0 {
        context.memory.write_int(retval_ptr, 8, retval)?;
    }
    if let Some(job) = context.state.jobs.iter_mut().find(|job| job.id == id) {
        job.state = JobState::Joined;
    }
    pthread_return(0)
}

fn builtin_pthread_detach(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let id = context.arg(0);
    if id == MAIN_THREAD_ID {
        return pthread_return(EINVAL);
    }
    let Some(job) = context.state.jobs.iter_mut().find(|job| job.id == id) else {
        return pthread_return(ESRCH);
    };
    job.state = match job.state {
        JobState::Queued | JobState::Running => JobState::DetachedQueued,
        JobState::Done(_) => JobState::DetachedDone,
        JobState::DetachedQueued | JobState::DetachedDone => {
            return pthread_return(EINVAL);
        }
        JobState::Joined => return pthread_return(EINVAL),
    };
    pthread_return(0)
}

/// Ends the current job with `retval`. Implemented by redirecting the
/// guest PC to the halt sentinel; the nested-call machinery picks the
/// retval up from bridge state. On the main thread this ends the
/// current top-level call with that value (documented; there is no
/// process left to keep alive cooperatively).
#[allow(clippy::unnecessary_wraps)]
fn builtin_pthread_exit(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let retval = context.arg(0);
    context.state.thread_exit = Some(retval);
    context.cpu.pc = HALT_ADDRESS;
    context.cpu.halted = true;
    Ok(retval.into())
}

#[allow(clippy::unnecessary_wraps)]
fn builtin_pthread_equal(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    Ok(u64::from(context.arg(0) == context.arg(1)).into())
}

// Mutexes: only the first guest word is used (0 = unlocked, else the
// owning job id). Static `PTHREAD_MUTEX_INITIALIZER` (all zero) works.
// Non-recursive: re-locking by the owner, or locking a mutex held by
// a job that is not running, returns EDEADLK instead of blocking
// forever in the cooperative model (documented deviation).
fn mutex_owner(context: &HostContext<'_>, address: u64) -> HostResult<u64> {
    if address == 0 {
        return Err(HostError::new("pthread_mutex on null pointer"));
    }
    Ok(context.memory.read_int(address, 8)?)
}

fn builtin_pthread_mutex_init(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let address = context.arg(0);
    if address == 0 {
        return pthread_return(EINVAL);
    }
    // arg(1) attr ignored (only the default non-recursive type exists).
    context.memory.write_int(address, 8, 0)?;
    pthread_return(0)
}

fn builtin_pthread_mutex_lock(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let address = context.arg(0);
    let owner = mutex_owner(context, address)?;
    if owner != 0 {
        // Held by self (non-recursive) or by a non-running job: in a
        // cooperative model waiting would deadlock the whole process.
        return pthread_return(EDEADLK);
    }
    context
        .memory
        .write_int(address, 8, context.state.current_thread)?;
    pthread_return(0)
}

fn builtin_pthread_mutex_trylock(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let address = context.arg(0);
    if mutex_owner(context, address)? != 0 {
        return pthread_return(EBUSY);
    }
    context
        .memory
        .write_int(address, 8, context.state.current_thread)?;
    pthread_return(0)
}

fn builtin_pthread_mutex_unlock(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let address = context.arg(0);
    if mutex_owner(context, address)? != context.state.current_thread {
        return pthread_return(EPERM);
    }
    context.memory.write_int(address, 8, 0)?;
    pthread_return(0)
}

fn builtin_pthread_mutex_destroy(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    if mutex_owner(context, context.arg(0))? != 0 {
        return pthread_return(EBUSY);
    }
    pthread_return(0)
}

fn builtin_pthread_cond_init(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    if context.arg(0) == 0 {
        return pthread_return(EINVAL);
    }
    context.memory.write_int(context.arg(0), 8, 0)?;
    pthread_return(0)
}

/// Cooperative cond wait: unlock the mutex, run the job queue (the
/// signaller, if queued, executes now), then re-acquire. There is no
/// persistent waiter set; a signal with nobody waiting is lost, as in
/// POSIX. If a job that ran took the mutex and kept it, EDEADLK.
fn builtin_pthread_cond_wait(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let mutex = context.arg(1);
    if mutex_owner(context, mutex)? != context.state.current_thread {
        return pthread_return(EPERM);
    }
    context.memory.write_int(mutex, 8, 0)?;
    drain_queue(context)?;
    if mutex_owner(context, mutex)? != 0 {
        return pthread_return(EDEADLK);
    }
    context
        .memory
        .write_int(mutex, 8, context.state.current_thread)?;
    pthread_return(0)
}

#[allow(clippy::unnecessary_wraps)]
fn builtin_pthread_cond_signal(_context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    // No persistent waiters in the cooperative model (see cond_wait).
    pthread_return(0)
}

#[allow(clippy::unnecessary_wraps)]
fn builtin_pthread_cond_broadcast(_context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    pthread_return(0)
}

#[allow(clippy::unnecessary_wraps)]
fn builtin_pthread_cond_destroy(_context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    pthread_return(0)
}

fn builtin_pthread_key_create(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let key_ptr = context.arg(0);
    if key_ptr == 0 {
        return pthread_return(EINVAL);
    }
    let key = context.state.next_key;
    context.state.next_key += 1;
    context.state.key_destructors.insert(key, context.arg(1));
    context.memory.write_int(key_ptr, 4, key)?;
    pthread_return(0)
}

fn builtin_pthread_key_delete(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    // Values are dropped without running destructors, per POSIX.
    context.state.key_destructors.remove(&context.arg(0));
    pthread_return(0)
}

fn specific_map<'a>(context: &'a mut HostContext<'_>) -> &'a mut HashMap<u64, u64> {
    let current = context.state.current_thread;
    if current == MAIN_THREAD_ID {
        return &mut context.state.main_specific;
    }
    if let Some(job) = context.state.jobs.iter_mut().find(|job| job.id == current) {
        return &mut job.specific;
    }
    &mut context.state.main_specific
}

fn builtin_pthread_setspecific(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let (key, value) = (context.arg(0), context.arg(1));
    specific_map(context).insert(key, value);
    pthread_return(0)
}

#[allow(clippy::unnecessary_wraps)]
fn builtin_pthread_getspecific(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let key = context.arg(0);
    Ok(specific_map(context).get(&key).copied().unwrap_or(0).into())
}

/// `pthread_once`: guest word 0 = not run, 1 = done, 2 = running
/// (re-entry returns EDEADLK instead of deadlocking cooperatively).
fn builtin_pthread_once(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let once_ptr = context.arg(0);
    let routine = context.arg(1);
    if once_ptr == 0 || routine == 0 {
        return pthread_return(EINVAL);
    }
    match context.memory.read_int(once_ptr, 4)? {
        1 => pthread_return(0),
        2 => pthread_return(EDEADLK),
        _ => {
            context.memory.write_int(once_ptr, 4, 2)?;
            let result = context.call_guest(routine, [0; 8]);
            match result {
                Ok(_) => {
                    context.memory.write_int(once_ptr, 4, 1)?;
                    pthread_return(0)
                }
                Err(error) => {
                    let _ = context.memory.write_int(once_ptr, 4, 0);
                    Err(error)
                }
            }
        }
    }
}

#[allow(clippy::unnecessary_wraps)]
fn builtin_pthread_attr_noop(_context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    // Attributes are accepted and ignored: cooperative jobs have a
    // fixed stack and detach state is tracked per job, not per attr.
    pthread_return(0)
}

fn builtin_pthread_attr_getdetachstate(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    if context.arg(1) != 0 {
        context.memory.write_int(context.arg(1), 4, 0)?; // JOINABLE
    }
    pthread_return(0)
}

fn builtin_pthread_kill(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let id = context.arg(0);
    if id == MAIN_THREAD_ID || context.state.jobs.iter().any(|job| job.id == id) {
        // Registered, never delivered: no signal delivery exists.
        pthread_return(0)
    } else {
        pthread_return(ESRCH)
    }
}

#[allow(clippy::unnecessary_wraps)]
fn builtin_pthread_cancel(_context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    // Cancellation points do not exist in the cooperative model.
    pthread_return(ENOSYS)
}

// ---------------------------------------------------------------------------
// dlopen/dlsym/dlclose/dlerror over already-loaded guest libraries
// (registered via HostBridge::register_guest_library) and known system
// libraries served by bridge stubs. No ELF is loaded from disk here.
// ---------------------------------------------------------------------------

const DL_HANDLE_BASE: u64 = 0xD100_0000;
const SYSTEM_LIBRARIES: &[&str] = &[
    "libc.so",
    "libm.so",
    "libdl.so",
    "liblog.so",
    "libandroid.so",
    "libEGL.so",
    "libGLESv2.so",
    "libGLESv3.so",
    "libz.so",
    "libstdc++.so",
    "libOpenSLES.so",
    "libaaudio.so",
    "libjnigraphics.so",
    "libnativewindow.so",
    "libvulkan.so",
];

fn dl_new_handle(context: &mut HostContext<'_>, handle: DlHandle) -> u64 {
    context.state.dl_handles.push(handle);
    DL_HANDLE_BASE + context.state.dl_handles.len() as u64
}

fn dl_decode(context: &HostContext<'_>, handle: u64) -> Option<DlHandle> {
    let index = handle.checked_sub(DL_HANDLE_BASE)? as usize;
    if index == 0 {
        return None;
    }
    context.state.dl_handles.get(index - 1).cloned()
}

fn builtin_dlopen(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let name_ptr = context.arg(0);
    if name_ptr == 0 {
        return Ok(dl_new_handle(context, DlHandle::Global).into());
    }
    let name = context.read_cstring_lossy(name_ptr)?;
    let base = name.rsplit('/').next().unwrap_or(&name).to_owned();
    if SYSTEM_LIBRARIES.contains(&base.as_str()) {
        return Ok(dl_new_handle(context, DlHandle::System).into());
    }
    if let Some(index) = context
        .state
        .guest_libraries
        .iter()
        .position(|(lib_name, _)| lib_name == &name || lib_name == &base)
    {
        return Ok(dl_new_handle(context, DlHandle::Guest(index)).into());
    }
    context.state.dl_error = Some(format!(
        "dlopen: {name}: library not loaded (dlopen does not load new \
         ELF files in this runtime)"
    ));
    Ok(0u64.into())
}

fn builtin_dlsym(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let handle = context.arg(0);
    let name = context.read_cstring_lossy(context.arg(1))?;
    // RTLD_DEFAULT (NULL) and RTLD_NEXT ((void*)-1) search globally.
    let decoded = if handle == 0 || handle == u64::MAX {
        Some(DlHandle::Global)
    } else {
        dl_decode(context, handle)
    };
    let Some(decoded) = decoded else {
        context.state.dl_error = Some("dlsym: invalid handle".to_owned());
        return Ok(0u64.into());
    };
    let found = match decoded {
        DlHandle::Guest(index) => context
            .state
            .guest_libraries
            .get(index)
            .and_then(|(_, symbols)| {
                symbols
                    .iter()
                    .find(|(symbol, _)| symbol == &name)
                    .map(|(_, address)| *address)
            })
            .or_else(|| context.state.stub_by_name.get(&name).copied()),
        DlHandle::System => context.state.stub_by_name.get(&name).copied(),
        DlHandle::Global => context
            .state
            .guest_libraries
            .iter()
            .find_map(|(_, symbols)| {
                symbols
                    .iter()
                    .find(|(symbol, _)| symbol == &name)
                    .map(|(_, address)| *address)
            })
            .or_else(|| context.state.stub_by_name.get(&name).copied()),
    };
    if let Some(address) = found {
        Ok(address.into())
    } else {
        context.state.dl_error = Some(format!("dlsym: {name}: undefined symbol"));
        Ok(0u64.into())
    }
}

#[allow(clippy::unnecessary_wraps)]
fn builtin_dlclose(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    // Honest no-op: loaded libraries are never unloaded in this
    // runtime, so outstanding function pointers stay valid.
    if dl_decode(context, context.arg(0)).is_none() {
        context.state.dl_error = Some("dlclose: invalid handle".to_owned());
        return Ok((-1i64).into());
    }
    Ok(0i64.into())
}

fn builtin_dlerror(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let Some(message) = context.state.dl_error.take() else {
        return Ok(0u64.into());
    };
    if context.state.dl_error_buffer == 0 {
        let Some(buffer) = context.heap.alloc(512) else {
            return Ok(0u64.into());
        };
        context.state.dl_error_buffer = buffer;
    }
    let buffer = context.state.dl_error_buffer;
    let mut bytes = message.into_bytes();
    bytes.truncate(511);
    bytes.push(0);
    context.write_bytes(buffer, &bytes)?;
    Ok(buffer.into())
}

// ---------------------------------------------------------------------------
// More libc: formatting, conversion, rand, qsort/bsearch (real guest
// callbacks via nested calls), ctype, string search, strerror/perror,
// signal registry (handlers recorded, never delivered).
// ---------------------------------------------------------------------------

/// Variadic args after `fixed` register arguments: x{fixed}..x7, then
/// the guest stack (AAPCS64).
fn varargs(context: &HostContext<'_>, fixed: usize) -> Vec<u64> {
    let mut args: Vec<u64> = (fixed..8).map(|index| context.arg(index)).collect();
    for slot in 0..16u64 {
        args.push(
            context
                .memory
                .read_int(context.cpu.sp + slot * 8, 8)
                .unwrap_or(0),
        );
    }
    args
}

/// AAPCS64 `va_list` is a pointer to
/// `{ void *stack; void *gr_top; void *vr_top; int gr_offs; int vr_offs; }`.
/// Integer/pointer args come from `gr_top + gr_offs` while negative,
/// then from `stack`. (FP args in vr area are not read: the formatter
/// does not support `%f` yet and emits it literally.)
fn va_list_args(context: &HostContext<'_>, va_list: u64) -> HostResult<Vec<u64>> {
    if va_list == 0 {
        return Err(HostError::new("null va_list"));
    }
    let stack = context.memory.read_int(va_list, 8)?;
    let gr_top = context.memory.read_int(va_list + 8, 8)?;
    let gr_offs = context.memory.read_int(va_list + 24, 4)? as u32 as i32;
    let mut args = Vec::new();
    let mut offset = i64::from(gr_offs);
    while offset < 0 && args.len() < 8 {
        let address = gr_top.wrapping_add(offset as u64);
        args.push(context.memory.read_int(address, 8).unwrap_or(0));
        offset += 8;
    }
    for slot in 0..16u64 {
        args.push(context.memory.read_int(stack + slot * 8, 8).unwrap_or(0));
    }
    Ok(args)
}

fn write_formatted(
    context: &mut HostContext<'_>,
    buffer: u64,
    size: usize,
    text: &str,
) -> HostResult<HostReturn> {
    if buffer != 0 && size > 0 {
        let bytes = text.as_bytes();
        let count = bytes.len().min(size - 1);
        context.write_bytes(buffer, &bytes[..count])?;
        context.write_bytes(buffer + count as u64, &[0])?;
    }
    // snprintf returns the length that would have been written.
    Ok(i64::try_from(text.len()).unwrap_or(i64::MAX).into())
}

fn builtin_snprintf(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let format = context.read_cstring_lossy(context.arg(2))?;
    let args = varargs(context, 3);
    let text = format_guest(context, &format, &args)?;
    let size = usize::try_from(context.arg(1)).unwrap_or(usize::MAX);
    write_formatted(context, context.arg(0), size, &text)
}

fn builtin_vsnprintf(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let format = context.read_cstring_lossy(context.arg(2))?;
    let args = va_list_args(context, context.arg(3))?;
    let text = format_guest(context, &format, &args)?;
    let size = usize::try_from(context.arg(1)).unwrap_or(usize::MAX);
    write_formatted(context, context.arg(0), size, &text)
}

fn builtin_sprintf(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let format = context.read_cstring_lossy(context.arg(1))?;
    let args = varargs(context, 2);
    let text = format_guest(context, &format, &args)?;
    write_formatted(context, context.arg(0), usize::MAX, &text)
}

fn builtin_vsprintf(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let format = context.read_cstring_lossy(context.arg(1))?;
    let args = va_list_args(context, context.arg(2))?;
    let text = format_guest(context, &format, &args)?;
    write_formatted(context, context.arg(0), usize::MAX, &text)
}

fn builtin_printf(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let format = context.read_cstring_lossy(context.arg(0))?;
    let args = varargs(context, 1);
    let text = format_guest(context, &format, &args)?;
    context.files.stdout.extend_from_slice(text.as_bytes());
    Ok(i64::try_from(text.len()).unwrap_or(i64::MAX).into())
}

fn builtin_vprintf(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let format = context.read_cstring_lossy(context.arg(0))?;
    let args = va_list_args(context, context.arg(1))?;
    let text = format_guest(context, &format, &args)?;
    context.files.stdout.extend_from_slice(text.as_bytes());
    Ok(i64::try_from(text.len()).unwrap_or(i64::MAX).into())
}

/// `fprintf` only understands the captured stdout/stderr streams,
/// identified by the sentinel values 1 and 2 (the same numbers as the
/// guest fds). Real `FILE*` objects do not exist yet; anything else
/// is an explicit error instead of a fabricated stream.
fn builtin_fprintf(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let stream = context.arg(0);
    let format = context.read_cstring_lossy(context.arg(1))?;
    let args = varargs(context, 2);
    let text = format_guest(context, &format, &args)?;
    match stream {
        1 => context.files.stdout.extend_from_slice(text.as_bytes()),
        2 => context.files.stderr.extend_from_slice(text.as_bytes()),
        other => {
            return Err(HostError::new(format!(
                "fprintf to unknown FILE* {other:#x} (only stdout=1/stderr=2 sentinels exist)"
            )));
        }
    }
    Ok(i64::try_from(text.len()).unwrap_or(i64::MAX).into())
}

/// Parse a C integer prefix; returns (value, bytes consumed).
fn parse_c_int(bytes: &[u8], base_arg: u64, unsigned: bool) -> (u128, usize, bool) {
    let mut index = 0usize;
    while index < bytes.len() && bytes[index].is_ascii_whitespace() {
        index += 1;
    }
    let mut negative = false;
    if index < bytes.len() && (bytes[index] == b'+' || bytes[index] == b'-') {
        negative = bytes[index] == b'-';
        index += 1;
    }
    let mut base = u32::try_from(base_arg).unwrap_or(0);
    if base == 0 {
        base = if bytes.get(index) == Some(&b'0')
            && matches!(bytes.get(index + 1), Some(b'x' | b'X'))
        {
            16
        } else if bytes.get(index) == Some(&b'0') {
            8
        } else {
            10
        };
    }
    if base == 16
        && bytes.get(index) == Some(&b'0')
        && matches!(bytes.get(index + 1), Some(b'x' | b'X'))
    {
        index += 2;
    }
    let start_digits = index;
    let mut value: u128 = 0;
    while index < bytes.len() {
        let Some(digit) = (bytes[index] as char).to_digit(base) else {
            break;
        };
        value = value
            .saturating_mul(u128::from(base))
            .saturating_add(u128::from(digit));
        index += 1;
    }
    if index == start_digits {
        return (0, 0, false);
    }
    let _ = unsigned; // sign handling is the caller's
    (value, index, negative)
}

fn write_endptr(context: &mut HostContext<'_>, endptr: u64, start: u64, consumed: usize) {
    if endptr != 0 {
        let _ = context.memory.write_int(endptr, 8, start + consumed as u64);
    }
}

fn builtin_atoi(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let bytes = context.read_cstring(context.arg(0))?;
    let (value, _, negative) = parse_c_int(&bytes, 10, false);
    let signed = if negative {
        (value as i64).wrapping_neg()
    } else {
        value as i64
    };
    Ok(i64::from(signed as i32).into())
}

fn builtin_atol(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let bytes = context.read_cstring(context.arg(0))?;
    let (value, _, negative) = parse_c_int(&bytes, 10, false);
    let signed = if negative {
        (value as i64).wrapping_neg()
    } else {
        value as i64
    };
    Ok(signed.into())
}

fn builtin_strtol(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let start = context.arg(0);
    let bytes = context.read_cstring(start)?;
    let (value, consumed, negative) = parse_c_int(&bytes, context.arg(2), false);
    write_endptr(context, context.arg(1), start, consumed);
    if consumed == 0 {
        return Ok(0i64.into());
    }
    // Saturate like strtol on overflow.
    let limit = if negative {
        (i64::MAX as u128) + 1
    } else {
        i64::MAX as u128
    };
    if value > limit {
        context.set_errno(ERANGE);
        return Ok(if negative { i64::MIN } else { i64::MAX }.into());
    }
    let signed = if negative {
        (value as i64).wrapping_neg()
    } else {
        value as i64
    };
    Ok(signed.into())
}

fn builtin_strtoul(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let start = context.arg(0);
    let bytes = context.read_cstring(start)?;
    let (value, consumed, negative) = parse_c_int(&bytes, context.arg(2), true);
    write_endptr(context, context.arg(1), start, consumed);
    if consumed == 0 {
        return Ok(0u64.into());
    }
    if value > u128::from(u64::MAX) {
        context.set_errno(ERANGE);
        return Ok(u64::MAX.into());
    }
    let value = value as u64;
    Ok(if negative {
        value.wrapping_neg()
    } else {
        value
    }
    .into())
}

fn builtin_strtod(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let start = context.arg(0);
    let bytes = context.read_cstring(start)?;
    let text = String::from_utf8_lossy(&bytes);
    let trimmed = text.trim_start();
    let leading = text.len() - trimmed.len();
    // Longest prefix Rust's parser accepts (decimal + exponent, inf/nan).
    let mut best: Option<(f64, usize)> = None;
    for end in 1..=trimmed.len() {
        if !trimmed.is_char_boundary(end) {
            continue;
        }
        if let Ok(value) = trimmed[..end].parse::<f64>() {
            best = Some((value, end));
        }
    }
    if let Some((value, consumed)) = best {
        write_endptr(context, context.arg(1), start, leading + consumed);
        Ok(value.to_bits().into())
    } else {
        write_endptr(context, context.arg(1), start, 0);
        Ok(0f64.to_bits().into())
    }
}

/// ANSI C example LCG: `state = state*1103515245 + 12345`, returns
/// bits 16..30. Deterministic, documented, not cryptographic and not
/// glibc/Bionic's exact sequence.
#[allow(clippy::unnecessary_wraps)]
fn builtin_rand(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    context.state.rand_state = context
        .state
        .rand_state
        .wrapping_mul(1_103_515_245)
        .wrapping_add(12_345);
    Ok(i64::from(((context.state.rand_state >> 16) & 0x7fff) as i32).into())
}

#[allow(clippy::unnecessary_wraps)]
fn builtin_srand(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    context.state.rand_state = context.arg(0) & 0xffff_ffff;
    Ok(0u64.into())
}

/// Real qsort: elements stay in guest memory; the comparator is guest
/// code invoked through nested calls. Insertion sort (stable, simple,
/// O(n^2) — documented; guest arrays here are small).
fn builtin_qsort(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let base = context.arg(0);
    let count = usize::try_from(context.arg(1)).unwrap_or(usize::MAX);
    let size = usize::try_from(context.arg(2)).unwrap_or(0);
    let compare = context.arg(3);
    if count > 1 && (base == 0 || size == 0 || compare == 0) {
        return Err(HostError::new("qsort with null base/size/comparator"));
    }
    let element = |index: usize| base + (index * size) as u64;
    for i in 1..count {
        let mut j = i;
        while j > 0 {
            let order =
                context.call_guest(compare, [element(j - 1), element(j), 0, 0, 0, 0, 0, 0])?;
            // Comparator returns `int` in w0 (zero-extended in x0).
            if i64::from(order as u32 as i32) <= 0 {
                break;
            }
            let a = context.read_bytes(element(j - 1), size)?;
            let b = context.read_bytes(element(j), size)?;
            context.write_bytes(element(j - 1), &b)?;
            context.write_bytes(element(j), &a)?;
            j -= 1;
        }
    }
    Ok(0u64.into())
}

fn builtin_bsearch(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let key = context.arg(0);
    let base = context.arg(1);
    let count = usize::try_from(context.arg(2)).unwrap_or(usize::MAX);
    let size = usize::try_from(context.arg(3)).unwrap_or(0);
    let compare = context.arg(4);
    if count > 0 && (key == 0 || base == 0 || size == 0 || compare == 0) {
        return Err(HostError::new("bsearch with null key/base/size/comparator"));
    }
    let (mut low, mut high) = (0usize, count);
    while low < high {
        let mid = low + (high - low) / 2;
        let element = base + (mid * size) as u64;
        let order =
            i64::from(context.call_guest(compare, [key, element, 0, 0, 0, 0, 0, 0])? as u32 as i32);
        match order.cmp(&0) {
            std::cmp::Ordering::Equal => return Ok(element.into()),
            std::cmp::Ordering::Less => high = mid,
            std::cmp::Ordering::Greater => low = mid + 1,
        }
    }
    Ok(0u64.into())
}

#[allow(clippy::unnecessary_wraps)]
fn builtin_abs(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    Ok(i64::from((context.arg(0) as i32).wrapping_abs()).into())
}

#[allow(clippy::unnecessary_wraps)]
fn builtin_labs(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    Ok((context.arg(0) as i64).wrapping_abs().into())
}

/// `div` returns a struct of two ints in x0/x1 (AAPCS64 HFA-like
/// composite of two 4-byte members travels in x0 packed, x1 unused in
/// practice for div_t: quot in low 32, rem in high 32).
#[allow(clippy::unnecessary_wraps)]
fn builtin_div(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let numer = context.arg(0) as i32;
    let denom = context.arg(1) as i32;
    if denom == 0 {
        return Err(HostError::new("div by zero (guest would SIGFPE)"));
    }
    let quot = u64::from(numer.wrapping_div(denom) as u32);
    let rem = u64::from(numer.wrapping_rem(denom) as u32);
    Ok((quot | (rem << 32)).into())
}

#[allow(clippy::unnecessary_wraps)]
fn builtin_ldiv(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let numer = context.arg(0) as i64;
    let denom = context.arg(1) as i64;
    if denom == 0 {
        return Err(HostError::new("ldiv by zero (guest would SIGFPE)"));
    }
    Ok(HostReturn {
        x0: numer.wrapping_div(denom) as u64,
        x1: Some(numer.wrapping_rem(denom) as u64),
    })
}

/// ASCII/UTF-8-ish mblen: 0 for NUL, 1 for ASCII, UTF-8 lead-byte
/// length otherwise, -1 for an invalid lead byte. No locale state.
fn builtin_mblen(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let pointer = context.arg(0);
    if pointer == 0 {
        return Ok(0i64.into());
    }
    let byte = context.read_bytes(pointer, 1)?[0];
    let length = match byte {
        0 => 0,
        0x01..=0x7f => 1,
        0xc2..=0xdf => 2,
        0xe0..=0xef => 3,
        0xf0..=0xf4 => 4,
        _ => -1,
    };
    Ok(i64::from(length).into())
}

macro_rules! ctype_builtin {
    ($name:ident, $check:expr) => {
        #[allow(clippy::unnecessary_wraps)]
        fn $name(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
            let value = context.arg(0) as i32;
            let result = (0..=255).contains(&value) && ($check)(value as u8);
            Ok(i64::from(i32::from(result)).into())
        }
    };
}

// ASCII ctype table (C locale). EOF (-1) is false for every class.
ctype_builtin!(builtin_isalpha, |b: u8| b.is_ascii_alphabetic());
ctype_builtin!(builtin_isdigit, |b: u8| b.is_ascii_digit());
ctype_builtin!(builtin_isalnum, |b: u8| b.is_ascii_alphanumeric());
ctype_builtin!(builtin_isspace, |b: u8| b.is_ascii_whitespace());
ctype_builtin!(builtin_isupper, |b: u8| b.is_ascii_uppercase());
ctype_builtin!(builtin_islower, |b: u8| b.is_ascii_lowercase());
ctype_builtin!(builtin_isprint, |b: u8| b.is_ascii_graphic() || b == b' ');
ctype_builtin!(builtin_ispunct, |b: u8| b.is_ascii_punctuation());
ctype_builtin!(builtin_isxdigit, |b: u8| b.is_ascii_hexdigit());
ctype_builtin!(builtin_iscntrl, |b: u8| b.is_ascii_control());
ctype_builtin!(builtin_isgraph, |b: u8| b.is_ascii_graphic());
ctype_builtin!(builtin_isblank, |b: u8| b == b' ' || b == b'\t');

#[allow(clippy::unnecessary_wraps)]
fn builtin_tolower(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let value = context.arg(0) as i32;
    let result = if (0..=255).contains(&value) {
        i32::from((value as u8).to_ascii_lowercase())
    } else {
        value
    };
    Ok(i64::from(result).into())
}

#[allow(clippy::unnecessary_wraps)]
fn builtin_toupper(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let value = context.arg(0) as i32;
    let result = if (0..=255).contains(&value) {
        i32::from((value as u8).to_ascii_uppercase())
    } else {
        value
    };
    Ok(i64::from(result).into())
}

fn builtin_strchr(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let start = context.arg(0);
    let wanted = context.arg(1) as u8;
    let bytes = context.read_cstring(start)?;
    if wanted == 0 {
        return Ok((start + bytes.len() as u64).into());
    }
    match bytes.iter().position(|byte| *byte == wanted) {
        Some(index) => Ok((start + index as u64).into()),
        None => Ok(0u64.into()),
    }
}

fn builtin_strrchr(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let start = context.arg(0);
    let wanted = context.arg(1) as u8;
    let bytes = context.read_cstring(start)?;
    if wanted == 0 {
        return Ok((start + bytes.len() as u64).into());
    }
    match bytes.iter().rposition(|byte| *byte == wanted) {
        Some(index) => Ok((start + index as u64).into()),
        None => Ok(0u64.into()),
    }
}

fn builtin_strstr(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let start = context.arg(0);
    let haystack = context.read_cstring(start)?;
    let needle = context.read_cstring(context.arg(1))?;
    if needle.is_empty() {
        return Ok(start.into());
    }
    match haystack
        .windows(needle.len())
        .position(|window| window == needle.as_slice())
    {
        Some(index) => Ok((start + index as u64).into()),
        None => Ok(0u64.into()),
    }
}

fn builtin_strcat(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let dest = context.arg(0);
    let existing = context.read_cstring(dest)?;
    let mut addition = context.read_cstring(context.arg(1))?;
    addition.push(0);
    context.write_bytes(dest + existing.len() as u64, &addition)?;
    Ok(dest.into())
}

fn builtin_strncat(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let dest = context.arg(0);
    let existing = context.read_cstring(dest)?;
    let limit = usize::try_from(context.arg(2)).unwrap_or(usize::MAX);
    let mut addition = context.read_cstring(context.arg(1))?;
    addition.truncate(limit);
    addition.push(0);
    context.write_bytes(dest + existing.len() as u64, &addition)?;
    Ok(dest.into())
}

fn compare_bytes(a: &[u8], b: &[u8], limit: usize, fold_case: bool) -> i64 {
    for index in 0..limit {
        let left = a.get(index).copied().unwrap_or(0);
        let right = b.get(index).copied().unwrap_or(0);
        let (left, right) = if fold_case {
            (left.to_ascii_lowercase(), right.to_ascii_lowercase())
        } else {
            (left, right)
        };
        if left != right {
            return i64::from(left) - i64::from(right);
        }
        if left == 0 {
            return 0;
        }
    }
    0
}

fn builtin_strncmp(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let a = context.read_cstring(context.arg(0))?;
    let b = context.read_cstring(context.arg(1))?;
    let limit = usize::try_from(context.arg(2)).unwrap_or(usize::MAX);
    Ok(compare_bytes(&a, &b, limit, false).into())
}

fn builtin_strcasecmp(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let a = context.read_cstring(context.arg(0))?;
    let b = context.read_cstring(context.arg(1))?;
    Ok(compare_bytes(&a, &b, usize::MAX, true).into())
}

fn builtin_strncasecmp(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let a = context.read_cstring(context.arg(0))?;
    let b = context.read_cstring(context.arg(1))?;
    let limit = usize::try_from(context.arg(2)).unwrap_or(usize::MAX);
    Ok(compare_bytes(&a, &b, limit, true).into())
}

fn builtin_memchr(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let start = context.arg(0);
    let wanted = context.arg(1) as u8;
    let count = usize::try_from(context.arg(2)).unwrap_or(usize::MAX);
    let bytes = context.read_bytes(start, count)?;
    match bytes.iter().position(|byte| *byte == wanted) {
        Some(index) => Ok((start + index as u64).into()),
        None => Ok(0u64.into()),
    }
}

fn errno_message(errno: i32) -> String {
    // Common messages; unknown numbers get the glibc-style fallback.
    let message = match errno {
        0 => "Success",
        EPERM => "Operation not permitted",
        ENOENT => "No such file or directory",
        ESRCH => "No such process",
        EIO => "Input/output error",
        EBADF => "Bad file descriptor",
        EACCES => "Permission denied",
        EEXIST => "File exists",
        ENOTDIR => "Not a directory",
        EISDIR => "Is a directory",
        EINVAL => "Invalid argument",
        ENOSPC => "No space left on device",
        ESPIPE => "Illegal seek",
        ERANGE => "Numerical result out of range",
        ENOTEMPTY => "Directory not empty",
        EBUSY => "Device or resource busy",
        EDEADLK => "Resource deadlock avoided",
        ENOSYS => "Function not implemented",
        12 => "Cannot allocate memory",
        11 => "Resource temporarily unavailable",
        4 => "Interrupted system call",
        32 => "Broken pipe",
        104 => "Connection reset by peer",
        110 => "Connection timed out",
        _ => return format!("Unknown error {errno}"),
    };
    message.to_owned()
}

fn builtin_strerror_r(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let message = errno_message(context.arg(0) as i32);
    let buffer = context.arg(1);
    let size = usize::try_from(context.arg(2)).unwrap_or(0);
    if buffer == 0 || size == 0 {
        return Ok(i64::from(EINVAL).into());
    }
    let bytes = message.as_bytes();
    if bytes.len() + 1 > size {
        let count = size - 1;
        context.write_bytes(buffer, &bytes[..count])?;
        context.write_bytes(buffer + count as u64, &[0])?;
        return Ok(i64::from(ERANGE).into());
    }
    context.write_bytes(buffer, bytes)?;
    context.write_bytes(buffer + bytes.len() as u64, &[0])?;
    Ok(0i64.into())
}

/// `strerror` returns a pointer to a bridge-owned guest buffer
/// (reused, like the C static buffer it models).
fn builtin_strerror(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let message = errno_message(context.arg(0) as i32);
    if context.state.dl_error_buffer == 0 {
        let Some(buffer) = context.heap.alloc(512) else {
            return Ok(0u64.into());
        };
        context.state.dl_error_buffer = buffer;
    }
    let buffer = context.state.dl_error_buffer;
    let mut bytes = message.into_bytes();
    bytes.truncate(511);
    bytes.push(0);
    context.write_bytes(buffer, &bytes)?;
    Ok(buffer.into())
}

fn builtin_perror(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let prefix = if context.arg(0) == 0 {
        String::new()
    } else {
        context.read_cstring_lossy(context.arg(0))?
    };
    let message = errno_message(context.errno());
    let line = if prefix.is_empty() {
        format!("{message}\n")
    } else {
        format!("{prefix}: {message}\n")
    };
    context.files.stderr.extend_from_slice(line.as_bytes());
    Ok(0u64.into())
}

/// Signal handlers are recorded, never delivered (no async signal
/// machinery exists). Returns the previous handler (0 = SIG_DFL).
#[allow(clippy::unnecessary_wraps)]
fn builtin_signal(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let signum = context.arg(0) as i32;
    let handler = context.arg(1);
    let previous = context
        .state
        .signal_handlers
        .insert(signum, handler)
        .unwrap_or(0);
    Ok(previous.into())
}

/// `sigaction`: records `sa_handler` (first word of the guest struct)
/// and writes the previous one into `oldact` when given. Masks/flags
/// are not modeled; delivery does not exist (see `signal`).
fn builtin_sigaction(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let signum = context.arg(0) as i32;
    let act = context.arg(1);
    let oldact = context.arg(2);
    let previous = context
        .state
        .signal_handlers
        .get(&signum)
        .copied()
        .unwrap_or(0);
    if oldact != 0 {
        context.write_bytes(oldact, &[0u8; 152])?;
        context.memory.write_int(oldact, 8, previous)?;
    }
    if act != 0 {
        let handler = context.memory.read_int(act, 8)?;
        context.state.signal_handlers.insert(signum, handler);
    }
    Ok(0i64.into())
}

/// `raise` with a registered handler invokes it synchronously as a
/// nested guest call (documented deviation: real delivery is async);
/// with SIG_DFL for fatal signals it stops the process like the
/// default action; SIG_IGN (1) is a no-op.
fn builtin_raise(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let signum = context.arg(0) as i32;
    let handler = context
        .state
        .signal_handlers
        .get(&signum)
        .copied()
        .unwrap_or(0);
    match handler {
        0 => {
            // SIG_DFL: fatal for the usual termination signals.
            if matches!(signum, 2 | 6 | 8 | 11 | 15) {
                context.exit(128 + signum);
            }
            Ok(0i64.into())
        }
        1 => Ok(0i64.into()), // SIG_IGN
        address => {
            context.call_guest(address, [signum as u64, 0, 0, 0, 0, 0, 0, 0])?;
            Ok(0i64.into())
        }
    }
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
    // File entries; GOT slots depend on the import list of each test:
    // file_roundtrip: open, write, close, read.
    // open_missing: open, __errno. write_stdout: write. open_arg: open.
    const FILE_ROUNDTRIP: u64 = 0x240;
    const OPEN_MISSING: u64 = 0x300;
    const WRITE_STDOUT: u64 = 0x360;
    const OPEN_ARG: u64 = 0x3a0;
    // worker_add1: add x0, x0, #1; ret
    const WORKER_ADD1: u64 = 0x400;
    // cmp_int: ldr w0,[x0]; ldr w1,[x1]; sub w0,w0,w1; ret
    const CMP_INT: u64 = 0x420;
    // worker_exit77: pthread_exit((void*)77) via GOT[0]; return 99
    const WORKER_EXIT77: u64 = 0x440;
    // once_init: *(u32*)(base+0x13b0) += 1; ret
    const ONCE_INIT: u64 = 0x480;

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

        code(&mut buf, WORKER_ADD1, &[0x9100_0400, 0xD65F_03C0]);
        code(
            &mut buf,
            CMP_INT,
            &[0xB940_0000, 0xB940_0021, 0x4B01_0000, 0xD65F_03C0],
        );
        let mut insns = vec![0xA9BF_7BF3, 0xD280_09A0]; // stp; movz x0,#77
        insns.extend(call_got(0)); // pthread_exit
        insns.extend([0xD280_0C60, 0xA8C1_7BF3, 0xD65F_03C0]);
        code(&mut buf, WORKER_EXIT77, &insns);
        code(
            &mut buf,
            ONCE_INIT,
            &[
                0xB000_0000, // adrp x0, 0x1000
                0x910E_C000, // add x0, x0, #0x3b0
                0xB940_0001, // ldr w1, [x0]
                0x1100_0421, // add w1, w1, #1
                0xB900_0001, // str w1, [x0]
                0xD65F_03C0, // ret
            ],
        );
        // file_roundtrip: open(path, O_WRONLY|O_CREAT|O_TRUNC, 0o644);
        //   write(fd, content, 11); close(fd); fd = open(path, O_RDONLY);
        //   read(fd, 0x13a0 buffer, 64); return read count.
        let mut insns = vec![
            0xA9BF_7BF3, // stp x19, x30, [sp, #-16]!
            0xB000_0000, // adrp x0, 0x1000
            0x910D_0000, // add x0, x0, #0x340 (path)
            0xD280_4821, // movz x1, #577 (O_WRONLY|O_CREAT|O_TRUNC)
            0xD280_3482, // movz x2, #420 (0o644)
        ];
        insns.extend(call_got(0)); // open
        insns.extend([
            0xAA00_03F3, // orr x19, xzr, x0
            0xAA13_03E0, // orr x0, xzr, x19
            0xB000_0001, // adrp x1, 0x1000
            0x910E_0021, // add x1, x1, #0x380 (content)
            0xD280_0162, // movz x2, #11
        ]);
        insns.extend(call_got(1)); // write
        insns.push(0xAA13_03E0);
        insns.extend(call_got(2)); // close
        insns.extend([
            0xB000_0000,
            0x910D_0000,
            0xD280_0001, // movz x1, #0 (O_RDONLY)
        ]);
        insns.extend(call_got(0)); // open
        insns.extend([
            0xAA00_03F3,
            0xAA13_03E0,
            0xB000_0001,
            0x910E_8021, // add x1, x1, #0x3a0 (read buffer)
            0xD280_0802, // movz x2, #64
        ]);
        insns.extend(call_got(3)); // read
        insns.extend([0xA8C1_7BF3, 0xD65F_03C0]);
        code(&mut buf, FILE_ROUNDTRIP, &insns);
        // open_missing: fd = open("nope.txt", O_RDONLY); if fd != -1
        //   return 999; return *__errno().
        let mut insns = vec![
            0xA9BF_7BF3,
            0xB000_0000,
            0x910F_0000, // add x0, x0, #0x3c0 ("nope.txt")
            0xD280_0001,
        ];
        insns.extend(call_got(0)); // open
        insns.extend([
            0xB100_041F, // cmn x0, #1
            0x5400_0080, // b.eq +4 insns (to __errno call)
            0xD280_7CE0, // movz x0, #999
            0xA8C1_7BF3,
            0xD65F_03C0,
        ]);
        insns.extend(call_got(1)); // __errno
        insns.extend([
            0xB940_0000, // ldr w0, [x0]
            0xA8C1_7BF3,
            0xD65F_03C0,
        ]);
        code(&mut buf, OPEN_MISSING, &insns);
        // write_stdout: write(1, "hi-stdout\n", 10); ret
        let mut insns = vec![
            0xA9BF_7BF3,
            0xD280_0020, // movz x0, #1
            0xB000_0001,
            0x910F_4021, // add x1, x1, #0x3d0
            0xD280_0142, // movz x2, #10
        ];
        insns.extend(call_got(0)); // write
        insns.extend([0xA8C1_7BF3, 0xD65F_03C0]);
        code(&mut buf, WRITE_STDOUT, &insns);
        // open_arg: open(x0 path from caller, O_RDONLY); ret fd
        let mut insns = vec![0xA9BF_7BF3, 0xD280_0001];
        insns.extend(call_got(0)); // open
        insns.extend([0xA8C1_7BF3, 0xD65F_03C0]);
        code(&mut buf, OPEN_ARG, &insns);

        // Strings.
        buf[0x1300..0x1306].copy_from_slice(b"hello\0");
        buf[0x1310..0x1313].copy_from_slice(b"FF\0");
        buf[0x1320..0x132a].copy_from_slice(b"len=%d %s\0");
        buf[0x1330..0x1333].copy_from_slice(b"ok\0");
        let path = b"/data/data/com.example/files/data.txt\0";
        buf[0x1340..0x1340 + path.len()].copy_from_slice(path);
        buf[0x1380..0x138c].copy_from_slice(b"hello-files\0");
        buf[0x13c0..0x13c9].copy_from_slice(b"nope.txt\0");
        buf[0x13d0..0x13db].copy_from_slice(b"hi-stdout\n\0");
        let escape = b"../../etc/passwd\0";
        buf[0x13e0..0x13e0 + escape.len()].copy_from_slice(escape);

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

    fn temp_root(tag: &str) -> PathBuf {
        let unique = TEMP_ROOT_COUNTER.fetch_add(1, Ordering::Relaxed);
        let root = std::env::temp_dir().join(format!(
            "ff-host-files-test-{tag}-{}-{unique}",
            std::process::id()
        ));
        fs::create_dir_all(&root).expect("create temp root");
        root
    }

    fn load_files(imports: &[&str], root: &Path) -> GuestProcess {
        let elf = build_elf(imports);
        let mut bridge = HostBridge::with_bionic_defaults_and_heap(256 * 1024);
        bridge.set_files_root(root).expect("set files root");
        GuestProcess::load_with_bridge(&elf, bridge).expect("guest ELF loads")
    }

    #[test]
    fn guest_file_roundtrip_under_android_path() {
        let root = temp_root("roundtrip");
        fs::create_dir_all(root.join("files")).expect("files dir");
        let mut process = load_files(&["open", "write", "close", "read"], &root);
        let base = process.config().load_base;
        // Guest opens /data/data/com.example/files/data.txt, writes
        // "hello-files", closes, reopens, reads into 0x13a0.
        let outcome = process.call(base + FILE_ROUNDTRIP, [0; 8], 100_000);
        assert_eq!(
            outcome,
            CallOutcome::Returned(11),
            "errno={}",
            process.read_u64(ERRNO_ADDRESS).unwrap() as u32 as i32
        );
        // Content verified both on the host filesystem (prefix
        // stripped under the root) and in guest memory.
        assert_eq!(
            fs::read(root.join("files/data.txt")).expect("host file"),
            b"hello-files"
        );
        let first8 = process.read_u64(base + 0x13a0).expect("guest buffer");
        assert_eq!(&first8.to_le_bytes(), b"hello-fi");
        fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn guest_open_missing_sets_errno_enoent() {
        let root = temp_root("missing");
        let mut process = load_files(&["open", "__errno"], &root);
        let base = process.config().load_base;
        // Guest returns *__errno() after open("nope.txt") == -1.
        let outcome = process.call(base + OPEN_MISSING, [0; 8], 100_000);
        assert_eq!(outcome, CallOutcome::Returned(ENOENT as u64));
        fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn guest_path_escape_is_rejected() {
        let root = temp_root("escape");
        let mut process = load_files(&["open"], &root);
        let base = process.config().load_base;
        // open("../../etc/passwd", O_RDONLY) from guest cwd "/".
        let outcome = process.call(
            base + OPEN_ARG,
            [base + 0x13e0, 0, 0, 0, 0, 0, 0, 0],
            100_000,
        );
        assert_eq!(outcome, CallOutcome::Returned(u64::MAX)); // -1
        let errno = process.read_u64(ERRNO_ADDRESS).expect("errno cell") as u32 as i32;
        assert_eq!(errno, EACCES);
        fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn guest_write_stdout_is_captured() {
        let root = temp_root("stdout");
        let mut process = load_files(&["write"], &root);
        let base = process.config().load_base;
        let outcome = process.call(base + WRITE_STDOUT, [0; 8], 100_000);
        assert_eq!(outcome, CallOutcome::Returned(10));
        assert_eq!(process.bridge().expect("bridge").stdout(), b"hi-stdout\n");
        fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn file_surface_direct_stub_calls() {
        let root = temp_root("surface");
        let mut process = load_files(&["open"], &root);
        let base = process.config().load_base;
        let stub = |process: &GuestProcess, name: &str| {
            process
                .bridge()
                .expect("bridge")
                .stub_address(name)
                .unwrap()
        };
        let call = |process: &mut GuestProcess, name: &str, args: [u64; 8]| {
            let address = stub(process, name);
            match process.call(address, args, 100_000) {
                CallOutcome::Returned(value) => value,
                other => panic!("{name} stub call failed: {other:?}"),
            }
        };
        // mkdir + openat(AT_FDCWD) + write + lseek + pread + fstat.
        // Guest strings: reuse 0x13c0 "nope.txt" as a plain filename.
        let name = base + 0x13c0;
        let buffer = base + 0x13a0;
        let fd = call(
            &mut process,
            "open",
            [name, 0o100 | 0o2, 0o644, 0, 0, 0, 0, 0], // O_CREAT|O_RDWR
        );
        assert!(fd >= 3, "new fd from 3, got {fd}");
        assert_eq!(
            call(
                &mut process,
                "write",
                [fd, base + 0x1380, 11, 0, 0, 0, 0, 0]
            ),
            11
        );
        assert_eq!(call(&mut process, "lseek", [fd, 6, 0, 0, 0, 0, 0, 0]), 6);
        assert_eq!(
            call(&mut process, "read", [fd, buffer, 5, 0, 0, 0, 0, 0]),
            5
        );
        assert_eq!(
            &process.read_u64(buffer).unwrap().to_le_bytes()[..5],
            b"files"
        );
        assert_eq!(
            call(&mut process, "pread", [fd, buffer, 5, 0, 0, 0, 0, 0]),
            5
        );
        assert_eq!(
            &process.read_u64(buffer).unwrap().to_le_bytes()[..5],
            b"hello"
        );
        // fstat: st_size at offset 48, st_mode at 16. Stat buffer at
        // 0x1200 so the 128-byte struct cannot overwrite the strings.
        let stat_buffer = base + 0x1200;
        assert_eq!(
            call(&mut process, "fstat", [fd, stat_buffer, 0, 0, 0, 0, 0, 0]),
            0
        );
        assert_eq!(process.read_u64(stat_buffer + 48).unwrap(), 11);
        let mode = process.read_u64(stat_buffer + 16).unwrap() as u32;
        assert_eq!(mode & 0o170_000, 0o100_000, "regular file mode");
        // dup + access + rename + unlink + close.
        let dup_fd = call(&mut process, "dup", [fd, 0, 0, 0, 0, 0, 0, 0]);
        assert!(dup_fd >= 3 && dup_fd != fd);
        assert_eq!(call(&mut process, "access", [name, 0, 0, 0, 0, 0, 0, 0]), 0);
        assert_eq!(
            call(&mut process, "close", [dup_fd, 0, 0, 0, 0, 0, 0, 0]),
            0
        );
        assert_eq!(call(&mut process, "close", [fd, 0, 0, 0, 0, 0, 0, 0]), 0);
        assert_eq!(
            call(&mut process, "close", [fd, 0, 0, 0, 0, 0, 0, 0]),
            u64::MAX,
            "double close is -1/EBADF"
        );
        assert_eq!(
            process.read_u64(ERRNO_ADDRESS).unwrap() as u32 as i32,
            EBADF
        );
        assert_eq!(call(&mut process, "unlink", [name, 0, 0, 0, 0, 0, 0, 0]), 0);
        assert!(!root.join("nope.txt").exists());
        // Environment + getcwd + sysconf (Bionic numbers).
        assert_eq!(
            call(&mut process, "sysconf", [39, 0, 0, 0, 0, 0, 0, 0]),
            4096
        );
        let cores = call(&mut process, "sysconf", [97, 0, 0, 0, 0, 0, 0, 0]);
        assert!(cores >= 1);
        assert_eq!(
            call(&mut process, "getcwd", [buffer, 64, 0, 0, 0, 0, 0, 0]),
            buffer
        );
        assert_eq!(
            process.read_u64(buffer).unwrap() as u16,
            u16::from_le_bytes(*b"/\0")
        );
        // getenv on a host-set variable returns its guest string.
        process
            .bridge_mut()
            .expect("bridge")
            .files_mut()
            .set_env("FF_TEST", "yes");
        // Write "FF_TEST\0" into guest memory via the write-side buffer:
        // reuse strcpy stub with source in a fresh allocation is overkill;
        // instead point getenv at a string we place through memcpy from
        // the ELF strings is not available, so use setenv/getenv pair
        // with the existing "FF" tag string at 0x1310 as the name.
        let tag = base + 0x1310; // "FF\0"
        let value = base + 0x1330; // "ok\0"
        assert_eq!(
            call(&mut process, "setenv", [tag, value, 1, 0, 0, 0, 0, 0]),
            0
        );
        let pointer = call(&mut process, "getenv", [tag, 0, 0, 0, 0, 0, 0, 0]);
        assert_ne!(pointer, 0);
        assert_eq!(
            process.read_u64(pointer).unwrap() as u32,
            u32::from_le_bytes(*b"ok\0\0")
        );
        assert_eq!(
            call(&mut process, "unsetenv", [tag, 0, 0, 0, 0, 0, 0, 0]),
            0
        );
        assert_eq!(call(&mut process, "getenv", [tag, 0, 0, 0, 0, 0, 0, 0]), 0);
        fs::remove_dir_all(&root).ok();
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
    fn stub_call(process: &mut GuestProcess, name: &str, args: [u64; 8]) -> u64 {
        let address = process
            .bridge()
            .expect("bridge")
            .stub_address(name)
            .unwrap_or_else(|| panic!("{name} registered"));
        match process.call(address, args, 1_000_000) {
            CallOutcome::Returned(value) => value,
            other => panic!("{name} stub call failed: {other:?}"),
        }
    }

    fn write_guest(process: &mut GuestProcess, address: u64, bytes: &[u8]) {
        process
            .interpreter_mut()
            .memory
            .write_bytes(address, bytes)
            .expect("write guest memory");
    }

    fn read_guest(process: &GuestProcess, address: u64, len: usize) -> Vec<u8> {
        let mut out = vec![0u8; len];
        process
            .interpreter()
            .memory
            .read_bytes(address, &mut out)
            .expect("read guest memory");
        out
    }

    fn load_minimal() -> GuestProcess {
        let elf = build_elf(&["malloc"]);
        GuestProcess::load_with_bridge(&elf, HostBridge::with_bionic_defaults_and_heap(1024 * 1024))
            .expect("guest ELF loads")
    }

    #[test]
    fn cooperative_pthread_create_join_and_exit() {
        let elf = build_elf(&["pthread_exit"]);
        let mut process = GuestProcess::load_with_bridge(
            &elf,
            HostBridge::with_bionic_defaults_and_heap(1024 * 1024),
        )
        .expect("loads");
        let base = process.config().load_base;
        let scratch = base + 0x1200;
        // create worker_add1(41); not run until join (cooperative).
        assert_eq!(
            stub_call(
                &mut process,
                "pthread_create",
                [scratch, 0, base + WORKER_ADD1, 41, 0, 0, 0, 0]
            ),
            0
        );
        let thread = process.read_u64(scratch).unwrap();
        assert!(thread > MAIN_THREAD_ID);
        assert_eq!(process.bridge().unwrap().state().pending_jobs(), 1);
        assert_eq!(
            stub_call(
                &mut process,
                "pthread_join",
                [thread, scratch + 8, 0, 0, 0, 0, 0, 0]
            ),
            0
        );
        assert_eq!(process.read_u64(scratch + 8).unwrap(), 42);
        // Double join and self-join are errors, not hangs.
        assert_eq!(
            stub_call(&mut process, "pthread_join", [thread, 0, 0, 0, 0, 0, 0, 0]),
            EINVAL as u64
        );
        assert_eq!(
            stub_call(
                &mut process,
                "pthread_join",
                [MAIN_THREAD_ID, 0, 0, 0, 0, 0, 0, 0]
            ),
            EDEADLK as u64
        );
        // pthread_exit retval reaches join.
        assert_eq!(
            stub_call(
                &mut process,
                "pthread_create",
                [scratch, 0, base + WORKER_EXIT77, 0, 0, 0, 0, 0]
            ),
            0
        );
        let thread = process.read_u64(scratch).unwrap();
        assert_eq!(
            stub_call(
                &mut process,
                "pthread_join",
                [thread, scratch + 8, 0, 0, 0, 0, 0, 0]
            ),
            0
        );
        assert_eq!(process.read_u64(scratch + 8).unwrap(), 77);
        // Detached job runs at sched_yield.
        assert_eq!(
            stub_call(
                &mut process,
                "pthread_create",
                [scratch, 0, base + WORKER_ADD1, 1, 0, 0, 0, 0]
            ),
            0
        );
        let thread = process.read_u64(scratch).unwrap();
        assert_eq!(
            stub_call(
                &mut process,
                "pthread_detach",
                [thread, 0, 0, 0, 0, 0, 0, 0]
            ),
            0
        );
        assert_eq!(stub_call(&mut process, "sched_yield", [0; 8]), 0);
        assert_eq!(process.bridge().unwrap().state().pending_jobs(), 0);
        assert_eq!(
            stub_call(&mut process, "pthread_self", [0; 8]),
            MAIN_THREAD_ID
        );
    }

    #[test]
    fn pthread_mutex_once_and_specific() {
        let mut process = load_minimal();
        let base = process.config().load_base;
        let scratch = base + 0x1200;
        let mutex = scratch;
        assert_eq!(
            stub_call(
                &mut process,
                "pthread_mutex_init",
                [mutex, 0, 0, 0, 0, 0, 0, 0]
            ),
            0
        );
        assert_eq!(
            stub_call(
                &mut process,
                "pthread_mutex_lock",
                [mutex, 0, 0, 0, 0, 0, 0, 0]
            ),
            0
        );
        // Non-recursive re-lock: EDEADLK, trylock: EBUSY.
        assert_eq!(
            stub_call(
                &mut process,
                "pthread_mutex_lock",
                [mutex, 0, 0, 0, 0, 0, 0, 0]
            ),
            EDEADLK as u64
        );
        assert_eq!(
            stub_call(
                &mut process,
                "pthread_mutex_trylock",
                [mutex, 0, 0, 0, 0, 0, 0, 0]
            ),
            EBUSY as u64
        );
        assert_eq!(
            stub_call(
                &mut process,
                "pthread_mutex_unlock",
                [mutex, 0, 0, 0, 0, 0, 0, 0]
            ),
            0
        );
        assert_eq!(
            stub_call(
                &mut process,
                "pthread_mutex_unlock",
                [mutex, 0, 0, 0, 0, 0, 0, 0]
            ),
            EPERM as u64
        );
        // pthread_once runs the guest init exactly once.
        let once = scratch + 16;
        write_guest(&mut process, once, &[0; 8]);
        write_guest(&mut process, base + 0x13b0, &[0; 8]);
        for _ in 0..3 {
            assert_eq!(
                stub_call(
                    &mut process,
                    "pthread_once",
                    [once, base + ONCE_INIT, 0, 0, 0, 0, 0, 0]
                ),
                0
            );
        }
        assert_eq!(process.read_u64(base + 0x13b0).unwrap() as u32, 1);
        // Key/specific roundtrip on the main job.
        assert_eq!(
            stub_call(
                &mut process,
                "pthread_key_create",
                [scratch + 24, 0, 0, 0, 0, 0, 0, 0]
            ),
            0
        );
        let key = u64::from(process.read_u64(scratch + 24).unwrap() as u32);
        assert_eq!(
            stub_call(
                &mut process,
                "pthread_setspecific",
                [key, 0x1234, 0, 0, 0, 0, 0, 0]
            ),
            0
        );
        assert_eq!(
            stub_call(
                &mut process,
                "pthread_getspecific",
                [key, 0, 0, 0, 0, 0, 0, 0]
            ),
            0x1234
        );
    }

    #[test]
    fn dlopen_dlsym_over_guest_and_system_libraries() {
        let mut process = load_minimal();
        let base = process.config().load_base;
        let scratch = base + 0x1200;
        process
            .bridge_mut()
            .unwrap()
            .register_guest_library("libfoo.so", vec![("worker".to_owned(), base + WORKER_ADD1)]);
        write_guest(&mut process, scratch, b"libfoo.so\0");
        write_guest(&mut process, scratch + 32, b"worker\0");
        write_guest(&mut process, scratch + 64, b"libmissing.so\0");
        write_guest(&mut process, scratch + 96, b"malloc\0");
        write_guest(&mut process, scratch + 128, b"libc.so\0");
        let handle = stub_call(&mut process, "dlopen", [scratch, 2, 0, 0, 0, 0, 0, 0]);
        assert_ne!(handle, 0);
        assert_eq!(
            stub_call(
                &mut process,
                "dlsym",
                [handle, scratch + 32, 0, 0, 0, 0, 0, 0]
            ),
            base + WORKER_ADD1
        );
        // System library symbols resolve to bridge stubs.
        let libc = stub_call(&mut process, "dlopen", [scratch + 128, 2, 0, 0, 0, 0, 0, 0]);
        assert_ne!(libc, 0);
        assert_eq!(
            stub_call(
                &mut process,
                "dlsym",
                [libc, scratch + 96, 0, 0, 0, 0, 0, 0]
            ),
            process.bridge().unwrap().stub_address("malloc").unwrap()
        );
        // Unknown library: NULL + dlerror message, then cleared.
        assert_eq!(
            stub_call(&mut process, "dlopen", [scratch + 64, 2, 0, 0, 0, 0, 0, 0]),
            0
        );
        let error = stub_call(&mut process, "dlerror", [0; 8]);
        assert_ne!(error, 0);
        let message = read_guest(&process, error, 64);
        assert!(String::from_utf8_lossy(&message).contains("libmissing.so"));
        assert_eq!(stub_call(&mut process, "dlerror", [0; 8]), 0);
        assert_eq!(
            stub_call(&mut process, "dlclose", [handle, 0, 0, 0, 0, 0, 0, 0]),
            0
        );
    }

    #[test]
    fn libc_formatting_conversion_rand_and_search() {
        let mut process = load_minimal();
        let base = process.config().load_base;
        let scratch = base + 0x1200;
        write_guest(&mut process, scratch + 128, b"n=%d s=%s\0");
        write_guest(&mut process, scratch + 160, b"ok\0");
        // snprintf truncates but returns the full length.
        let length = stub_call(
            &mut process,
            "snprintf",
            [scratch, 8, scratch + 128, 42, scratch + 160, 0, 0, 0],
        );
        assert_eq!(length, 9); // "n=42 s=ok"
        assert_eq!(&read_guest(&process, scratch, 8), b"n=42 s=\0");
        // strtol with endptr, atoi, strtod.
        write_guest(&mut process, scratch + 192, b"  -123abc\0");
        assert_eq!(
            stub_call(
                &mut process,
                "strtol",
                [scratch + 192, scratch + 224, 10, 0, 0, 0, 0, 0]
            ),
            (-123i64) as u64
        );
        assert_eq!(process.read_u64(scratch + 224).unwrap(), scratch + 192 + 6);
        write_guest(&mut process, scratch + 192, b"3.5x\0");
        let bits = stub_call(
            &mut process,
            "strtod",
            [scratch + 192, scratch + 224, 0, 0, 0, 0, 0, 0],
        );
        assert_eq!(f64::from_bits(bits), 3.5);
        // Deterministic documented LCG.
        stub_call(&mut process, "srand", [1, 0, 0, 0, 0, 0, 0, 0]);
        assert_eq!(stub_call(&mut process, "rand", [0; 8]), 16838);
        // ctype + string search.
        assert_eq!(
            stub_call(
                &mut process,
                "isalpha",
                [u64::from(b'Q'), 0, 0, 0, 0, 0, 0, 0]
            ),
            1
        );
        assert_eq!(
            stub_call(
                &mut process,
                "isdigit",
                [u64::from(b'Q'), 0, 0, 0, 0, 0, 0, 0]
            ),
            0
        );
        assert_eq!(
            stub_call(
                &mut process,
                "tolower",
                [u64::from(b'Q'), 0, 0, 0, 0, 0, 0, 0]
            ),
            u64::from(b'q')
        );
        write_guest(&mut process, scratch + 192, b"hello world\0");
        write_guest(&mut process, scratch + 224, b"wor\0");
        assert_eq!(
            stub_call(
                &mut process,
                "strstr",
                [scratch + 192, scratch + 224, 0, 0, 0, 0, 0, 0]
            ),
            scratch + 192 + 6
        );
        assert_eq!(
            stub_call(
                &mut process,
                "strrchr",
                [scratch + 192, u64::from(b'l'), 0, 0, 0, 0, 0, 0]
            ),
            scratch + 192 + 9
        );
        // strerror_r + perror to captured stderr.
        assert_eq!(
            stub_call(
                &mut process,
                "strerror_r",
                [ENOENT as u64, scratch, 64, 0, 0, 0, 0, 0]
            ),
            0
        );
        assert!(
            String::from_utf8_lossy(&read_guest(&process, scratch, 32)).starts_with("No such file")
        );
    }

    #[test]
    fn qsort_and_bsearch_with_guest_comparator() {
        let mut process = load_minimal();
        let base = process.config().load_base;
        let scratch = base + 0x1200;
        let values: [i32; 6] = [5, -1, 42, 7, 7, 0];
        let mut bytes = Vec::new();
        for value in values {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        write_guest(&mut process, scratch, &bytes);
        assert_eq!(
            stub_call(
                &mut process,
                "qsort",
                [scratch, 6, 4, base + CMP_INT, 0, 0, 0, 0]
            ),
            0
        );
        let sorted = read_guest(&process, scratch, 24);
        let mut got = Vec::new();
        for chunk in sorted.chunks_exact(4) {
            got.push(i32::from_le_bytes(chunk.try_into().unwrap()));
        }
        assert_eq!(got, vec![-1, 0, 5, 7, 7, 42]);
        write_guest(&mut process, scratch + 64, &42i32.to_le_bytes());
        assert_eq!(
            stub_call(
                &mut process,
                "bsearch",
                [scratch + 64, scratch, 6, 4, base + CMP_INT, 0, 0, 0]
            ),
            scratch + 20
        );
        write_guest(&mut process, scratch + 64, &99i32.to_le_bytes());
        assert_eq!(
            stub_call(
                &mut process,
                "bsearch",
                [scratch + 64, scratch, 6, 4, base + CMP_INT, 0, 0, 0]
            ),
            0
        );
    }
}
