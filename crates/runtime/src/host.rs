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
//!
//! `libandroid` is a host-backed model: `AAssetManager` reads real
//! `assets/` entries from an APK the host supplied
//! ([`HostBridge::set_assets_apk`]) or a host directory
//! ([`HostBridge::set_assets_dir`]); `AConfiguration` is a configurable
//! value object; `ALooper`/`AInputQueue` deliver events the host
//! injects ([`HostBridge::inject_looper_event`],
//! [`HostBridge::inject_touch_event`], [`HostBridge::inject_key_event`])
//! — there is no real Android event source yet. Audio (OpenSL ES
//! buffer queues and AAudio) is a *capture* backend: PCM the guest
//! enqueues/writes is counted and retained for inspection
//! ([`HostBridge::audio_capture`]) and buffer callbacks fire, but
//! nothing is played to a device until a PipeWire/ALSA backend lands;
//! we do not pretend it sounds. `libz` is real: CRC32/Adler32 plus
//! DEFLATE via `flate2` (already a workspace dependency).
//!
//! C++ ABI (`__cxa_*`): `__cxa_atexit`/`atexit`/`on_exit` destructors
//! really run, in reverse registration order, on guest `exit` (not on
//! `_exit`); `__cxa_finalize(dso)` runs that DSO's destructors (all of
//! them for a null `dso`). `__dso_handle` and `__stack_chk_guard` are
//! data symbols resolving to guest cells next to the `errno` cell; the
//! canary is a per-process nonzero value with a zero low byte, and
//! `__stack_chk_fail` aborts with a recorded message instead of
//! returning into corrupted code. `operator new/delete` run on the
//! guest heap, `__cxa_guard_*` implement single-threaded local-static
//! guards, and exception allocation/`begin_catch`/`end_catch` keep a
//! documented minimal model — but there is no unwinder: `__cxa_throw`,
//! `__cxa_rethrow` and `_Unwind_*` are explicit recorded errors, never
//! a faked catch. System properties are a configurable map
//! ([`HostBridge::set_system_property`]) with model defaults, not a
//! spoofed device identity.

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
/// Guest cell the `__dso_handle` data symbol resolves to. Its value is
/// its own address; identity is all `__cxa_atexit` needs.
pub const DSO_HANDLE_ADDRESS: u64 = ERRNO_ADDRESS + 0x10;
/// Guest cell the `__stack_chk_guard` data symbol resolves to, holding
/// the per-process stack canary (nonzero, zero low byte).
pub const STACK_CHK_GUARD_ADDRESS: u64 = ERRNO_ADDRESS + 0x18;

// Linux/Android errno values used by the file/environment builtins.
pub const ENOENT: i32 = 2;
pub const EIO: i32 = 5;
pub const EBADF: i32 = 9;
pub const EACCES: i32 = 13;
pub const EEXIST: i32 = 17;
pub const ENOTDIR: i32 = 20;
pub const EISDIR: i32 = 21;
pub const EAGAIN: i32 = 11;
pub const ENOMEM: i32 = 12;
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AtexitKind {
    /// `__cxa_atexit(func, arg, dso)`: call `func(arg)`.
    Cxa,
    /// `atexit(func)`: call `func()`.
    Plain,
    /// `on_exit(func, arg)`: call `func(status, arg)`.
    OnExit,
    /// `at_quick_exit(func)`: only run by `quick_exit`.
    Quick,
}

#[derive(Debug, Clone, Copy)]
struct AtexitEntry {
    func: u64,
    arg: u64,
    dso: u64,
    kind: AtexitKind,
}

/// Minimal C++ exception model: allocation and catch bookkeeping are
/// real, unwinding is not (see module docs).
#[derive(Debug, Clone, Copy)]
struct ExceptionState {
    object: u64,
    type_info: u64,
    destructor: u64,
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
    android: AndroidState,
    atexit_handlers: Vec<AtexitEntry>,
    thread_atexit_handlers: Vec<AtexitEntry>,
    abort_message: Option<String>,
    system_properties: HashMap<String, String>,
    property_handles: HashMap<u64, String>,
    property_handle_by_name: HashMap<String, u64>,
    semaphores: HashMap<u64, i32>,
    pthread_attrs: HashMap<u64, [u64; 4]>,
    current_exception: Option<ExceptionState>,
    uncaught_exceptions: u64,
    prctl_name: Option<String>,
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
            android: AndroidState::default(),
            atexit_handlers: Vec::new(),
            thread_atexit_handlers: Vec::new(),
            abort_message: None,
            // Model defaults: the API surface this runtime claims and
            // the guest ABI. No device identity is fabricated.
            system_properties: HashMap::from([
                ("ro.build.version.sdk".to_owned(), "34".to_owned()),
                ("ro.product.cpu.abi".to_owned(), "arm64-v8a".to_owned()),
                (
                    "ro.product.cpu.abilist".to_owned(),
                    "arm64-v8a,armeabi-v7a,armeabi".to_owned(),
                ),
            ]),
            property_handles: HashMap::new(),
            property_handle_by_name: HashMap::new(),
            semaphores: HashMap::new(),
            pthread_attrs: HashMap::new(),
            current_exception: None,
            uncaught_exceptions: 0,
            prctl_name: None,
        }
    }
}

impl BridgeState {
    /// Id of the job currently executing (main = [`MAIN_THREAD_ID`]).
    #[must_use]
    pub fn current_thread(&self) -> u64 {
        self.current_thread
    }

    /// Destructors registered with `__cxa_atexit`/`atexit`/`on_exit`
    /// and not yet run.
    #[must_use]
    pub fn pending_atexit(&self) -> usize {
        self.atexit_handlers.len()
    }

    /// Last message passed to `android_set_abort_message`, if any.
    #[must_use]
    pub fn abort_message(&self) -> Option<&str> {
        self.abort_message.as_deref()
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
    /// deliberately not registered. Also `libandroid` (assets,
    /// configuration, looper, input), OpenSL ES + AAudio capture
    /// backends and `libz` (module docs).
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
            ("_exit", builtin_exit_immediate),
            ("_Exit", builtin_exit_immediate),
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
            ("pthread_attr_init", builtin_pthread_attr_init),
            ("pthread_attr_destroy", builtin_pthread_attr_destroy),
            ("pthread_attr_setdetachstate", builtin_pthread_attr_set0),
            ("pthread_attr_setstacksize", builtin_pthread_attr_set1),
            ("pthread_attr_setguardsize", builtin_pthread_attr_set2),
            ("pthread_attr_setscope", builtin_pthread_attr_set3),
            ("pthread_attr_getdetachstate", builtin_pthread_attr_get0),
            ("pthread_attr_getstacksize", builtin_pthread_attr_get1),
            ("pthread_attr_getguardsize", builtin_pthread_attr_get2),
            ("pthread_attr_getscope", builtin_pthread_attr_get3),
            ("pthread_attr_setstackaddr", builtin_pthread_attr_noop),
            (
                "pthread_attr_getstackaddr",
                builtin_pthread_attr_getstackaddr,
            ),
            ("pthread_attr_setinheritsched", builtin_pthread_attr_noop),
            ("pthread_attr_setschedpolicy", builtin_pthread_attr_noop),
            ("pthread_attr_setschedparam", builtin_pthread_attr_noop),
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
            // C++ ABI / process teardown (module docs).
            ("__cxa_atexit", builtin_cxa_atexit),
            ("__cxa_finalize", builtin_cxa_finalize),
            ("__cxa_thread_atexit_impl", builtin_cxa_thread_atexit),
            ("atexit", builtin_atexit),
            ("on_exit", builtin_on_exit),
            ("at_quick_exit", builtin_at_quick_exit),
            ("quick_exit", builtin_quick_exit),
            ("__stack_chk_fail", builtin_stack_chk_fail),
            ("__stack_chk_fail_local", builtin_stack_chk_fail),
            ("__cxa_pure_virtual", builtin_cxa_pure_virtual),
            ("__cxa_deleted_virtual", builtin_cxa_pure_virtual),
            ("__cxa_allocate_exception", builtin_cxa_allocate_exception),
            ("__cxa_free_exception", builtin_cxa_free_exception),
            ("__cxa_throw", builtin_cxa_throw),
            ("__cxa_rethrow", builtin_cxa_rethrow),
            ("__cxa_begin_catch", builtin_cxa_begin_catch),
            ("__cxa_end_catch", builtin_cxa_end_catch),
            ("__cxa_get_exception_ptr", builtin_cxa_get_exception_ptr),
            ("__cxa_uncaught_exceptions", builtin_cxa_uncaught),
            ("__cxa_current_exception_type", builtin_cxa_current_type),
            ("_Unwind_Resume", builtin_unwind_unsupported),
            ("_Unwind_RaiseException", builtin_unwind_unsupported),
            ("_Unwind_DeleteException", builtin_unwind_delete),
            ("__gxx_personality_v0", builtin_gxx_personality),
            ("__cxa_guard_acquire", builtin_cxa_guard_acquire),
            ("__cxa_guard_release", builtin_cxa_guard_release),
            ("__cxa_guard_abort", builtin_cxa_guard_abort),
            ("_Znwm", builtin_operator_new),
            ("_Znam", builtin_operator_new),
            ("_ZnwmRKSt9nothrow_t", builtin_operator_new_nothrow),
            ("_ZnamRKSt9nothrow_t", builtin_operator_new_nothrow),
            ("_ZnwmSt11align_val_t", builtin_operator_new_aligned),
            ("_ZnamSt11align_val_t", builtin_operator_new_aligned),
            ("_ZdlPv", builtin_operator_delete),
            ("_ZdaPv", builtin_operator_delete),
            ("_ZdlPvm", builtin_operator_delete),
            ("_ZdaPvm", builtin_operator_delete),
            ("_ZdlPvSt11align_val_t", builtin_operator_delete_aligned),
            ("_ZdaPvSt11align_val_t", builtin_operator_delete_aligned),
            ("_ZdlPvmSt11align_val_t", builtin_operator_delete_aligned),
            ("_ZdaPvmSt11align_val_t", builtin_operator_delete_aligned),
            // Android / Linux miscellany probed at startup.
            ("__system_property_get", builtin_system_property_get),
            ("__system_property_find", builtin_system_property_find),
            ("__system_property_read", builtin_system_property_read),
            ("__android_log_vprint", builtin_android_log_vprint),
            ("__android_log_assert", builtin_android_log_assert),
            (
                "android_set_abort_message",
                builtin_android_set_abort_message,
            ),
            ("getauxval", builtin_getauxval),
            ("prctl", builtin_prctl),
            ("mallopt", builtin_mallopt),
            ("malloc_trim", builtin_malloc_trim),
            ("malloc_usable_size", builtin_malloc_usable_size),
            ("sem_init", builtin_sem_init),
            ("sem_destroy", builtin_sem_destroy),
            ("sem_post", builtin_sem_post),
            ("sem_wait", builtin_sem_wait),
            ("sem_trywait", builtin_sem_trywait),
            ("sem_timedwait", builtin_sem_trywait),
            ("sem_getvalue", builtin_sem_getvalue),
            // libandroid: assets / configuration / looper / input.
            ("AAssetManager_fromJava", builtin_asset_manager_from_java),
            ("AAssetManager_open", builtin_asset_manager_open),
            ("AAsset_read", builtin_asset_read),
            ("AAsset_seek", builtin_asset_seek),
            ("AAsset_seek64", builtin_asset_seek),
            ("AAsset_getLength", builtin_asset_get_length),
            ("AAsset_getLength64", builtin_asset_get_length),
            ("AAsset_getRemainingLength", builtin_asset_get_remaining),
            ("AAsset_getRemainingLength64", builtin_asset_get_remaining),
            ("AAsset_getBuffer", builtin_asset_get_buffer),
            ("AAsset_close", builtin_asset_close),
            ("AAsset_isAllocated", builtin_asset_is_allocated),
            ("AAsset_openFileDescriptor", builtin_asset_open_fd),
            ("AAsset_openFileDescriptor64", builtin_asset_open_fd),
            ("AConfiguration_new", builtin_config_new),
            ("AConfiguration_delete", builtin_config_delete),
            (
                "AConfiguration_fromAssetManager",
                builtin_config_from_asset_manager,
            ),
            ("AConfiguration_copy", builtin_config_copy),
            ("AConfiguration_setLanguage", builtin_config_set_language),
            ("AConfiguration_getLanguage", builtin_config_get_language),
            ("AConfiguration_setCountry", builtin_config_set_country),
            ("AConfiguration_getCountry", builtin_config_get_country),
            ("AConfiguration_setDensity", builtin_config_set_density),
            ("AConfiguration_getDensity", builtin_config_get_density),
            (
                "AConfiguration_setOrientation",
                builtin_config_set_orientation,
            ),
            (
                "AConfiguration_getOrientation",
                builtin_config_get_orientation,
            ),
            (
                "AConfiguration_setScreenSize",
                builtin_config_set_screen_size,
            ),
            (
                "AConfiguration_getScreenSize",
                builtin_config_get_screen_size,
            ),
            (
                "AConfiguration_setScreenLong",
                builtin_config_set_screen_long,
            ),
            (
                "AConfiguration_getScreenLong",
                builtin_config_get_screen_long,
            ),
            ("AConfiguration_setSdkVersion", builtin_config_set_sdk),
            ("AConfiguration_getSdkVersion", builtin_config_get_sdk),
            ("AConfiguration_setMcc", builtin_config_set_mcc),
            ("AConfiguration_getMcc", builtin_config_get_mcc),
            ("AConfiguration_setMnc", builtin_config_set_mnc),
            ("AConfiguration_getMnc", builtin_config_get_mnc),
            ("ALooper_prepare", builtin_looper_prepare),
            ("ALooper_forThread", builtin_looper_for_thread),
            ("ALooper_acquire", builtin_looper_acquire),
            ("ALooper_release", builtin_looper_release),
            ("ALooper_pollOnce", builtin_looper_poll),
            ("ALooper_pollAll", builtin_looper_poll),
            ("ALooper_addFd", builtin_looper_add_fd),
            ("ALooper_removeFd", builtin_looper_remove_fd),
            ("ALooper_wake", builtin_looper_wake),
            ("AInputQueue_attachLooper", builtin_input_attach_looper),
            ("AInputQueue_detachLooper", builtin_input_detach_looper),
            ("AInputQueue_hasEvents", builtin_input_has_events),
            ("AInputQueue_getEvent", builtin_input_get_event),
            ("AInputQueue_preDispatchEvent", builtin_input_pre_dispatch),
            ("AInputQueue_finishEvent", builtin_input_finish_event),
            ("AInputEvent_getType", builtin_input_event_type),
            ("AInputEvent_getDeviceId", builtin_input_event_device),
            ("AInputEvent_getSource", builtin_input_event_source),
            ("AKeyEvent_getAction", builtin_key_action),
            ("AKeyEvent_getKeyCode", builtin_key_code),
            ("AKeyEvent_getMetaState", builtin_key_meta),
            ("AKeyEvent_getRepeatCount", builtin_key_repeat),
            ("AKeyEvent_getDownTime", builtin_event_down_time),
            ("AKeyEvent_getEventTime", builtin_event_time),
            ("AMotionEvent_getAction", builtin_motion_action),
            ("AMotionEvent_getPointerCount", builtin_motion_pointer_count),
            ("AMotionEvent_getPointerId", builtin_motion_pointer_id),
            ("AMotionEvent_getX", builtin_motion_x),
            ("AMotionEvent_getY", builtin_motion_y),
            ("AMotionEvent_getRawX", builtin_motion_x),
            ("AMotionEvent_getRawY", builtin_motion_y),
            ("AMotionEvent_getPressure", builtin_motion_pressure),
            ("AMotionEvent_getSize", builtin_motion_size),
            ("AMotionEvent_getDownTime", builtin_event_down_time),
            ("AMotionEvent_getEventTime", builtin_event_time),
            // OpenSL ES capture backend. IID symbols are never called;
            // their stub addresses identify interfaces in GetInterface.
            ("slCreateEngine", builtin_sl_create_engine),
            ("SL_IID_ENGINE", builtin_iid_marker),
            ("SL_IID_PLAY", builtin_iid_marker),
            ("SL_IID_BUFFERQUEUE", builtin_iid_marker),
            ("SL_IID_ANDROIDSIMPLEBUFFERQUEUE", builtin_iid_marker),
            ("SL_IID_VOLUME", builtin_iid_marker),
            ("SL_IID_RECORD", builtin_iid_marker),
            ("sl_object_realize", builtin_sl_object_realize),
            ("sl_object_resume", builtin_sl_object_resume),
            ("sl_object_get_state", builtin_sl_object_get_state),
            ("sl_object_get_interface", builtin_sl_object_get_interface),
            (
                "sl_object_register_callback",
                builtin_sl_object_register_callback,
            ),
            ("sl_object_abort_async", builtin_sl_object_abort_async),
            ("sl_object_destroy", builtin_sl_object_destroy),
            ("sl_object_set_priority", builtin_sl_object_set_priority),
            ("sl_object_get_priority", builtin_sl_object_get_priority),
            ("sl_object_set_loss_of_control", builtin_sl_object_set_loss),
            (
                "sl_engine_create_audio_player",
                builtin_sl_create_audio_player,
            ),
            ("sl_engine_create_output_mix", builtin_sl_create_output_mix),
            ("sl_engine_unsupported", builtin_sl_unsupported),
            ("sl_play_set_state", builtin_sl_play_set_state),
            ("sl_play_get_state", builtin_sl_play_get_state),
            ("sl_play_get_duration", builtin_sl_play_get_duration),
            ("sl_play_get_position", builtin_sl_play_get_position),
            (
                "sl_play_register_callback",
                builtin_sl_play_register_callback,
            ),
            (
                "sl_play_set_callback_mask",
                builtin_sl_play_set_callback_mask,
            ),
            (
                "sl_play_get_callback_mask",
                builtin_sl_play_get_callback_mask,
            ),
            ("sl_play_set_marker", builtin_sl_play_set_marker),
            ("sl_play_clear_marker", builtin_sl_play_clear_marker),
            ("sl_play_get_marker", builtin_sl_play_get_marker),
            (
                "sl_play_set_position_period",
                builtin_sl_play_set_position_period,
            ),
            (
                "sl_play_get_position_period",
                builtin_sl_play_get_position_period,
            ),
            ("sl_buffer_queue_enqueue", builtin_sl_bq_enqueue),
            ("sl_buffer_queue_clear", builtin_sl_bq_clear),
            ("sl_buffer_queue_get_state", builtin_sl_bq_get_state),
            (
                "sl_buffer_queue_register_callback",
                builtin_sl_bq_register_callback,
            ),
            ("sl_volume_set_level", builtin_sl_volume_set_level),
            ("sl_volume_get_level", builtin_sl_volume_get_level),
            ("sl_volume_get_max", builtin_sl_volume_get_max),
            ("sl_volume_set_mute", builtin_sl_volume_set_mute),
            ("sl_volume_get_mute", builtin_sl_volume_get_mute),
            ("sl_volume_enable_stereo", builtin_sl_volume_enable_stereo),
            ("sl_volume_is_stereo", builtin_sl_volume_is_stereo),
            ("sl_volume_set_stereo", builtin_sl_volume_set_stereo),
            ("sl_volume_get_stereo", builtin_sl_volume_get_stereo),
            // AAudio capture backend.
            ("AAudio_createStreamBuilder", builtin_aaudio_create_builder),
            (
                "AAudioStreamBuilder_setDirection",
                builtin_aaudio_set_direction,
            ),
            ("AAudioStreamBuilder_setFormat", builtin_aaudio_set_format),
            (
                "AAudioStreamBuilder_setSampleRate",
                builtin_aaudio_set_sample_rate,
            ),
            (
                "AAudioStreamBuilder_setChannelCount",
                builtin_aaudio_set_channels,
            ),
            (
                "AAudioStreamBuilder_setSharingMode",
                builtin_aaudio_set_noop,
            ),
            (
                "AAudioStreamBuilder_setPerformanceMode",
                builtin_aaudio_set_noop,
            ),
            (
                "AAudioStreamBuilder_setBufferCapacityInFrames",
                builtin_aaudio_set_noop,
            ),
            (
                "AAudioStreamBuilder_setFramesPerDataCallback",
                builtin_aaudio_set_noop,
            ),
            (
                "AAudioStreamBuilder_setDataCallback",
                builtin_aaudio_set_data_callback,
            ),
            (
                "AAudioStreamBuilder_setErrorCallback",
                builtin_aaudio_set_noop,
            ),
            ("AAudioStreamBuilder_openStream", builtin_aaudio_open_stream),
            ("AAudioStreamBuilder_delete", builtin_aaudio_delete_builder),
            ("AAudioStream_write", builtin_aaudio_write),
            ("AAudioStream_read", builtin_aaudio_read),
            ("AAudioStream_requestStart", builtin_aaudio_request_start),
            ("AAudioStream_requestPause", builtin_aaudio_request_pause),
            ("AAudioStream_requestFlush", builtin_aaudio_request_flush),
            ("AAudioStream_requestStop", builtin_aaudio_request_stop),
            ("AAudioStream_close", builtin_aaudio_close),
            ("AAudioStream_getState", builtin_aaudio_get_state),
            ("AAudioStream_getSampleRate", builtin_aaudio_get_sample_rate),
            ("AAudioStream_getChannelCount", builtin_aaudio_get_channels),
            ("AAudioStream_getFormat", builtin_aaudio_get_format),
            (
                "AAudioStream_getBufferCapacityInFrames",
                builtin_aaudio_get_capacity,
            ),
            (
                "AAudioStream_getBufferSizeInFrames",
                builtin_aaudio_get_capacity,
            ),
            ("AAudioStream_getFramesPerBurst", builtin_aaudio_get_burst),
            (
                "AAudioStream_getFramesWritten",
                builtin_aaudio_get_frames_written,
            ),
            ("AAudioStream_getFramesRead", builtin_aaudio_get_frames_read),
            ("AAudioStream_waitForStateChange", builtin_aaudio_wait_state),
            // libz.
            ("crc32", builtin_crc32),
            ("crc32_combine", builtin_crc32_combine),
            ("adler32", builtin_adler32),
            ("adler32_combine", builtin_adler32_combine),
            ("compress", builtin_compress),
            ("compress2", builtin_compress2),
            ("compressBound", builtin_compress_bound),
            ("uncompress", builtin_uncompress),
            ("deflateInit_", builtin_deflate_init),
            ("deflateInit2_", builtin_deflate_init2),
            ("deflate", builtin_deflate),
            ("deflateEnd", builtin_deflate_end),
            ("deflateReset", builtin_deflate_reset),
            ("inflateInit_", builtin_inflate_init),
            ("inflateInit2_", builtin_inflate_init2),
            ("inflate", builtin_inflate),
            ("inflateEnd", builtin_inflate_end),
            ("inflateReset", builtin_inflate_reset),
            ("zlibVersion", builtin_zlib_version),
            ("zError", builtin_zerror),
        ];
        for (name, handler) in builtins {
            // Fresh bridge: registration cannot fail.
            let _ = self.register(name, Box::new(*handler));
        }
        // Data symbols resolve to guest cells, not stubs (see
        // DSO_HANDLE_ADDRESS / STACK_CHK_GUARD_ADDRESS).
        self.state
            .stub_by_name
            .insert("__dso_handle".to_owned(), DSO_HANDLE_ADDRESS);
        self.state
            .stub_by_name
            .insert("__stack_chk_guard".to_owned(), STACK_CHK_GUARD_ADDRESS);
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

    /// Guest address for a registered name, if any: the stub slot for
    /// functions, the guest cell for data symbols (`__dso_handle`,
    /// `__stack_chk_guard`).
    #[must_use]
    pub fn stub_address(&self, name: &str) -> Option<u64> {
        self.state.stub_by_name.get(name).copied()
    }

    /// Set a system property served by `__system_property_get/find`.
    /// This is runtime configuration (API level, ABI), not a spoofed
    /// device identity.
    pub fn set_system_property(&mut self, name: &str, value: &str) {
        self.state
            .system_properties
            .insert(name.to_owned(), value.to_owned());
    }

    #[must_use]
    pub fn system_property(&self, name: &str) -> Option<&str> {
        self.state.system_properties.get(name).map(String::as_str)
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

    /// Supply the APK whose `assets/` entries back `AAssetManager`
    /// (parsed with `ff-apk-parser`; entries are extracted host-side,
    /// unsafe paths skipped). Replaces any previous asset source.
    pub fn set_assets_apk(&mut self, apk_bytes: Vec<u8>) -> HostResult<usize> {
        let archive = ff_apk_parser::ApkArchive::from_bytes(apk_bytes)
            .map_err(|error| HostError::new(format!("asset APK: {error}")))?;
        let mut assets = HashMap::new();
        for entry in archive.entries() {
            if entry.is_directory() || entry.has_unsafe_path() {
                continue;
            }
            if let Some(name) = entry.name.strip_prefix("assets/") {
                if !name.is_empty() {
                    let data = archive.extract_entry(entry).map_err(|error| {
                        HostError::new(format!("asset {}: {error}", entry.name))
                    })?;
                    assets.insert(name.to_owned(), data);
                }
            }
        }
        let count = assets.len();
        self.state.android.assets = assets;
        Ok(count)
    }

    /// Supply a host directory whose files (recursively, `/`-separated
    /// relative names) back `AAssetManager`.
    pub fn set_assets_dir(&mut self, root: impl AsRef<Path>) -> HostResult<usize> {
        fn walk(dir: &Path, base: &Path, out: &mut HashMap<String, Vec<u8>>) -> HostResult<()> {
            for entry in fs::read_dir(dir).map_err(|e| HostError::new(e.to_string()))? {
                let entry = entry.map_err(|e| HostError::new(e.to_string()))?;
                let path = entry.path();
                if path.is_dir() {
                    walk(&path, base, out)?;
                } else if let Ok(relative) = path.strip_prefix(base) {
                    let name = relative
                        .components()
                        .map(|c| c.as_os_str().to_string_lossy().into_owned())
                        .collect::<Vec<_>>()
                        .join("/");
                    out.insert(
                        name,
                        fs::read(&path).map_err(|e| HostError::new(e.to_string()))?,
                    );
                }
            }
            Ok(())
        }
        let root = root.as_ref();
        let mut assets = HashMap::new();
        walk(root, root, &mut assets)?;
        let count = assets.len();
        self.state.android.assets = assets;
        Ok(count)
    }

    /// Asset names currently available to `AAssetManager_open`.
    #[must_use]
    pub fn asset_names(&self) -> Vec<&str> {
        let mut names: Vec<&str> = self
            .state
            .android
            .assets
            .keys()
            .map(String::as_str)
            .collect();
        names.sort_unstable();
        names
    }

    /// Set the model `AConfiguration` values (defaults: en/US,
    /// 320 dpi, portrait, normal screen, SDK 34).
    pub fn set_configuration(&mut self, config: GuestConfiguration) {
        self.state.android.configuration = config;
    }

    #[must_use]
    pub fn configuration(&self) -> &GuestConfiguration {
        &self.state.android.configuration
    }

    /// Queue an `ALooper` event for the next `pollOnce`/`pollAll`.
    pub fn inject_looper_event(&mut self, ident: i32, fd: i32, events: i32, data: u64) {
        self.state.android.looper_events.push_back(LooperEvent {
            ident,
            fd,
            events,
            data,
        });
    }

    /// Queue a touch event for `AInputQueue_getEvent` (action uses
    /// `AMOTION_EVENT_ACTION_*` values: 0 down, 1 up, 2 move).
    pub fn inject_touch_event(&mut self, action: i32, x: f32, y: f32, pointer_id: i32) {
        let now = self.state.android.next_event_time();
        self.state.android.input_events.push_back(GuestInputEvent {
            kind: AINPUT_EVENT_TYPE_MOTION,
            action,
            x,
            y,
            pointer_id,
            key_code: 0,
            meta_state: 0,
            repeat_count: 0,
            down_time: now,
            event_time: now,
        });
    }

    /// Queue a key event (action: 0 down, 1 up; Android key codes).
    pub fn inject_key_event(&mut self, action: i32, key_code: i32, meta_state: i32) {
        let now = self.state.android.next_event_time();
        self.state.android.input_events.push_back(GuestInputEvent {
            kind: AINPUT_EVENT_TYPE_KEY,
            action,
            x: 0.0,
            y: 0.0,
            pointer_id: 0,
            key_code,
            meta_state,
            repeat_count: 0,
            down_time: now,
            event_time: now,
        });
    }

    /// Input events queued but not yet consumed by the guest.
    #[must_use]
    pub fn pending_input_events(&self) -> usize {
        self.state.android.input_events.len()
    }

    /// PCM captured by the OpenSL ES / AAudio capture backends.
    #[must_use]
    pub fn audio_capture(&self) -> &AudioCapture {
        &self.state.android.audio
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
        // errno cell page right after the stub page; the __dso_handle
        // and __stack_chk_guard cells share it.
        memory
            .map(ERRNO_ADDRESS, 4096, Permissions::RW)
            .map_err(GuestError::Memory)?;
        memory
            .write_int(DSO_HANDLE_ADDRESS, 8, DSO_HANDLE_ADDRESS)
            .map_err(GuestError::Memory)?;
        // Per-process canary: nonzero, zero low byte (Bionic style, so
        // a string overwrite stops at the NUL). Not cryptographic.
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0x9e37_79b9_7f4a_7c15, |d| d.as_nanos() as u64);
        let canary =
            (nanos ^ (u64::from(std::process::id()) << 32) ^ 0x9e37_79b9_7f4a_7c15) & !0xff;
        memory
            .write_int(
                STACK_CHK_GUARD_ADDRESS,
                8,
                if canary == 0 {
                    0x9e37_79b9_7f4a_7c00
                } else {
                    canary
                },
            )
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

/// Record an abort in the Android log (with the
/// `android_set_abort_message` text when set) and stop the process.
/// Destructors do not run on abort, per C semantics.
fn guest_abort(context: &mut HostContext<'_>, reason: &str) -> HostReturn {
    let message = match &context.state.abort_message {
        Some(text) => format!("{reason}: {text}"),
        None => reason.to_owned(),
    };
    context
        .log
        .android_log_print(LogPriority::Fatal, "ff-runtime", &message);
    context.exit(ABORT_EXIT_CODE);
    HostReturn::from(0u64)
}

#[allow(clippy::unnecessary_wraps)] // uniform handler signature
fn builtin_abort(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    Ok(guest_abort(context, "guest abort()"))
}

/// Run registered destructors in reverse order. `dso` filters to one
/// DSO (`None` = all, the `exit` path); `quick` selects the
/// `at_quick_exit` list instead of the normal one. Entries registered
/// by a running destructor are picked up by the loop, as in libc.
/// A destructor calling `exit`/`abort` stops the process via
/// `state.process_exit`, which dispatch honours over the error.
fn run_atexit_handlers(
    context: &mut HostContext<'_>,
    dso: Option<u64>,
    status: i32,
    quick: bool,
) -> HostResult<()> {
    loop {
        let index = context.state.atexit_handlers.iter().rposition(|entry| {
            (entry.kind == AtexitKind::Quick) == quick && dso.map_or(true, |want| entry.dso == want)
        });
        let Some(index) = index else { return Ok(()) };
        let entry = context.state.atexit_handlers.remove(index);
        let args = match entry.kind {
            AtexitKind::Cxa | AtexitKind::Quick => [entry.arg, 0, 0, 0, 0, 0, 0, 0],
            AtexitKind::Plain => [0; 8],
            AtexitKind::OnExit => [i64::from(status) as u64, entry.arg, 0, 0, 0, 0, 0, 0],
        };
        // at_quick_exit handlers take no argument either.
        let args = if entry.kind == AtexitKind::Quick {
            [0; 8]
        } else {
            args
        };
        context.call_guest(entry.func, args)?;
    }
}

/// `exit(status)`: run `__cxa_atexit`/`atexit`/`on_exit` destructors
/// in reverse registration order, then stop with `status`.
fn builtin_exit(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let status = context.arg(0) as i32;
    run_atexit_handlers(context, None, status, false)?;
    context.exit(status);
    Ok(0u64.into())
}

/// `_exit`/`_Exit`: stop immediately, no destructors.
#[allow(clippy::unnecessary_wraps)] // uniform handler signature
fn builtin_exit_immediate(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    context.exit(context.arg(0) as i32);
    Ok(0u64.into())
}

/// `quick_exit(status)`: run only `at_quick_exit` handlers.
fn builtin_quick_exit(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let status = context.arg(0) as i32;
    run_atexit_handlers(context, None, status, true)?;
    context.exit(status);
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
// C++ ABI, system properties and startup miscellany. See module docs
// for the exception model: allocation/catch bookkeeping is real,
// unwinding is an explicit error, never a faked catch.
// ---------------------------------------------------------------------------

#[allow(clippy::unnecessary_wraps)] // uniform handler signature
fn register_atexit(
    context: &mut HostContext<'_>,
    func: u64,
    arg: u64,
    dso: u64,
    kind: AtexitKind,
) -> HostResult<HostReturn> {
    if func == 0 {
        return Ok(HostReturn::from(-1i64));
    }
    context.state.atexit_handlers.push(AtexitEntry {
        func,
        arg,
        dso,
        kind,
    });
    Ok(0i64.into())
}

fn builtin_cxa_atexit(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    register_atexit(
        context,
        context.arg(0),
        context.arg(1),
        context.arg(2),
        AtexitKind::Cxa,
    )
}

fn builtin_atexit(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    register_atexit(context, context.arg(0), 0, 0, AtexitKind::Plain)
}

fn builtin_on_exit(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    register_atexit(
        context,
        context.arg(0),
        context.arg(1),
        0,
        AtexitKind::OnExit,
    )
}

fn builtin_at_quick_exit(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    register_atexit(context, context.arg(0), 0, 0, AtexitKind::Quick)
}

/// `__cxa_finalize(dso)`: run destructors registered for `dso` in
/// reverse order; a null `dso` runs all of them.
fn builtin_cxa_finalize(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let dso = context.arg(0);
    run_atexit_handlers(context, if dso == 0 { None } else { Some(dso) }, 0, false)?;
    Ok(0u64.into())
}

/// `__cxa_thread_atexit_impl(func, obj, dso)`: thread-local destructor,
/// run when the guest thread exits (`pthread_exit` / job completion
/// drain in `run_job`).
#[allow(clippy::unnecessary_wraps)] // uniform handler signature
fn builtin_cxa_thread_atexit(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    if context.arg(0) == 0 {
        return Ok(HostReturn::from(-1i64));
    }
    context.state.thread_atexit_handlers.push(AtexitEntry {
        func: context.arg(0),
        arg: context.arg(1),
        dso: context.arg(2),
        kind: AtexitKind::Cxa,
    });
    Ok(0i64.into())
}

/// Run and clear thread-local destructors, reverse order.
fn run_thread_atexit_handlers(context: &mut HostContext<'_>) -> HostResult<()> {
    while let Some(entry) = context.state.thread_atexit_handlers.pop() {
        context.call_guest(entry.func, [entry.arg, 0, 0, 0, 0, 0, 0, 0])?;
    }
    Ok(())
}

#[allow(clippy::unnecessary_wraps)] // uniform handler signature
fn builtin_stack_chk_fail(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    Ok(guest_abort(
        context,
        "__stack_chk_fail: stack canary corrupted, refusing to return into corrupted code",
    ))
}

#[allow(clippy::unnecessary_wraps)] // uniform handler signature
fn builtin_cxa_pure_virtual(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    Ok(guest_abort(
        context,
        "__cxa_pure_virtual: pure virtual function called",
    ))
}

// --- operator new/delete on the guest heap -------------------------------

#[allow(clippy::unnecessary_wraps)] // uniform handler signature
fn operator_new(context: &mut HostContext<'_>, size: u64, nothrow: bool) -> HostResult<HostReturn> {
    let size = usize::try_from(size).unwrap_or(usize::MAX);
    match context.heap.alloc(size.max(1)) {
        Some(address) => Ok(address.into()),
        None if nothrow => Ok(0u64.into()),
        // Throwing std::bad_alloc needs the unwinder we do not have;
        // aborting with a recorded message is the honest failure.
        None => Ok(guest_abort(
            context,
            "operator new: guest heap exhausted (std::bad_alloc cannot be thrown without an unwinder)",
        )),
    }
}

fn builtin_operator_new(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    operator_new(context, context.arg(0), false)
}

fn builtin_operator_new_nothrow(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    operator_new(context, context.arg(0), true)
}

/// Aligned `operator new(size, align_val_t)`: the heap is 16-byte
/// aligned; larger alignments over-allocate and stash the heap base
/// in the word before the returned pointer for the aligned delete.
fn builtin_operator_new_aligned(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let size = usize::try_from(context.arg(0)).unwrap_or(usize::MAX);
    let align = usize::try_from(context.arg(1)).unwrap_or(16).max(16);
    if !align.is_power_of_two() {
        return Err(HostError::new(format!(
            "operator new: alignment {align} is not a power of two"
        )));
    }
    if align <= 16 {
        return operator_new(context, context.arg(0), false);
    }
    let Some(total) = size.checked_add(align).and_then(|t| t.checked_add(16)) else {
        return Ok(guest_abort(context, "operator new: size overflow"));
    };
    let Some(base) = context.heap.alloc(total) else {
        return Ok(guest_abort(context, "operator new: guest heap exhausted"));
    };
    let aligned = (base + 16 + align as u64 - 1) & !(align as u64 - 1);
    context.memory.write_int(aligned - 8, 8, base)?;
    Ok(aligned.into())
}

fn operator_delete(context: &mut HostContext<'_>, pointer: u64) -> HostResult<HostReturn> {
    if pointer != 0 && !context.heap.free(pointer) {
        return Err(HostError::new(format!(
            "operator delete of pointer {pointer:#x} not owned by the guest heap (double-delete?)"
        )));
    }
    Ok(0u64.into())
}

fn builtin_operator_delete(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    operator_delete(context, context.arg(0))
}

fn builtin_operator_delete_aligned(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let pointer = context.arg(0);
    let align = usize::try_from(context.arg(1)).unwrap_or(16);
    // Sized aligned delete passes (ptr, size, align).
    let align = if align > 4096 {
        usize::try_from(context.arg(2)).unwrap_or(16)
    } else {
        align
    };
    if pointer == 0 || align <= 16 {
        return operator_delete(context, pointer);
    }
    let base = context.memory.read_int(pointer - 8, 8)?;
    operator_delete(context, base)
}

// --- local-static guards (single-threaded, so exact) ---------------------

fn guard_byte(context: &HostContext<'_>, guard: u64) -> HostResult<u8> {
    Ok(context.memory.read_int(guard, 1)? as u8)
}

fn set_guard_byte(context: &mut HostContext<'_>, guard: u64, value: u8) -> HostResult<()> {
    context.memory.write_int(guard, 1, u64::from(value))?;
    Ok(())
}

/// Itanium guard layout: byte 0 = initialized, byte 1 = in progress.
/// Returns 1 when the caller must initialize, 0 when already done.
/// Recursive initialization on the only thread is an explicit error
/// instead of the deadlock a real runtime would hit.
fn builtin_cxa_guard_acquire(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let guard = context.arg(0);
    if guard == 0 {
        return Err(HostError::new("__cxa_guard_acquire on null guard"));
    }
    if guard_byte(context, guard)? != 0 {
        return Ok(0i64.into());
    }
    if context.memory.read_int(guard + 1, 1)? != 0 {
        return Err(HostError::new(
            "__cxa_guard_acquire: recursive initialization of a local static",
        ));
    }
    context.memory.write_int(guard + 1, 1, 1)?;
    Ok(1i64.into())
}

fn builtin_cxa_guard_release(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let guard = context.arg(0);
    context.memory.write_int(guard + 1, 1, 0)?;
    set_guard_byte(context, guard, 1)?;
    Ok(0u64.into())
}

fn builtin_cxa_guard_abort(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let guard = context.arg(0);
    context.memory.write_int(guard + 1, 1, 0)?;
    set_guard_byte(context, guard, 0)?;
    Ok(0u64.into())
}

// --- exceptions: allocation/catch model, no unwinder ---------------------

const EXCEPTION_HEADER: u64 = 16;

fn builtin_cxa_allocate_exception(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let size = usize::try_from(context.arg(0)).unwrap_or(usize::MAX);
    let Some(base) = context
        .heap
        .alloc(size.saturating_add(EXCEPTION_HEADER as usize))
    else {
        return Ok(guest_abort(
            context,
            "__cxa_allocate_exception: guest heap exhausted",
        ));
    };
    context.memory.write_int(base, 8, size as u64)?;
    Ok((base + EXCEPTION_HEADER).into())
}

#[allow(clippy::unnecessary_wraps)] // uniform handler signature
fn builtin_cxa_free_exception(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let object = context.arg(0);
    if object != 0 {
        context.heap.free(object - EXCEPTION_HEADER);
    }
    Ok(0u64.into())
}

fn builtin_cxa_throw(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let (object, type_info, destructor) = (context.arg(0), context.arg(1), context.arg(2));
    context.state.current_exception = Some(ExceptionState {
        object,
        type_info,
        destructor,
    });
    context.state.uncaught_exceptions += 1;
    context.log.android_log_print(
        LogPriority::Fatal,
        "ff-runtime",
        &format!(
            "__cxa_throw(object={object:#x}, type={type_info:#x}): no C++ unwinder in this runtime yet"
        ),
    );
    Err(HostError::new(
        "__cxa_throw: C++ exception unwinding is not implemented; refusing to fake a catch",
    ))
}

fn builtin_cxa_rethrow(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    if context.state.current_exception.is_none() {
        return Ok(guest_abort(
            context,
            "__cxa_rethrow with no active exception (std::terminate)",
        ));
    }
    Err(HostError::new(
        "__cxa_rethrow: C++ exception unwinding is not implemented; refusing to fake a catch",
    ))
}

fn builtin_cxa_begin_catch(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    match context.state.current_exception {
        Some(exception) => Ok(exception.object.into()),
        None => Err(HostError::new("__cxa_begin_catch with no active exception")),
    }
}

fn builtin_cxa_end_catch(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    if let Some(exception) = context.state.current_exception.take() {
        if exception.destructor != 0 {
            context.call_guest(
                exception.destructor,
                [exception.object, 0, 0, 0, 0, 0, 0, 0],
            )?;
        }
        if exception.object != 0 {
            context.heap.free(exception.object - EXCEPTION_HEADER);
        }
        context.state.uncaught_exceptions = context.state.uncaught_exceptions.saturating_sub(1);
    }
    Ok(0u64.into())
}

#[allow(clippy::unnecessary_wraps)] // uniform handler signature
fn builtin_cxa_get_exception_ptr(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    Ok(context
        .state
        .current_exception
        .map_or(0, |exception| exception.object)
        .into())
}

#[allow(clippy::unnecessary_wraps)] // uniform handler signature
fn builtin_cxa_uncaught(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    Ok(context.state.uncaught_exceptions.into())
}

#[allow(clippy::unnecessary_wraps)] // uniform handler signature
fn builtin_cxa_current_type(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    Ok(context
        .state
        .current_exception
        .map_or(0, |exception| exception.type_info)
        .into())
}

fn builtin_unwind_unsupported(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let _ = context;
    Err(HostError::new(
        "_Unwind_*: stack unwinding is not implemented in this runtime; refusing to fake it",
    ))
}

#[allow(clippy::unnecessary_wraps)] // uniform handler signature
fn builtin_unwind_delete(_context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    Ok(0u64.into())
}

/// Personality routine stub: `_URC_CONTINUE_UNWIND` (8). It is only
/// reachable if guest code calls it directly; real unwinding goes
/// through `__cxa_throw`, which errors explicitly.
#[allow(clippy::unnecessary_wraps)] // uniform handler signature
fn builtin_gxx_personality(_context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    Ok(8i64.into())
}

// --- system properties ----------------------------------------------------

const PROP_VALUE_MAX: usize = 92;

fn write_property_value(
    context: &mut HostContext<'_>,
    buffer: u64,
    value: &str,
) -> HostResult<usize> {
    if buffer == 0 {
        return Ok(0);
    }
    let bytes = value.as_bytes();
    let len = bytes.len().min(PROP_VALUE_MAX - 1);
    context.write_bytes(buffer, &bytes[..len])?;
    context.write_bytes(buffer + len as u64, &[0])?;
    Ok(len)
}

fn builtin_system_property_get(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let name = context.read_cstring_lossy(context.arg(0))?;
    let value = context
        .state
        .system_properties
        .get(&name)
        .cloned()
        .unwrap_or_default();
    let len = write_property_value(context, context.arg(1), &value)?;
    Ok(len.into())
}

/// Returns an opaque `prop_info*` (a guest heap cell whose identity we
/// remember), or null when the property is not set.
fn builtin_system_property_find(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let name = context.read_cstring_lossy(context.arg(0))?;
    if !context.state.system_properties.contains_key(&name) {
        return Ok(0u64.into());
    }
    if let Some(handle) = context.state.property_handle_by_name.get(&name) {
        return Ok((*handle).into());
    }
    let Some(handle) = context.heap.alloc(128) else {
        return Ok(0u64.into());
    };
    // prop_info-ish layout: serial at 0, value at 4, name after value.
    let value = context.state.system_properties[&name].clone();
    write_property_value(context, handle + 4, &value)?;
    let mut name_bytes = name.as_bytes().to_vec();
    name_bytes.truncate(31);
    name_bytes.push(0);
    context.write_bytes(handle + 96, &name_bytes)?;
    context.state.property_handles.insert(handle, name.clone());
    context.state.property_handle_by_name.insert(name, handle);
    Ok(handle.into())
}

fn builtin_system_property_read(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let handle = context.arg(0);
    let Some(name) = context.state.property_handles.get(&handle).cloned() else {
        return Ok(0i64.into());
    };
    if context.arg(1) != 0 {
        let mut name_bytes = name.as_bytes().to_vec();
        name_bytes.push(0);
        context.write_bytes(context.arg(1), &name_bytes)?;
    }
    let value = context
        .state
        .system_properties
        .get(&name)
        .cloned()
        .unwrap_or_default();
    let len = write_property_value(context, context.arg(2), &value)?;
    Ok(len.into())
}

// --- log / abort message / auxv / prctl / malloc tuning / semaphores ------

/// `__android_log_vprint(prio, tag, fmt, va_list)`: AAPCS64 `va_list`
/// is `{ void *stack; void *gr_top; void *vr_top; int gr_offs;
/// int vr_offs; }`; integer arguments live at `gr_top + gr_offs`
/// (negative offset) and then on the stack.
fn builtin_android_log_vprint(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let priority = LogPriority::from_i32(context.arg(0) as i32).unwrap_or(LogPriority::Info);
    let tag = context.read_cstring_lossy(context.arg(1))?;
    let format = context.read_cstring_lossy(context.arg(2))?;
    let va = context.arg(3);
    let mut args = Vec::new();
    if va != 0 {
        let stack = context.memory.read_int(va, 8)?;
        let gr_top = context.memory.read_int(va + 8, 8)?;
        let gr_offs = context.memory.read_int(va + 24, 4)? as u32 as i32;
        let mut offset = i64::from(gr_offs);
        while offset < 0 && args.len() < 8 {
            let at = (gr_top as i64 + offset) as u64;
            args.push(context.memory.read_int(at, 8).unwrap_or(0));
            offset += 8;
        }
        let mut slot = 0u64;
        while args.len() < 16 && stack != 0 {
            args.push(context.memory.read_int(stack + slot * 8, 8).unwrap_or(0));
            slot += 1;
        }
    }
    let message = format_guest(context, &format, &args)?;
    Ok(context
        .log
        .android_log_print(priority, &tag, &message)
        .into())
}

fn builtin_android_log_assert(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let condition = if context.arg(0) == 0 {
        String::new()
    } else {
        context.read_cstring_lossy(context.arg(0))?
    };
    let tag = if context.arg(1) == 0 {
        "assert".to_owned()
    } else {
        context.read_cstring_lossy(context.arg(1))?
    };
    let format = if context.arg(2) == 0 {
        String::new()
    } else {
        context.read_cstring_lossy(context.arg(2))?
    };
    let args: Vec<u64> = (3..8).map(|index| context.arg(index)).collect();
    let message = format_guest(context, &format, &args)?;
    context.log.android_log_print(
        LogPriority::Fatal,
        &tag,
        &format!("assertion failed ({condition}): {message}"),
    );
    Ok(guest_abort(context, "__android_log_assert"))
}

fn builtin_android_set_abort_message(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let message = if context.arg(0) == 0 {
        None
    } else {
        Some(context.read_cstring_lossy(context.arg(0))?)
    };
    if let Some(text) = &message {
        context
            .log
            .android_log_print(LogPriority::Fatal, "ff-runtime", text);
    }
    context.state.abort_message = message;
    Ok(0u64.into())
}

/// `getauxval`: only values this runtime can state honestly.
/// `AT_PAGESZ` is the guest page size we map with; `AT_HWCAP` reports
/// the baseline AArch64 features the interpreter implements (FP,
/// ASIMD, CRC32, atomics, half-precision) — no PAC/SVE/crypto claims.
fn builtin_getauxval(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    const AT_PAGESZ: u64 = 6;
    const AT_HWCAP: u64 = 16;
    const AT_HWCAP2: u64 = 26;
    const AT_CLKTCK: u64 = 17;
    // HWCAP_FP | HWCAP_ASIMD | HWCAP_CRC32 | HWCAP_ATOMICS |
    // HWCAP_FPHP | HWCAP_ASIMDHP
    const HWCAP: u64 = (1 << 0) | (1 << 1) | (1 << 7) | (1 << 8) | (1 << 9) | (1 << 10);
    match context.arg(0) {
        AT_PAGESZ => Ok(4096u64.into()),
        AT_HWCAP => Ok(HWCAP.into()),
        AT_HWCAP2 => Ok(0u64.into()),
        AT_CLKTCK => Ok(100u64.into()),
        _ => context.fail(ENOENT),
    }
}

/// `prctl`: `PR_SET_NAME` is recorded, `PR_GET_NAME` reads it back;
/// everything else is `EINVAL`, not a faked success.
fn builtin_prctl(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    const PR_SET_NAME: u64 = 15;
    const PR_GET_NAME: u64 = 16;
    match context.arg(0) {
        PR_SET_NAME => {
            context.state.prctl_name = Some(context.read_cstring_lossy(context.arg(1))?);
            Ok(0i64.into())
        }
        PR_GET_NAME => {
            let name = context
                .state
                .prctl_name
                .clone()
                .unwrap_or_else(|| "ff-runtime".to_owned());
            let mut bytes = name.into_bytes();
            bytes.truncate(15);
            bytes.push(0);
            context.write_bytes(context.arg(1), &bytes)?;
            Ok(0i64.into())
        }
        _ => context.fail(EINVAL),
    }
}

#[allow(clippy::unnecessary_wraps)] // uniform handler signature
fn builtin_mallopt(_context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    // Accepted and ignored: the free-list heap has no tunables to set.
    // Returns 1 (success) like Bionic for known parameters.
    Ok(1i64.into())
}

#[allow(clippy::unnecessary_wraps)] // uniform handler signature
fn builtin_malloc_trim(_context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    // Nothing to return to the OS: the heap region is fixed. 0 = no
    // memory released, which is the truth.
    Ok(0i64.into())
}

#[allow(clippy::unnecessary_wraps)] // uniform handler signature
fn builtin_malloc_usable_size(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    Ok(context
        .heap
        .allocation_size(context.arg(0))
        .unwrap_or(0)
        .into())
}

// Semaphores keyed by guest address. The cooperative model cannot
// block: `sem_wait` on a zero semaphore drains queued jobs (the only
// possible posters) and retries once, then fails with EAGAIN instead
// of deadlocking the process.
fn builtin_sem_init(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    if context.arg(0) == 0 {
        return context.fail(EINVAL);
    }
    let value = context.arg(2) as u32 as i32;
    if value < 0 {
        return context.fail(EINVAL);
    }
    context.state.semaphores.insert(context.arg(0), value);
    Ok(0i64.into())
}

fn builtin_sem_destroy(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    if context.state.semaphores.remove(&context.arg(0)).is_some() {
        Ok(0i64.into())
    } else {
        context.fail(EINVAL)
    }
}

fn builtin_sem_post(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    match context.state.semaphores.get_mut(&context.arg(0)) {
        Some(value) => {
            *value = value.saturating_add(1);
            Ok(0i64.into())
        }
        None => context.fail(EINVAL),
    }
}

fn sem_try_acquire(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    match context.state.semaphores.get_mut(&context.arg(0)) {
        Some(value) if *value > 0 => {
            *value -= 1;
            Ok(0i64.into())
        }
        Some(_) => context.fail(EAGAIN),
        None => context.fail(EINVAL),
    }
}

fn builtin_sem_trywait(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    sem_try_acquire(context)
}

fn builtin_sem_wait(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    if matches!(
        context.state.semaphores.get(&context.arg(0)),
        Some(value) if *value > 0
    ) {
        return sem_try_acquire(context);
    }
    if !context.state.semaphores.contains_key(&context.arg(0)) {
        return context.fail(EINVAL);
    }
    drain_queue(context)?;
    sem_try_acquire(context)
}

fn builtin_sem_getvalue(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    match context.state.semaphores.get(&context.arg(0)) {
        Some(value) => {
            if context.arg(1) != 0 {
                context
                    .memory
                    .write_int(context.arg(1), 4, u64::from(*value as u32))?;
            }
            Ok(0i64.into())
        }
        None => context.fail(EINVAL),
    }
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
    run_thread_atexit_handlers(context)?;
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

// pthread_attr values are stored host-side keyed by the guest attr
// address (detachstate, stacksize, guardsize, scope) and read back by
// the getters. Cooperative jobs still run with a fixed stack; the
// values are configuration, honoured where the model allows.
fn pthread_attr_slot<'a>(context: &'a mut HostContext<'_>) -> &'a mut [u64; 4] {
    let address = context.arg(0);
    context
        .state
        .pthread_attrs
        .entry(address)
        .or_insert([0, 8 * 1024 * 1024, 4096, 0])
}

fn builtin_pthread_attr_init(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    if context.arg(0) == 0 {
        return pthread_return(EINVAL);
    }
    context
        .state
        .pthread_attrs
        .insert(context.arg(0), [0, 8 * 1024 * 1024, 4096, 0]);
    pthread_return(0)
}

fn builtin_pthread_attr_destroy(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    context.state.pthread_attrs.remove(&context.arg(0));
    pthread_return(0)
}

macro_rules! pthread_attr_accessors {
    ($set:ident, $get:ident, $slot:expr, $size:expr) => {
        fn $set(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
            if context.arg(0) == 0 {
                return pthread_return(EINVAL);
            }
            pthread_attr_slot(context)[$slot] = context.arg(1);
            pthread_return(0)
        }
        fn $get(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
            if context.arg(0) == 0 || context.arg(1) == 0 {
                return pthread_return(EINVAL);
            }
            let value = pthread_attr_slot(context)[$slot];
            context.memory.write_int(context.arg(1), $size, value)?;
            pthread_return(0)
        }
    };
}
pthread_attr_accessors!(builtin_pthread_attr_set0, builtin_pthread_attr_get0, 0, 4);
pthread_attr_accessors!(builtin_pthread_attr_set1, builtin_pthread_attr_get1, 1, 8);
pthread_attr_accessors!(builtin_pthread_attr_set2, builtin_pthread_attr_get2, 2, 8);
pthread_attr_accessors!(builtin_pthread_attr_set3, builtin_pthread_attr_get3, 3, 4);

#[allow(clippy::unnecessary_wraps)]
fn builtin_pthread_attr_noop(_context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    // Scheduling attributes are accepted and ignored: there is one
    // cooperative scheduler and no priorities to apply.
    pthread_return(0)
}

fn builtin_pthread_attr_getstackaddr(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    if context.arg(1) != 0 {
        // No caller-supplied stack in the cooperative model.
        context.memory.write_int(context.arg(1), 8, 0)?;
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

// ---------------------------------------------------------------------------
// libandroid model, OpenSL ES / AAudio capture backends, libz.
// See module docs for what is real vs modelled. Handles handed to the
// guest are heap allocations used as opaque tokens; host-side maps key
// on their addresses, so a forged handle simply misses the map.
// ---------------------------------------------------------------------------

/// `AINPUT_EVENT_TYPE_KEY`.
pub const AINPUT_EVENT_TYPE_KEY: i32 = 1;
/// `AINPUT_EVENT_TYPE_MOTION`.
pub const AINPUT_EVENT_TYPE_MOTION: i32 = 2;

/// Model `AConfiguration` values.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GuestConfiguration {
    pub language: String,
    pub country: String,
    /// Density in dpi (`ACONFIGURATION_DENSITY_*` scale).
    pub density: i32,
    /// 1 = portrait, 2 = landscape (`ACONFIGURATION_ORIENTATION_*`).
    pub orientation: i32,
    /// 1 small, 2 normal, 3 large, 4 xlarge.
    pub screen_size: i32,
    /// 1 = long, 2 = not long.
    pub screen_long: i32,
    pub sdk_version: i32,
    pub mcc: i32,
    pub mnc: i32,
}

impl Default for GuestConfiguration {
    fn default() -> Self {
        Self {
            language: "en".into(),
            country: "US".into(),
            density: 320,
            orientation: 1,
            screen_size: 2,
            screen_long: 2,
            sdk_version: 34,
            mcc: 0,
            mnc: 0,
        }
    }
}

/// PCM captured by the audio backends (nothing is played; see module
/// docs). `pcm` retains the most recent bytes up to a bound so a long
/// session cannot grow host memory without limit; counters are exact.
#[derive(Debug, Default)]
pub struct AudioCapture {
    pcm: Vec<u8>,
    bytes_captured: u64,
    frames_captured: u64,
    buffers_captured: u64,
    sample_rate: i32,
    channel_count: i32,
    format: i32,
}

const AUDIO_CAPTURE_RETAIN: usize = 4 * 1024 * 1024;

impl AudioCapture {
    #[must_use]
    pub fn pcm(&self) -> &[u8] {
        &self.pcm
    }
    #[must_use]
    pub fn bytes_captured(&self) -> u64 {
        self.bytes_captured
    }
    #[must_use]
    pub fn frames_captured(&self) -> u64 {
        self.frames_captured
    }
    #[must_use]
    pub fn buffers_captured(&self) -> u64 {
        self.buffers_captured
    }
    #[must_use]
    pub fn sample_rate(&self) -> i32 {
        self.sample_rate
    }
    #[must_use]
    pub fn channel_count(&self) -> i32 {
        self.channel_count
    }
    /// AAudio format enum (1 = PCM I16, 2 = PCM float, 3 = PCM I24
    /// packed, 4 = PCM I32) or OpenSL bits-per-sample mapped onto it.
    #[must_use]
    pub fn format(&self) -> i32 {
        self.format
    }

    fn capture(&mut self, bytes: &[u8], frame_bytes: usize) {
        self.bytes_captured += bytes.len() as u64;
        self.buffers_captured += 1;
        if let Some(frames) = bytes.len().checked_div(frame_bytes) {
            self.frames_captured += frames as u64;
        }
        self.pcm.extend_from_slice(bytes);
        if self.pcm.len() > AUDIO_CAPTURE_RETAIN {
            let drop = self.pcm.len() - AUDIO_CAPTURE_RETAIN;
            self.pcm.drain(..drop);
        }
    }
}

#[derive(Debug)]
struct OpenAsset {
    data: Vec<u8>,
    pos: usize,
    buffer: u64,
}

#[derive(Debug, Clone, Copy)]
struct LooperEvent {
    ident: i32,
    fd: i32,
    events: i32,
    data: u64,
}

#[derive(Debug, Default)]
struct LooperState {
    /// fd -> (ident, callback, data) from `ALooper_addFd`.
    fds: HashMap<i32, (i32, u64, u64)>,
}

#[derive(Debug, Clone, Copy)]
struct GuestInputEvent {
    kind: i32,
    action: i32,
    x: f32,
    y: f32,
    pointer_id: i32,
    key_code: i32,
    meta_state: i32,
    repeat_count: i32,
    down_time: i64,
    event_time: i64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SlObjectKind {
    Engine,
    OutputMix,
    Player,
}

#[derive(Debug)]
struct SlObject {
    kind: SlObjectKind,
    realized: bool,
    play_state: u32,
    volume_level: i32,
    muted: bool,
    stereo_enabled: bool,
    stereo_position: i32,
    sample_rate: i32,
    channel_count: i32,
    bits_per_sample: i32,
    buffer_queue_callback: u64,
    buffer_queue_context: u64,
    play_callback: u64,
    play_context: u64,
    play_callback_mask: u32,
    marker_position: u32,
    position_period: u32,
    priority: i32,
    /// interface name -> guest interface pointer (vtable holder).
    interfaces: HashMap<String, u64>,
}

impl SlObject {
    fn new(kind: SlObjectKind) -> Self {
        Self {
            kind,
            realized: false,
            play_state: 1, // SL_PLAYSTATE_STOPPED
            volume_level: 0,
            muted: false,
            stereo_enabled: false,
            stereo_position: 0,
            sample_rate: 0,
            channel_count: 0,
            bits_per_sample: 0,
            buffer_queue_callback: 0,
            buffer_queue_context: 0,
            play_callback: 0,
            play_context: 0,
            play_callback_mask: 0,
            marker_position: 0,
            position_period: 0,
            priority: 0,
            interfaces: HashMap::new(),
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct AAudioBuilder {
    direction: i32,
    format: i32,
    sample_rate: i32,
    channel_count: i32,
    data_callback: u64,
    data_context: u64,
}

impl Default for AAudioBuilder {
    fn default() -> Self {
        Self {
            direction: 0, // AAUDIO_DIRECTION_OUTPUT
            format: 1,    // AAUDIO_FORMAT_PCM_I16
            sample_rate: 48_000,
            channel_count: 2,
            data_callback: 0,
            data_context: 0,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct AAudioStreamState {
    builder: AAudioBuilder,
    /// AAUDIO_STREAM_STATE_* (2 open, 4 started, 6 paused, 8 stopped,
    /// 11 closed).
    state: i32,
    frames_written: i64,
    frames_read: i64,
}

enum ZState {
    Deflate(Box<flate2::Compress>),
    Inflate(Box<flate2::Decompress>),
}

impl fmt::Debug for ZState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Deflate(_) => "ZState::Deflate",
            Self::Inflate(_) => "ZState::Inflate",
        })
    }
}

#[derive(Debug, Default)]
struct AndroidState {
    assets: HashMap<String, Vec<u8>>,
    asset_managers: std::collections::HashSet<u64>,
    open_assets: HashMap<u64, OpenAsset>,
    configurations: HashMap<u64, GuestConfiguration>,
    configuration: GuestConfiguration,
    loopers: HashMap<u64, LooperState>,
    thread_looper: u64,
    looper_events: VecDeque<LooperEvent>,
    looper_wake: bool,
    /// input queue handle -> attached looper handle.
    input_queues: HashMap<u64, Option<u64>>,
    input_events: VecDeque<GuestInputEvent>,
    live_input_events: HashMap<u64, GuestInputEvent>,
    event_clock_ms: i64,
    sl_objects: HashMap<u64, SlObject>,
    /// interface pointer -> (object handle, interface name).
    sl_interfaces: HashMap<u64, (u64, String)>,
    aaudio_builders: HashMap<u64, AAudioBuilder>,
    aaudio_streams: HashMap<u64, AAudioStreamState>,
    audio: AudioCapture,
    z_streams: HashMap<u64, ZState>,
    zlib_version_ptr: u64,
    zerror_ptrs: HashMap<i32, u64>,
}

impl AndroidState {
    fn next_event_time(&mut self) -> i64 {
        self.event_clock_ms += 16;
        self.event_clock_ms
    }
}

/// Allocate a zeroed guest heap block used as an opaque handle token.
fn alloc_handle(context: &mut HostContext<'_>, size: usize) -> HostResult<u64> {
    let address = context
        .heap
        .alloc(size.max(16))
        .ok_or_else(|| HostError::new("guest heap exhausted allocating handle"))?;
    context.write_bytes(address, &vec![0u8; size.max(16)])?;
    Ok(address)
}

fn read_u32(context: &HostContext<'_>, address: u64) -> HostResult<u32> {
    Ok(context.memory.read_int(address, 4)? as u32)
}

fn write_u32(context: &mut HostContext<'_>, address: u64, value: u32) -> HostResult<()> {
    context.memory.write_int(address, 4, u64::from(value))?;
    Ok(())
}

fn write_i32(context: &mut HostContext<'_>, address: u64, value: i32) -> HostResult<()> {
    write_u32(context, address, value as u32)
}

fn write_u64(context: &mut HostContext<'_>, address: u64, value: u64) -> HostResult<()> {
    context.memory.write_int(address, 8, value)?;
    Ok(())
}

// --- AAssetManager / AAsset -------------------------------------------------

#[allow(clippy::unnecessary_wraps)]
fn builtin_asset_manager_from_java(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    // (env, assetManager jobject) — the Java object is a model handle
    // in this runtime; the manager reads the host-supplied asset set.
    let handle = alloc_handle(context, 16)?;
    context.state.android.asset_managers.insert(handle);
    Ok(handle.into())
}

fn builtin_asset_manager_open(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let manager = context.arg(0);
    if !context.state.android.asset_managers.contains(&manager) {
        return Ok(0u64.into());
    }
    let name = context.read_cstring_lossy(context.arg(1))?;
    // Android asset names are relative to assets/; tolerate a leading
    // slash or an explicit assets/ prefix from guest code.
    let key = name
        .trim_start_matches('/')
        .strip_prefix("assets/")
        .unwrap_or_else(|| name.trim_start_matches('/'))
        .to_owned();
    let Some(data) = context.state.android.assets.get(&key).cloned() else {
        return Ok(0u64.into());
    };
    let handle = alloc_handle(context, 16)?;
    context.state.android.open_assets.insert(
        handle,
        OpenAsset {
            data,
            pos: 0,
            buffer: 0,
        },
    );
    Ok(handle.into())
}

fn builtin_asset_read(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let (handle, dst, count) = (context.arg(0), context.arg(1), context.arg(2) as usize);
    let Some(asset) = context.state.android.open_assets.get_mut(&handle) else {
        return Ok((-1i64).into());
    };
    let available = asset.data.len().saturating_sub(asset.pos);
    let take = available.min(count);
    let bytes = asset.data[asset.pos..asset.pos + take].to_vec();
    asset.pos += take;
    if take > 0 {
        context.write_bytes(dst, &bytes)?;
    }
    Ok((take as i64).into())
}

#[allow(clippy::unnecessary_wraps)] // uniform handler signature
fn builtin_asset_seek(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let handle = context.arg(0);
    let offset = context.arg(1) as i64;
    let whence = context.arg(2) as i32;
    let Some(asset) = context.state.android.open_assets.get_mut(&handle) else {
        return Ok((-1i64).into());
    };
    let base = match whence {
        0 => 0i64,                    // SEEK_SET
        1 => asset.pos as i64,        // SEEK_CUR
        2 => asset.data.len() as i64, // SEEK_END
        _ => return Ok((-1i64).into()),
    };
    let target = base + offset;
    if target < 0 || target > asset.data.len() as i64 {
        return Ok((-1i64).into());
    }
    asset.pos = target as usize;
    Ok(target.into())
}

#[allow(clippy::unnecessary_wraps)]
fn builtin_asset_get_length(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let length = context
        .state
        .android
        .open_assets
        .get(&context.arg(0))
        .map_or(-1, |asset| asset.data.len() as i64);
    Ok(length.into())
}

#[allow(clippy::unnecessary_wraps)]
fn builtin_asset_get_remaining(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let remaining = context
        .state
        .android
        .open_assets
        .get(&context.arg(0))
        .map_or(-1, |asset| (asset.data.len() - asset.pos) as i64);
    Ok(remaining.into())
}

fn builtin_asset_get_buffer(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let handle = context.arg(0);
    let Some(asset) = context.state.android.open_assets.get(&handle) else {
        return Ok(0u64.into());
    };
    if asset.buffer != 0 {
        return Ok(asset.buffer.into());
    }
    let data = asset.data.clone();
    let buffer = alloc_handle(context, data.len().max(16))?;
    if !data.is_empty() {
        context.write_bytes(buffer, &data)?;
    }
    if let Some(asset) = context.state.android.open_assets.get_mut(&handle) {
        asset.buffer = buffer;
    }
    Ok(buffer.into())
}

#[allow(clippy::unnecessary_wraps)]
fn builtin_asset_close(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    if let Some(asset) = context.state.android.open_assets.remove(&context.arg(0)) {
        if asset.buffer != 0 {
            context.heap.free(asset.buffer);
        }
        context.heap.free(context.arg(0));
    }
    Ok(0u64.into())
}

#[allow(clippy::unnecessary_wraps)]
fn builtin_asset_is_allocated(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    // Assets are materialised host-side, so the buffer form is always
    // available once opened.
    let allocated = context
        .state
        .android
        .open_assets
        .contains_key(&context.arg(0));
    Ok(u64::from(allocated).into())
}

#[allow(clippy::unnecessary_wraps)]
fn builtin_asset_open_fd(_context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    // No real fd backs an in-memory asset; report failure honestly
    // (guest code falls back to AAsset_read).
    Ok((-1i64).into())
}

// --- AConfiguration -----------------------------------------------------------

fn config_mut<'a>(
    context: &'a mut HostContext<'_>,
    handle: u64,
) -> Option<&'a mut GuestConfiguration> {
    context.state.android.configurations.get_mut(&handle)
}

fn builtin_config_new(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let handle = alloc_handle(context, 16)?;
    let config = context.state.android.configuration.clone();
    context.state.android.configurations.insert(handle, config);
    Ok(handle.into())
}

#[allow(clippy::unnecessary_wraps)]
fn builtin_config_delete(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    if context
        .state
        .android
        .configurations
        .remove(&context.arg(0))
        .is_some()
    {
        context.heap.free(context.arg(0));
    }
    Ok(0u64.into())
}

#[allow(clippy::unnecessary_wraps)] // uniform handler signature
fn builtin_config_from_asset_manager(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    // (config, assetManager): refresh the config from current model values.
    let handle = context.arg(0);
    let current = context.state.android.configuration.clone();
    if let Some(config) = config_mut(context, handle) {
        *config = current;
    }
    Ok(0u64.into())
}

#[allow(clippy::unnecessary_wraps)] // uniform handler signature
fn builtin_config_copy(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let (dst, src) = (context.arg(0), context.arg(1));
    if let Some(config) = context.state.android.configurations.get(&src).cloned() {
        if let Some(target) = config_mut(context, dst) {
            *target = config;
        }
    }
    Ok(0u64.into())
}

fn config_set_string(context: &mut HostContext<'_>, language: bool) -> HostResult<HostReturn> {
    let handle = context.arg(0);
    let value = context.read_cstring_lossy(context.arg(1))?;
    if let Some(config) = config_mut(context, handle) {
        if language {
            config.language = value;
        } else {
            config.country = value;
        }
    }
    Ok(0u64.into())
}

fn builtin_config_set_language(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    config_set_string(context, true)
}

fn builtin_config_set_country(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    config_set_string(context, false)
}

fn config_get_string(context: &mut HostContext<'_>, language: bool) -> HostResult<HostReturn> {
    // AConfiguration_getLanguage writes exactly 2 chars (no NUL).
    let handle = context.arg(0);
    let out = context.arg(1);
    let value = context
        .state
        .android
        .configurations
        .get(&handle)
        .map(|config| {
            if language {
                config.language.clone()
            } else {
                config.country.clone()
            }
        })
        .unwrap_or_default();
    let mut bytes = [0u8; 2];
    for (slot, byte) in bytes.iter_mut().zip(value.bytes()) {
        *slot = byte;
    }
    context.write_bytes(out, &bytes)?;
    Ok(0u64.into())
}

fn builtin_config_get_language(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    config_get_string(context, true)
}

fn builtin_config_get_country(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    config_get_string(context, false)
}

macro_rules! config_accessors {
    ($set:ident, $get:ident, $field:ident) => {
        #[allow(clippy::unnecessary_wraps)]
        fn $set(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
            let value = context.arg(1) as i32;
            if let Some(config) = config_mut(context, context.arg(0)) {
                config.$field = value;
            }
            Ok(0u64.into())
        }
        #[allow(clippy::unnecessary_wraps)]
        fn $get(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
            let value = context
                .state
                .android
                .configurations
                .get(&context.arg(0))
                .map_or(0, |config| config.$field);
            Ok(i64::from(value).into())
        }
    };
}

config_accessors!(
    builtin_config_set_density,
    builtin_config_get_density,
    density
);
config_accessors!(
    builtin_config_set_orientation,
    builtin_config_get_orientation,
    orientation
);
config_accessors!(
    builtin_config_set_screen_size,
    builtin_config_get_screen_size,
    screen_size
);
config_accessors!(
    builtin_config_set_screen_long,
    builtin_config_get_screen_long,
    screen_long
);
config_accessors!(builtin_config_set_sdk, builtin_config_get_sdk, sdk_version);
config_accessors!(builtin_config_set_mcc, builtin_config_get_mcc, mcc);
config_accessors!(builtin_config_set_mnc, builtin_config_get_mnc, mnc);

// --- ALooper ------------------------------------------------------------------

fn builtin_looper_prepare(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    if context.state.android.thread_looper != 0 {
        return Ok(context.state.android.thread_looper.into());
    }
    let handle = alloc_handle(context, 16)?;
    context
        .state
        .android
        .loopers
        .insert(handle, LooperState::default());
    context.state.android.thread_looper = handle;
    Ok(handle.into())
}

#[allow(clippy::unnecessary_wraps)]
fn builtin_looper_for_thread(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    Ok(context.state.android.thread_looper.into())
}

#[allow(clippy::unnecessary_wraps)]
fn builtin_looper_acquire(_context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    Ok(0u64.into())
}

#[allow(clippy::unnecessary_wraps)]
fn builtin_looper_release(_context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    Ok(0u64.into())
}

fn builtin_looper_poll(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    // (timeoutMillis, outFd, outEvents, outData). No real waiting: the
    // queue is host-injected, so an empty queue is an immediate
    // ALOOPER_POLL_TIMEOUT (-3) instead of a fake sleep.
    let (out_fd, out_events, out_data) = (context.arg(1), context.arg(2), context.arg(3));
    if context.state.android.looper_wake {
        context.state.android.looper_wake = false;
        return Ok((-1i64).into()); // ALOOPER_POLL_WAKE
    }
    let Some(event) = context.state.android.looper_events.pop_front() else {
        return Ok((-3i64).into()); // ALOOPER_POLL_TIMEOUT
    };
    // Registered fd callback? Invoke it and report ALOOPER_POLL_CALLBACK.
    let callback = context
        .state
        .android
        .loopers
        .values()
        .find_map(|looper| looper.fds.get(&event.fd).copied());
    if let Some((_, callback, data)) = callback {
        if callback != 0 {
            let keep = context.call_guest(
                callback,
                [
                    i64::from(event.fd) as u64,
                    i64::from(event.events) as u64,
                    data,
                    0,
                    0,
                    0,
                    0,
                    0,
                ],
            )?;
            if keep == 0 {
                for looper in context.state.android.loopers.values_mut() {
                    looper.fds.remove(&event.fd);
                }
            }
            return Ok((-2i64).into()); // ALOOPER_POLL_CALLBACK
        }
    }
    if out_fd != 0 {
        write_i32(context, out_fd, event.fd)?;
    }
    if out_events != 0 {
        write_i32(context, out_events, event.events)?;
    }
    if out_data != 0 {
        write_u64(context, out_data, event.data)?;
    }
    Ok(i64::from(event.ident).into())
}

#[allow(clippy::unnecessary_wraps)]
fn builtin_looper_add_fd(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    // (looper, fd, ident, events, callback, data)
    let looper = context.arg(0);
    let fd = context.arg(1) as i32;
    let ident = context.arg(2) as i32;
    let callback = context.arg(4);
    let data = context.arg(5);
    if let Some(state) = context.state.android.loopers.get_mut(&looper) {
        state.fds.insert(fd, (ident, callback, data));
        Ok(1u64.into())
    } else {
        Ok(0u64.into())
    }
}

#[allow(clippy::unnecessary_wraps)]
fn builtin_looper_remove_fd(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let looper = context.arg(0);
    let fd = context.arg(1) as i32;
    let removed = context
        .state
        .android
        .loopers
        .get_mut(&looper)
        .is_some_and(|state| state.fds.remove(&fd).is_some());
    Ok(u64::from(removed).into())
}

#[allow(clippy::unnecessary_wraps)]
fn builtin_looper_wake(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    context.state.android.looper_wake = true;
    Ok(0u64.into())
}

// --- AInputQueue / AInputEvent ------------------------------------------------

/// Allocate (or reuse) the model input queue handle. The queue object
/// itself is created host-side; guest code receives it from
/// ANativeActivity in real Android, which we do not model, so the
/// first attach/getEvent creates the singleton queue.
fn input_queue_handle(context: &mut HostContext<'_>, given: u64) -> HostResult<u64> {
    if given != 0 && context.state.android.input_queues.contains_key(&given) {
        return Ok(given);
    }
    if let Some(handle) = context.state.android.input_queues.keys().next().copied() {
        return Ok(handle);
    }
    let handle = alloc_handle(context, 16)?;
    context.state.android.input_queues.insert(handle, None);
    Ok(handle)
}

fn builtin_input_attach_looper(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let queue = input_queue_handle(context, context.arg(0))?;
    let looper = context.arg(1);
    if let Some(slot) = context.state.android.input_queues.get_mut(&queue) {
        *slot = Some(looper);
    }
    Ok(0u64.into())
}

#[allow(clippy::unnecessary_wraps)]
fn builtin_input_detach_looper(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    if let Some(slot) = context.state.android.input_queues.get_mut(&context.arg(0)) {
        *slot = None;
    }
    Ok(0u64.into())
}

#[allow(clippy::unnecessary_wraps)]
fn builtin_input_has_events(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    // 1 = has events, 0 = none (negative would be an error).
    Ok(u64::from(!context.state.android.input_events.is_empty()).into())
}

fn builtin_input_get_event(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    // (queue, outEvent): 0 on success, negative when empty.
    let out = context.arg(1);
    let Some(event) = context.state.android.input_events.pop_front() else {
        return Ok((-1i64).into());
    };
    let handle = alloc_handle(context, 16)?;
    context
        .state
        .android
        .live_input_events
        .insert(handle, event);
    write_u64(context, out, handle)?;
    Ok(0u64.into())
}

#[allow(clippy::unnecessary_wraps)]
fn builtin_input_pre_dispatch(_context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    Ok(0u64.into()) // not pre-dispatched; guest handles it
}

#[allow(clippy::unnecessary_wraps)]
fn builtin_input_finish_event(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    // (queue, event, handled)
    if context
        .state
        .android
        .live_input_events
        .remove(&context.arg(1))
        .is_some()
    {
        context.heap.free(context.arg(1));
    }
    Ok(0u64.into())
}

fn live_event(context: &HostContext<'_>) -> Option<GuestInputEvent> {
    context
        .state
        .android
        .live_input_events
        .get(&context.arg(0))
        .copied()
}

macro_rules! input_getter {
    ($name:ident, $field:ident) => {
        #[allow(clippy::unnecessary_wraps)]
        fn $name(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
            let value = live_event(context).map_or(0, |event| event.$field);
            Ok(i64::from(value).into())
        }
    };
}

input_getter!(builtin_input_event_type, kind);
input_getter!(builtin_key_action, action);
input_getter!(builtin_motion_action, action);
input_getter!(builtin_motion_pointer_id, pointer_id);
input_getter!(builtin_key_code, key_code);
input_getter!(builtin_key_meta, meta_state);
input_getter!(builtin_key_repeat, repeat_count);

#[allow(clippy::unnecessary_wraps)]
fn builtin_input_event_device(_context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    Ok(0u64.into()) // built-in device id 0 (model)
}

#[allow(clippy::unnecessary_wraps)]
fn builtin_input_event_source(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    // AINPUT_SOURCE_TOUCHSCREEN (0x1002) for motion, KEYBOARD (0x101) for key.
    let source = match live_event(context).map(|event| event.kind) {
        Some(AINPUT_EVENT_TYPE_MOTION) => 0x1002,
        _ => 0x101,
    };
    Ok(source.into())
}

#[allow(clippy::unnecessary_wraps)]
fn builtin_motion_pointer_count(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let count =
        u64::from(live_event(context).is_some_and(|event| event.kind == AINPUT_EVENT_TYPE_MOTION));
    Ok(count.into())
}

#[allow(clippy::unnecessary_wraps)] // uniform handler signature
fn motion_float(context: &mut HostContext<'_>, value: f32) -> HostResult<HostReturn> {
    // AAPCS64 float return travels in s0 (low half of v0).
    context.cpu.v[0] = u128::from(value.to_bits());
    Ok(0u64.into())
}

fn builtin_motion_x(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let value = live_event(context).map_or(0.0, |event| event.x);
    motion_float(context, value)
}

fn builtin_motion_y(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let value = live_event(context).map_or(0.0, |event| event.y);
    motion_float(context, value)
}

fn builtin_motion_pressure(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let value = if live_event(context).is_some_and(|e| e.action != 1) {
        1.0
    } else {
        0.0
    };
    motion_float(context, value)
}

fn builtin_motion_size(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    motion_float(context, 0.0)
}

#[allow(clippy::unnecessary_wraps)]
fn builtin_event_down_time(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    Ok(live_event(context)
        .map_or(0, |event| event.down_time)
        .into())
}

#[allow(clippy::unnecessary_wraps)]
fn builtin_event_time(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    Ok(live_event(context)
        .map_or(0, |event| event.event_time)
        .into())
}

// --- OpenSL ES capture backend ------------------------------------------------
//
// Real OpenSL ES objects are `SLObjectItf`: a pointer to a vtable of
// function pointers. We reproduce that shape in guest memory: each
// object/interface handle points at a heap block whose first word is
// the vtable address, and the vtable holds bridge stub addresses at
// the canonical offsets, so compiled guest code calling
// `(*player)->SetPlayState(...)` lands in the handlers below with the
// interface pointer in x0. IID symbols resolve to stub addresses, so
// `GetInterface` identifies the requested interface by comparing the
// IID argument against `SL_IID_*` stub addresses.

const SL_RESULT_SUCCESS: u64 = 0;
const SL_RESULT_PARAMETER_INVALID: u64 = 7;
const SL_RESULT_FEATURE_UNSUPPORTED: u64 = 12;

#[allow(clippy::unnecessary_wraps)]
fn builtin_iid_marker(_context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    // Never called: the stub address itself is the interface identity.
    Ok(SL_RESULT_FEATURE_UNSUPPORTED.into())
}

/// Build a guest vtable from stub names (missing names become a stub
/// that reports unsupported) and return its address.
fn sl_vtable(context: &mut HostContext<'_>, methods: &[&str]) -> HostResult<u64> {
    let table = alloc_handle(context, methods.len() * 8)?;
    for (index, name) in methods.iter().enumerate() {
        let stub = context.state.stub_by_name.get(*name).copied().unwrap_or(0);
        write_u64(context, table + (index as u64) * 8, stub)?;
    }
    Ok(table)
}

const SL_OBJECT_METHODS: &[&str] = &[
    "sl_object_realize",
    "sl_object_resume",
    "sl_object_get_state",
    "sl_object_get_interface",
    "sl_object_register_callback",
    "sl_object_abort_async",
    "sl_object_destroy",
    "sl_object_set_priority",
    "sl_object_get_priority",
    "sl_object_set_loss_of_control",
];

const SL_ENGINE_METHODS: &[&str] = &[
    "sl_engine_unsupported", // CreateLEDDevice
    "sl_engine_unsupported", // CreateVibraDevice
    "sl_engine_create_audio_player",
    "sl_engine_unsupported", // CreateAudioRecorder
    "sl_engine_unsupported", // CreateMidiPlayer
    "sl_engine_unsupported", // CreateListener
    "sl_engine_unsupported", // Create3DGroup
    "sl_engine_create_output_mix",
    "sl_engine_unsupported", // CreateMetadataExtractor
    "sl_engine_unsupported", // CreateExtensionObject
    "sl_engine_unsupported", // QueryNumSupportedInterfaces
    "sl_engine_unsupported", // QuerySupportedInterfaces
    "sl_engine_unsupported", // QueryNumSupportedExtensions
    "sl_engine_unsupported", // QuerySupportedExtension
    "sl_engine_unsupported", // IsExtensionSupported
    "sl_engine_unsupported", // QueryProfiles
    "sl_engine_unsupported", // QueryAudioSourceCapabilities
    "sl_engine_unsupported", // QueryAudioSinkCapabilities
];

const SL_PLAY_METHODS: &[&str] = &[
    "sl_play_set_state",
    "sl_play_get_state",
    "sl_play_get_duration",
    "sl_play_get_position",
    "sl_play_register_callback",
    "sl_play_set_callback_mask",
    "sl_play_get_callback_mask",
    "sl_play_set_marker",
    "sl_play_clear_marker",
    "sl_play_get_marker",
    "sl_play_set_position_period",
    "sl_play_get_position_period",
];

const SL_BUFFER_QUEUE_METHODS: &[&str] = &[
    "sl_buffer_queue_enqueue",
    "sl_buffer_queue_clear",
    "sl_buffer_queue_get_state",
    "sl_buffer_queue_register_callback",
];

const SL_VOLUME_METHODS: &[&str] = &[
    "sl_volume_set_level",
    "sl_volume_get_level",
    "sl_volume_get_max",
    "sl_volume_set_mute",
    "sl_volume_get_mute",
    "sl_volume_enable_stereo",
    "sl_volume_is_stereo",
    "sl_volume_set_stereo",
    "sl_volume_get_stereo",
];

/// Create an SL object handle (vtable holder) and register it.
fn sl_create_object(context: &mut HostContext<'_>, kind: SlObjectKind) -> HostResult<u64> {
    let vtable = sl_vtable(context, SL_OBJECT_METHODS)?;
    let handle = alloc_handle(context, 16)?;
    write_u64(context, handle, vtable)?;
    context
        .state
        .android
        .sl_objects
        .insert(handle, SlObject::new(kind));
    Ok(handle)
}

/// Object behind an interface pointer (or the object handle itself).
fn sl_object_of(context: &HostContext<'_>, this: u64) -> Option<u64> {
    if context.state.android.sl_objects.contains_key(&this) {
        Some(this)
    } else {
        context
            .state
            .android
            .sl_interfaces
            .get(&this)
            .map(|(object, _)| *object)
    }
}

fn sl_object_mut<'a>(context: &'a mut HostContext<'_>, this: u64) -> Option<&'a mut SlObject> {
    let object = sl_object_of(context, this)?;
    context.state.android.sl_objects.get_mut(&object)
}

fn builtin_sl_create_engine(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    // (pEngine, numOptions, pEngineOptions, numInterfaces, pInterfaceIds, pInterfaceRequired)
    let out = context.arg(0);
    if out == 0 {
        return Ok(SL_RESULT_PARAMETER_INVALID.into());
    }
    let engine = sl_create_object(context, SlObjectKind::Engine)?;
    write_u64(context, out, engine)?;
    Ok(SL_RESULT_SUCCESS.into())
}

#[allow(clippy::unnecessary_wraps)]
fn builtin_sl_object_realize(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    match sl_object_mut(context, context.arg(0)) {
        Some(object) => {
            object.realized = true;
            Ok(SL_RESULT_SUCCESS.into())
        }
        None => Ok(SL_RESULT_PARAMETER_INVALID.into()),
    }
}

#[allow(clippy::unnecessary_wraps)]
fn builtin_sl_object_resume(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    Ok(if sl_object_of(context, context.arg(0)).is_some() {
        SL_RESULT_SUCCESS
    } else {
        SL_RESULT_PARAMETER_INVALID
    }
    .into())
}

fn builtin_sl_object_get_state(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    // SL_OBJECT_STATE_REALIZED = 2, UNREALIZED = 1.
    let state =
        sl_object_mut(context, context.arg(0)).map(|object| if object.realized { 2u32 } else { 1 });
    match state {
        Some(state) => {
            if context.arg(1) != 0 {
                write_u32(context, context.arg(1), state)?;
            }
            Ok(SL_RESULT_SUCCESS.into())
        }
        None => Ok(SL_RESULT_PARAMETER_INVALID.into()),
    }
}

fn builtin_sl_object_get_interface(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    // (self, iid, pInterface)
    let this = context.arg(0);
    let iid = context.arg(1);
    let out = context.arg(2);
    let Some(object_handle) = sl_object_of(context, this) else {
        return Ok(SL_RESULT_PARAMETER_INVALID.into());
    };
    let name = [
        "SL_IID_ENGINE",
        "SL_IID_PLAY",
        "SL_IID_BUFFERQUEUE",
        "SL_IID_ANDROIDSIMPLEBUFFERQUEUE",
        "SL_IID_VOLUME",
        "SL_IID_RECORD",
    ]
    .into_iter()
    .find(|name| context.state.stub_by_name.get(*name).copied() == Some(iid));
    let Some(name) = name else {
        return Ok(SL_RESULT_FEATURE_UNSUPPORTED.into());
    };
    let kind = context
        .state
        .android
        .sl_objects
        .get(&object_handle)
        .map(|object| object.kind);
    let methods: &[&str] = match (name, kind) {
        ("SL_IID_ENGINE", Some(SlObjectKind::Engine)) => SL_ENGINE_METHODS,
        ("SL_IID_PLAY", Some(SlObjectKind::Player)) => SL_PLAY_METHODS,
        ("SL_IID_BUFFERQUEUE" | "SL_IID_ANDROIDSIMPLEBUFFERQUEUE", Some(SlObjectKind::Player)) => {
            SL_BUFFER_QUEUE_METHODS
        }
        ("SL_IID_VOLUME", Some(SlObjectKind::Player | SlObjectKind::OutputMix)) => {
            SL_VOLUME_METHODS
        }
        _ => return Ok(SL_RESULT_FEATURE_UNSUPPORTED.into()),
    };
    if let Some(existing) = context
        .state
        .android
        .sl_objects
        .get(&object_handle)
        .and_then(|object| object.interfaces.get(name).copied())
    {
        write_u64(context, out, existing)?;
        return Ok(SL_RESULT_SUCCESS.into());
    }
    let vtable = sl_vtable(context, methods)?;
    let interface = alloc_handle(context, 16)?;
    write_u64(context, interface, vtable)?;
    context
        .state
        .android
        .sl_interfaces
        .insert(interface, (object_handle, name.to_owned()));
    if let Some(object) = context.state.android.sl_objects.get_mut(&object_handle) {
        object.interfaces.insert(name.to_owned(), interface);
    }
    write_u64(context, out, interface)?;
    Ok(SL_RESULT_SUCCESS.into())
}

#[allow(clippy::unnecessary_wraps)]
fn builtin_sl_object_register_callback(_context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    Ok(SL_RESULT_SUCCESS.into())
}

#[allow(clippy::unnecessary_wraps)]
fn builtin_sl_object_abort_async(_context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    Ok(SL_RESULT_SUCCESS.into())
}

#[allow(clippy::unnecessary_wraps)]
fn builtin_sl_object_destroy(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let this = context.arg(0);
    if context.state.android.sl_objects.remove(&this).is_some() {
        context
            .state
            .android
            .sl_interfaces
            .retain(|_, (object, _)| *object != this);
        context.heap.free(this);
    }
    Ok(SL_RESULT_SUCCESS.into())
}

#[allow(clippy::unnecessary_wraps)]
fn builtin_sl_object_set_priority(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let priority = context.arg(1) as i32;
    match sl_object_mut(context, context.arg(0)) {
        Some(object) => {
            object.priority = priority;
            Ok(SL_RESULT_SUCCESS.into())
        }
        None => Ok(SL_RESULT_PARAMETER_INVALID.into()),
    }
}

fn builtin_sl_object_get_priority(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let priority = sl_object_mut(context, context.arg(0)).map(|object| object.priority);
    match priority {
        Some(priority) => {
            if context.arg(1) != 0 {
                write_i32(context, context.arg(1), priority)?;
            }
            if context.arg(2) != 0 {
                write_u32(context, context.arg(2), 0)?; // not preemptible
            }
            Ok(SL_RESULT_SUCCESS.into())
        }
        None => Ok(SL_RESULT_PARAMETER_INVALID.into()),
    }
}

#[allow(clippy::unnecessary_wraps)]
fn builtin_sl_object_set_loss(_context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    Ok(SL_RESULT_SUCCESS.into())
}

#[allow(clippy::unnecessary_wraps)]
fn builtin_sl_unsupported(_context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    Ok(SL_RESULT_FEATURE_UNSUPPORTED.into())
}

fn builtin_sl_create_output_mix(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    // (engine, pMix, numInterfaces, pInterfaceIds, pInterfaceRequired)
    let out = context.arg(1);
    if out == 0 || sl_object_of(context, context.arg(0)).is_none() {
        return Ok(SL_RESULT_PARAMETER_INVALID.into());
    }
    let mix = sl_create_object(context, SlObjectKind::OutputMix)?;
    write_u64(context, out, mix)?;
    Ok(SL_RESULT_SUCCESS.into())
}

fn builtin_sl_create_audio_player(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    // (engine, pPlayer, pAudioSrc, pAudioSnk, numInterfaces, ids, required)
    let out = context.arg(1);
    let source = context.arg(2);
    if out == 0 || sl_object_of(context, context.arg(0)).is_none() {
        return Ok(SL_RESULT_PARAMETER_INVALID.into());
    }
    // Parse SLDataSource {pLocator, pFormat}; SLDataFormat_PCM is
    // {formatType u32, numChannels u32, samplesPerSec u32 (milliHz),
    // bitsPerSample u32, containerSize u32, channelMask u32,
    // endianness u32}. Best effort: unknown layouts leave defaults.
    let (mut sample_rate, mut channels, mut bits) = (48_000i32, 2i32, 16i32);
    if source != 0 {
        if let Ok(format) = context.memory.read_int(source + 8, 8) {
            if format != 0 {
                if let (Ok(ch), Ok(rate), Ok(bps)) = (
                    read_u32(context, format + 4),
                    read_u32(context, format + 8),
                    read_u32(context, format + 12),
                ) {
                    if ch > 0 && ch <= 8 {
                        channels = ch as i32;
                    }
                    if rate > 0 {
                        // OpenSL expresses the rate in milliHz.
                        sample_rate = (rate / 1000).max(1) as i32;
                    }
                    if bps > 0 && bps <= 32 {
                        bits = bps as i32;
                    }
                }
            }
        }
    }
    let player = sl_create_object(context, SlObjectKind::Player)?;
    if let Some(object) = context.state.android.sl_objects.get_mut(&player) {
        object.sample_rate = sample_rate;
        object.channel_count = channels;
        object.bits_per_sample = bits;
    }
    context.state.android.audio.sample_rate = sample_rate;
    context.state.android.audio.channel_count = channels;
    context.state.android.audio.format = match bits {
        32 => 4,
        24 => 3,
        _ => 1,
    };
    write_u64(context, out, player)?;
    Ok(SL_RESULT_SUCCESS.into())
}

#[allow(clippy::unnecessary_wraps)]
fn builtin_sl_play_set_state(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let state = context.arg(1) as u32;
    match sl_object_mut(context, context.arg(0)) {
        Some(object) => {
            object.play_state = state;
            Ok(SL_RESULT_SUCCESS.into())
        }
        None => Ok(SL_RESULT_PARAMETER_INVALID.into()),
    }
}

fn builtin_sl_play_get_state(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let state = sl_object_mut(context, context.arg(0)).map(|object| object.play_state);
    match state {
        Some(state) => {
            if context.arg(1) != 0 {
                write_u32(context, context.arg(1), state)?;
            }
            Ok(SL_RESULT_SUCCESS.into())
        }
        None => Ok(SL_RESULT_PARAMETER_INVALID.into()),
    }
}

fn builtin_sl_play_get_duration(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    // Capture backend: duration is unknown (SL_TIME_UNKNOWN).
    if context.arg(1) != 0 {
        write_u32(context, context.arg(1), 0xFFFF_FFFF)?;
    }
    Ok(SL_RESULT_SUCCESS.into())
}

fn builtin_sl_play_get_position(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    // Position from captured frames: frames * 1000 / sampleRate ms.
    let audio = &context.state.android.audio;
    let position = if audio.sample_rate > 0 {
        (audio.frames_captured * 1000 / audio.sample_rate as u64) as u32
    } else {
        0
    };
    if context.arg(1) != 0 {
        write_u32(context, context.arg(1), position)?;
    }
    Ok(SL_RESULT_SUCCESS.into())
}

#[allow(clippy::unnecessary_wraps)]
fn builtin_sl_play_register_callback(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let (callback, ctx) = (context.arg(1), context.arg(2));
    match sl_object_mut(context, context.arg(0)) {
        Some(object) => {
            object.play_callback = callback;
            object.play_context = ctx;
            Ok(SL_RESULT_SUCCESS.into())
        }
        None => Ok(SL_RESULT_PARAMETER_INVALID.into()),
    }
}

#[allow(clippy::unnecessary_wraps)]
fn builtin_sl_play_set_callback_mask(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let mask = context.arg(1) as u32;
    match sl_object_mut(context, context.arg(0)) {
        Some(object) => {
            object.play_callback_mask = mask;
            Ok(SL_RESULT_SUCCESS.into())
        }
        None => Ok(SL_RESULT_PARAMETER_INVALID.into()),
    }
}

fn builtin_sl_play_get_callback_mask(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let mask = sl_object_mut(context, context.arg(0)).map(|object| object.play_callback_mask);
    match mask {
        Some(mask) => {
            if context.arg(1) != 0 {
                write_u32(context, context.arg(1), mask)?;
            }
            Ok(SL_RESULT_SUCCESS.into())
        }
        None => Ok(SL_RESULT_PARAMETER_INVALID.into()),
    }
}

#[allow(clippy::unnecessary_wraps)]
fn builtin_sl_play_set_marker(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let marker = context.arg(1) as u32;
    match sl_object_mut(context, context.arg(0)) {
        Some(object) => {
            object.marker_position = marker;
            Ok(SL_RESULT_SUCCESS.into())
        }
        None => Ok(SL_RESULT_PARAMETER_INVALID.into()),
    }
}

#[allow(clippy::unnecessary_wraps)]
fn builtin_sl_play_clear_marker(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    match sl_object_mut(context, context.arg(0)) {
        Some(object) => {
            object.marker_position = 0;
            Ok(SL_RESULT_SUCCESS.into())
        }
        None => Ok(SL_RESULT_PARAMETER_INVALID.into()),
    }
}

fn builtin_sl_play_get_marker(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let marker = sl_object_mut(context, context.arg(0)).map(|object| object.marker_position);
    match marker {
        Some(marker) => {
            if context.arg(1) != 0 {
                write_u32(context, context.arg(1), marker)?;
            }
            Ok(SL_RESULT_SUCCESS.into())
        }
        None => Ok(SL_RESULT_PARAMETER_INVALID.into()),
    }
}

#[allow(clippy::unnecessary_wraps)]
fn builtin_sl_play_set_position_period(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let period = context.arg(1) as u32;
    match sl_object_mut(context, context.arg(0)) {
        Some(object) => {
            object.position_period = period;
            Ok(SL_RESULT_SUCCESS.into())
        }
        None => Ok(SL_RESULT_PARAMETER_INVALID.into()),
    }
}

fn builtin_sl_play_get_position_period(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let period = sl_object_mut(context, context.arg(0)).map(|object| object.position_period);
    match period {
        Some(period) => {
            if context.arg(1) != 0 {
                write_u32(context, context.arg(1), period)?;
            }
            Ok(SL_RESULT_SUCCESS.into())
        }
        None => Ok(SL_RESULT_PARAMETER_INVALID.into()),
    }
}

fn builtin_sl_bq_enqueue(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    // (bufferQueue, pBuffer, size): capture the PCM, then fire the
    // registered callback (capture consumes instantly, which is the
    // honest behaviour of this backend).
    let this = context.arg(0);
    let buffer = context.arg(1);
    let size = context.arg(2) as usize;
    let Some(object_handle) = sl_object_of(context, this) else {
        return Ok(SL_RESULT_PARAMETER_INVALID.into());
    };
    let (frame_bytes, callback, callback_context) = context
        .state
        .android
        .sl_objects
        .get(&object_handle)
        .map_or((4usize, 0, 0), |object| {
            let frame =
                (object.channel_count.max(1) * (object.bits_per_sample.max(8) / 8)) as usize;
            (
                frame.max(1),
                object.buffer_queue_callback,
                object.buffer_queue_context,
            )
        });
    if size > 0 {
        let bytes = context.read_bytes(buffer, size)?;
        context.state.android.audio.capture(&bytes, frame_bytes);
    }
    if callback != 0 {
        context.call_guest(callback, [this, callback_context, 0, 0, 0, 0, 0, 0])?;
    }
    Ok(SL_RESULT_SUCCESS.into())
}

#[allow(clippy::unnecessary_wraps)]
fn builtin_sl_bq_clear(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    Ok(if sl_object_of(context, context.arg(0)).is_some() {
        SL_RESULT_SUCCESS
    } else {
        SL_RESULT_PARAMETER_INVALID
    }
    .into())
}

fn builtin_sl_bq_get_state(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    // SLBufferQueueState {count u32, playIndex u32}: capture drains
    // instantly, so count is 0 and playIndex counts captured buffers.
    if sl_object_of(context, context.arg(0)).is_none() {
        return Ok(SL_RESULT_PARAMETER_INVALID.into());
    }
    let out = context.arg(1);
    if out != 0 {
        write_u32(context, out, 0)?;
        write_u32(
            context,
            out + 4,
            context.state.android.audio.buffers_captured as u32,
        )?;
    }
    Ok(SL_RESULT_SUCCESS.into())
}

#[allow(clippy::unnecessary_wraps)]
fn builtin_sl_bq_register_callback(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let (callback, ctx) = (context.arg(1), context.arg(2));
    match sl_object_mut(context, context.arg(0)) {
        Some(object) => {
            object.buffer_queue_callback = callback;
            object.buffer_queue_context = ctx;
            Ok(SL_RESULT_SUCCESS.into())
        }
        None => Ok(SL_RESULT_PARAMETER_INVALID.into()),
    }
}

#[allow(clippy::unnecessary_wraps)]
fn builtin_sl_volume_set_level(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let level = context.arg(1) as i32;
    match sl_object_mut(context, context.arg(0)) {
        Some(object) => {
            object.volume_level = level.min(0);
            Ok(SL_RESULT_SUCCESS.into())
        }
        None => Ok(SL_RESULT_PARAMETER_INVALID.into()),
    }
}

fn builtin_sl_volume_get_level(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let level = sl_object_mut(context, context.arg(0)).map(|object| object.volume_level);
    match level {
        Some(level) => {
            if context.arg(1) != 0 {
                write_i32(context, context.arg(1), level)?;
            }
            Ok(SL_RESULT_SUCCESS.into())
        }
        None => Ok(SL_RESULT_PARAMETER_INVALID.into()),
    }
}

fn builtin_sl_volume_get_max(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    if context.arg(1) != 0 {
        write_i32(context, context.arg(1), 0)?;
    }
    Ok(SL_RESULT_SUCCESS.into())
}

#[allow(clippy::unnecessary_wraps)]
fn builtin_sl_volume_set_mute(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let mute = context.arg(1) != 0;
    match sl_object_mut(context, context.arg(0)) {
        Some(object) => {
            object.muted = mute;
            Ok(SL_RESULT_SUCCESS.into())
        }
        None => Ok(SL_RESULT_PARAMETER_INVALID.into()),
    }
}

fn builtin_sl_volume_get_mute(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let muted = sl_object_mut(context, context.arg(0)).map(|object| object.muted);
    match muted {
        Some(muted) => {
            if context.arg(1) != 0 {
                context.write_bytes(context.arg(1), &[u8::from(muted)])?;
            }
            Ok(SL_RESULT_SUCCESS.into())
        }
        None => Ok(SL_RESULT_PARAMETER_INVALID.into()),
    }
}

#[allow(clippy::unnecessary_wraps)]
fn builtin_sl_volume_enable_stereo(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let enable = context.arg(1) != 0;
    match sl_object_mut(context, context.arg(0)) {
        Some(object) => {
            object.stereo_enabled = enable;
            Ok(SL_RESULT_SUCCESS.into())
        }
        None => Ok(SL_RESULT_PARAMETER_INVALID.into()),
    }
}

fn builtin_sl_volume_is_stereo(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let enabled = sl_object_mut(context, context.arg(0)).map(|object| object.stereo_enabled);
    match enabled {
        Some(enabled) => {
            if context.arg(1) != 0 {
                context.write_bytes(context.arg(1), &[u8::from(enabled)])?;
            }
            Ok(SL_RESULT_SUCCESS.into())
        }
        None => Ok(SL_RESULT_PARAMETER_INVALID.into()),
    }
}

#[allow(clippy::unnecessary_wraps)]
fn builtin_sl_volume_set_stereo(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let position = context.arg(1) as i32;
    match sl_object_mut(context, context.arg(0)) {
        Some(object) => {
            object.stereo_position = position.clamp(-1000, 1000);
            Ok(SL_RESULT_SUCCESS.into())
        }
        None => Ok(SL_RESULT_PARAMETER_INVALID.into()),
    }
}

fn builtin_sl_volume_get_stereo(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let position = sl_object_mut(context, context.arg(0)).map(|object| object.stereo_position);
    match position {
        Some(position) => {
            if context.arg(1) != 0 {
                write_i32(context, context.arg(1), position)?;
            }
            Ok(SL_RESULT_SUCCESS.into())
        }
        None => Ok(SL_RESULT_PARAMETER_INVALID.into()),
    }
}

// --- AAudio capture backend ---------------------------------------------------

const AAUDIO_OK: u64 = 0;

fn aaudio_error(code: i64) -> HostReturn {
    HostReturn::from(code)
}

fn aaudio_frame_bytes(builder: &AAudioBuilder) -> usize {
    let sample = match builder.format {
        2 | 4 => 4, // float / I32
        3 => 3,     // I24 packed
        _ => 2,     // I16
    };
    sample * builder.channel_count.max(1) as usize
}

fn builtin_aaudio_create_builder(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let out = context.arg(0);
    if out == 0 {
        return Ok(aaudio_error(-890)); // AAUDIO_ERROR_NULL
    }
    let handle = alloc_handle(context, 16)?;
    context
        .state
        .android
        .aaudio_builders
        .insert(handle, AAudioBuilder::default());
    write_u64(context, out, handle)?;
    Ok(AAUDIO_OK.into())
}

macro_rules! aaudio_builder_setter {
    ($name:ident, $field:ident) => {
        #[allow(clippy::unnecessary_wraps)]
        fn $name(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
            let value = context.arg(1) as i32;
            if let Some(builder) = context
                .state
                .android
                .aaudio_builders
                .get_mut(&context.arg(0))
            {
                builder.$field = value;
            }
            Ok(0u64.into())
        }
    };
}

aaudio_builder_setter!(builtin_aaudio_set_direction, direction);
aaudio_builder_setter!(builtin_aaudio_set_format, format);
aaudio_builder_setter!(builtin_aaudio_set_sample_rate, sample_rate);
aaudio_builder_setter!(builtin_aaudio_set_channels, channel_count);

#[allow(clippy::unnecessary_wraps)]
fn builtin_aaudio_set_noop(_context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    Ok(0u64.into())
}

#[allow(clippy::unnecessary_wraps)]
fn builtin_aaudio_set_data_callback(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    // Recorded but never driven: the capture backend has no device
    // clock pulling frames, so write() is the honest data path.
    let (callback, ctx) = (context.arg(1), context.arg(2));
    if let Some(builder) = context
        .state
        .android
        .aaudio_builders
        .get_mut(&context.arg(0))
    {
        builder.data_callback = callback;
        builder.data_context = ctx;
    }
    Ok(0u64.into())
}

fn builtin_aaudio_open_stream(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let out = context.arg(1);
    let Some(builder) = context
        .state
        .android
        .aaudio_builders
        .get(&context.arg(0))
        .copied()
    else {
        return Ok(aaudio_error(-880)); // AAUDIO_ERROR_INVALID_HANDLE-ish
    };
    if out == 0 {
        return Ok(aaudio_error(-890));
    }
    let handle = alloc_handle(context, 16)?;
    context.state.android.aaudio_streams.insert(
        handle,
        AAudioStreamState {
            builder,
            state: 2, // AAUDIO_STREAM_STATE_OPEN
            frames_written: 0,
            frames_read: 0,
        },
    );
    context.state.android.audio.sample_rate = builder.sample_rate;
    context.state.android.audio.channel_count = builder.channel_count;
    context.state.android.audio.format = builder.format;
    write_u64(context, out, handle)?;
    Ok(AAUDIO_OK.into())
}

#[allow(clippy::unnecessary_wraps)]
fn builtin_aaudio_delete_builder(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    if context
        .state
        .android
        .aaudio_builders
        .remove(&context.arg(0))
        .is_some()
    {
        context.heap.free(context.arg(0));
    }
    Ok(AAUDIO_OK.into())
}

fn builtin_aaudio_write(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    // (stream, buffer, numFrames, timeoutNanos) -> frames written.
    let handle = context.arg(0);
    let buffer = context.arg(1);
    let frames = context.arg(2) as i64;
    let Some(stream) = context.state.android.aaudio_streams.get(&handle).copied() else {
        return Ok(aaudio_error(-880));
    };
    if frames < 0 {
        return Ok(aaudio_error(-889)); // AAUDIO_ERROR_OUT_OF_RANGE-ish
    }
    let frame_bytes = aaudio_frame_bytes(&stream.builder);
    let bytes = context.read_bytes(buffer, frames as usize * frame_bytes)?;
    context.state.android.audio.capture(&bytes, frame_bytes);
    if let Some(stream) = context.state.android.aaudio_streams.get_mut(&handle) {
        stream.frames_written += frames;
    }
    Ok(frames.into())
}

fn builtin_aaudio_read(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    // Capture/input model: no microphone source, reads return silence
    // frames so guest loops make progress without fake audio content.
    let handle = context.arg(0);
    let buffer = context.arg(1);
    let frames = context.arg(2) as i64;
    let Some(stream) = context.state.android.aaudio_streams.get(&handle).copied() else {
        return Ok(aaudio_error(-880));
    };
    if frames < 0 {
        return Ok(aaudio_error(-889));
    }
    let frame_bytes = aaudio_frame_bytes(&stream.builder);
    context.write_bytes(buffer, &vec![0u8; frames as usize * frame_bytes])?;
    if let Some(stream) = context.state.android.aaudio_streams.get_mut(&handle) {
        stream.frames_read += frames;
    }
    Ok(frames.into())
}

macro_rules! aaudio_state_transition {
    ($name:ident, $state:expr) => {
        #[allow(clippy::unnecessary_wraps)]
        fn $name(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
            match context
                .state
                .android
                .aaudio_streams
                .get_mut(&context.arg(0))
            {
                Some(stream) => {
                    stream.state = $state;
                    Ok(AAUDIO_OK.into())
                }
                None => Ok(aaudio_error(-880)),
            }
        }
    };
}

aaudio_state_transition!(builtin_aaudio_request_start, 4); // STARTED
aaudio_state_transition!(builtin_aaudio_request_pause, 6); // PAUSED
aaudio_state_transition!(builtin_aaudio_request_flush, 6); // PAUSED (flushed)
aaudio_state_transition!(builtin_aaudio_request_stop, 8); // STOPPED

#[allow(clippy::unnecessary_wraps)]
fn builtin_aaudio_close(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    if context
        .state
        .android
        .aaudio_streams
        .remove(&context.arg(0))
        .is_some()
    {
        context.heap.free(context.arg(0));
        Ok(AAUDIO_OK.into())
    } else {
        Ok(aaudio_error(-880))
    }
}

macro_rules! aaudio_stream_getter {
    ($name:ident, $value:expr) => {
        #[allow(clippy::unnecessary_wraps)]
        fn $name(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
            let stream = context
                .state
                .android
                .aaudio_streams
                .get(&context.arg(0))
                .copied();
            match stream {
                Some(stream) => {
                    let value: i64 = $value(&stream);
                    Ok(value.into())
                }
                None => Ok(aaudio_error(-880)),
            }
        }
    };
}

aaudio_stream_getter!(builtin_aaudio_get_state, |s: &AAudioStreamState| i64::from(
    s.state
));
aaudio_stream_getter!(builtin_aaudio_get_sample_rate, |s: &AAudioStreamState| {
    i64::from(s.builder.sample_rate)
});
aaudio_stream_getter!(builtin_aaudio_get_channels, |s: &AAudioStreamState| {
    i64::from(s.builder.channel_count)
});
aaudio_stream_getter!(
    builtin_aaudio_get_format,
    |s: &AAudioStreamState| i64::from(s.builder.format)
);
aaudio_stream_getter!(builtin_aaudio_get_capacity, |_: &AAudioStreamState| 8192);
aaudio_stream_getter!(builtin_aaudio_get_burst, |_: &AAudioStreamState| 256);
aaudio_stream_getter!(
    builtin_aaudio_get_frames_written,
    |s: &AAudioStreamState| s.frames_written
);
aaudio_stream_getter!(builtin_aaudio_get_frames_read, |s: &AAudioStreamState| s
    .frames_read);

fn builtin_aaudio_wait_state(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    // (stream, inputState, nextState*, timeoutNanos): state changes are
    // synchronous in the capture backend, so report current state.
    let state = context
        .state
        .android
        .aaudio_streams
        .get(&context.arg(0))
        .map(|stream| stream.state);
    match state {
        Some(state) => {
            if context.arg(2) != 0 {
                write_i32(context, context.arg(2), state)?;
            }
            Ok(AAUDIO_OK.into())
        }
        None => Ok(aaudio_error(-880)),
    }
}

// --- libz ---------------------------------------------------------------------
//
// Real implementations: CRC32 (IEEE, table-driven), Adler32, and
// DEFLATE through `flate2` (rust_backend, already in the workspace
// lockfile via ff-apk-parser). Streaming deflate/inflate keep the
// flate2 state host-side keyed by the guest `state` pointer we hand
// back in the z_stream.

const Z_OK: i64 = 0;
const Z_STREAM_END: i64 = 1;
const Z_BUF_ERROR: i64 = -5;
const Z_STREAM_ERROR: i64 = -2;
const Z_DATA_ERROR: i64 = -3;
const Z_VERSION_ERROR: i64 = -6;

fn crc32_update(mut crc: u32, data: &[u8]) -> u32 {
    crc = !crc;
    for byte in data {
        crc ^= u32::from(*byte);
        for _ in 0..8 {
            crc = (crc >> 1) ^ (0xEDB8_8320 & (0u32.wrapping_sub(crc & 1)));
        }
    }
    !crc
}

fn adler32_update(mut adler: u32, data: &[u8]) -> u32 {
    const MOD: u32 = 65_521;
    let (mut a, mut b) = (adler & 0xffff, adler >> 16);
    for chunk in data.chunks(5552) {
        for byte in chunk {
            a += u32::from(*byte);
            b += a;
        }
        a %= MOD;
        b %= MOD;
    }
    adler = (b << 16) | a;
    adler
}

fn builtin_crc32(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    // crc32(crc, buf, len); buf == NULL returns the initial value.
    let crc = context.arg(0) as u32;
    if context.arg(1) == 0 {
        return Ok(u64::from(crc).into());
    }
    let data = context.read_bytes(context.arg(1), context.arg(2) as usize)?;
    Ok(u64::from(crc32_update(crc, &data)).into())
}

#[allow(clippy::unnecessary_wraps)]
fn builtin_crc32_combine(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    // GF(2) matrix combine, as in zlib's crc32_combine_.
    fn gf2_matrix_times(mat: &[u32; 32], mut vec: u32) -> u32 {
        let mut sum = 0u32;
        let mut index = 0;
        while vec != 0 {
            if vec & 1 != 0 {
                sum ^= mat[index];
            }
            vec >>= 1;
            index += 1;
        }
        sum
    }
    fn gf2_matrix_square(square: &mut [u32; 32], mat: &[u32; 32]) {
        for n in 0..32 {
            square[n] = gf2_matrix_times(mat, mat[n]);
        }
    }
    let (mut crc1, crc2, mut len2) = (
        context.arg(0) as u32,
        context.arg(1) as u32,
        context.arg(2) as i64,
    );
    let mut odd = [0u32; 32];
    let mut even = [0u32; 32];
    odd[0] = 0x82f6_3b78;
    let mut row = 1u32;
    for slot in odd.iter_mut().skip(1) {
        *slot = row;
        row <<= 1;
    }
    gf2_matrix_square(&mut even, &odd);
    gf2_matrix_square(&mut odd, &even);
    loop {
        gf2_matrix_square(&mut even, &odd);
        if len2 & 1 != 0 {
            crc1 = gf2_matrix_times(&even, crc1);
        }
        len2 >>= 1;
        if len2 == 0 {
            break;
        }
        gf2_matrix_square(&mut odd, &even);
        if len2 & 1 != 0 {
            crc1 = gf2_matrix_times(&odd, crc1);
        }
        len2 >>= 1;
        if len2 == 0 {
            break;
        }
    }
    Ok(u64::from(crc1 ^ crc2).into())
}

fn builtin_adler32(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let adler = context.arg(0) as u32;
    if context.arg(1) == 0 {
        return Ok(u64::from(adler).into());
    }
    let data = context.read_bytes(context.arg(1), context.arg(2) as usize)?;
    Ok(u64::from(adler32_update(adler, &data)).into())
}

#[allow(clippy::unnecessary_wraps)]
fn builtin_adler32_combine(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    const MOD: i64 = 65_521;
    let (adler1, adler2, len2) = (
        context.arg(0) as u32,
        context.arg(1) as u32,
        context.arg(2) as i64,
    );
    let rem = len2.rem_euclid(MOD);
    let mut sum1 = i64::from(adler1 & 0xffff);
    let mut sum2 = rem * sum1 % MOD;
    sum1 += i64::from(adler2 & 0xffff) + MOD - 1;
    sum2 += i64::from((adler1 >> 16) & 0xffff) + i64::from((adler2 >> 16) & 0xffff) + MOD - rem;
    if sum1 >= MOD {
        sum1 -= MOD;
    }
    if sum1 >= MOD {
        sum1 -= MOD;
    }
    if sum2 >= MOD << 1 {
        sum2 -= MOD << 1;
    }
    if sum2 >= MOD {
        sum2 -= MOD;
    }
    Ok(u64::from(((sum2 as u32) << 16) | sum1 as u32).into())
}

#[allow(clippy::unnecessary_wraps)]
fn builtin_compress_bound(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let len = context.arg(0);
    Ok((len + (len >> 12) + (len >> 14) + (len >> 25) + 13).into())
}

fn zlib_compress(data: &[u8], level: u32) -> Vec<u8> {
    use std::io::Write as _;
    let mut encoder =
        flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::new(level.min(9)));
    let _ = encoder.write_all(data);
    encoder.finish().unwrap_or_default()
}

fn builtin_compress2(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    // compress2(dest, &destLen, source, sourceLen, level)
    let (dest, dest_len_ptr, source, source_len, level) = (
        context.arg(0),
        context.arg(1),
        context.arg(2),
        context.arg(3) as usize,
        context.arg(4) as i32,
    );
    if dest == 0 || dest_len_ptr == 0 || (source == 0 && source_len > 0) {
        return Ok(Z_STREAM_ERROR.into());
    }
    let capacity = context.memory.read_int(dest_len_ptr, 8)? as usize;
    let data = if source_len == 0 {
        Vec::new()
    } else {
        context.read_bytes(source, source_len)?
    };
    let level = if level < 0 { 6 } else { level as u32 };
    let compressed = zlib_compress(&data, level);
    if compressed.len() > capacity {
        return Ok(Z_BUF_ERROR.into());
    }
    context.write_bytes(dest, &compressed)?;
    write_u64(context, dest_len_ptr, compressed.len() as u64)?;
    Ok(Z_OK.into())
}

fn builtin_compress(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    // compress(dest, &destLen, source, sourceLen): level default.
    context.cpu.x[4] = u64::MAX; // -1 = Z_DEFAULT_COMPRESSION
    builtin_compress2(context)
}

fn builtin_uncompress(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    // uncompress(dest, &destLen, source, sourceLen)
    use std::io::Read as _;
    let (dest, dest_len_ptr, source, source_len) = (
        context.arg(0),
        context.arg(1),
        context.arg(2),
        context.arg(3) as usize,
    );
    if dest == 0 || dest_len_ptr == 0 || source == 0 {
        return Ok(Z_STREAM_ERROR.into());
    }
    let capacity = context.memory.read_int(dest_len_ptr, 8)? as usize;
    let data = context.read_bytes(source, source_len)?;
    let mut decoder = flate2::read::ZlibDecoder::new(&data[..]);
    let mut out = Vec::new();
    if decoder.read_to_end(&mut out).is_err() {
        return Ok(Z_DATA_ERROR.into());
    }
    if out.len() > capacity {
        return Ok(Z_BUF_ERROR.into());
    }
    context.write_bytes(dest, &out)?;
    write_u64(context, dest_len_ptr, out.len() as u64)?;
    Ok(Z_OK.into())
}

/// z_stream field offsets (AArch64 LP64 layout, 112 bytes).
mod zstream {
    pub const NEXT_IN: u64 = 0;
    pub const AVAIL_IN: u64 = 8;
    pub const TOTAL_IN: u64 = 16;
    pub const NEXT_OUT: u64 = 24;
    pub const AVAIL_OUT: u64 = 32;
    pub const TOTAL_OUT: u64 = 40;
    pub const MSG: u64 = 48;
    pub const STATE: u64 = 56;
    pub const ADLER: u64 = 96;
}

fn zstream_state(context: &HostContext<'_>, stream: u64) -> HostResult<u64> {
    Ok(context.memory.read_int(stream + zstream::STATE, 8)?)
}

fn z_init(
    context: &mut HostContext<'_>,
    deflate: bool,
    window_bits: i32,
    level: i32,
) -> HostResult<HostReturn> {
    // (strm, level, version, stream_size) / inflate: (strm, version, size)
    // with windowBits folded in for the Init2_ forms by the callers.
    let stream = context.arg(0);
    if stream == 0 {
        return Ok(Z_STREAM_ERROR.into());
    }
    // Version string check is lenient: accept NULL or "1.x".
    let version_ptr = if deflate {
        context.arg(2)
    } else {
        context.arg(1)
    };
    if version_ptr != 0 {
        let version = context.read_cstring_lossy(version_ptr)?;
        if !version.starts_with("1.") && !version.starts_with("2.") {
            return Ok(Z_VERSION_ERROR.into());
        }
    }
    let state = alloc_handle(context, 16)?;
    let zlib_header = window_bits > 0;
    let entry = if deflate {
        let level = if level < 0 { 6 } else { level.min(9) as u32 };
        ZState::Deflate(Box::new(flate2::Compress::new(
            flate2::Compression::new(level),
            zlib_header,
        )))
    } else {
        ZState::Inflate(Box::new(flate2::Decompress::new(zlib_header)))
    };
    context.state.android.z_streams.insert(state, entry);
    write_u64(context, stream + zstream::STATE, state)?;
    write_u64(context, stream + zstream::TOTAL_IN, 0)?;
    write_u64(context, stream + zstream::TOTAL_OUT, 0)?;
    write_u64(context, stream + zstream::MSG, 0)?;
    write_u32(context, stream + zstream::ADLER, u32::from(deflate))?;
    Ok(Z_OK.into())
}

fn builtin_deflate_init(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let level = context.arg(1) as i32;
    z_init(context, true, 15, level)
}

fn builtin_deflate_init2(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    // (strm, level, method, windowBits, memLevel, strategy, version, size)
    // version/size ride in x6/x7; z_init reads version from x2 for
    // deflate, so move it there first.
    let level = context.arg(1) as i32;
    let window_bits = context.arg(3) as i32;
    context.cpu.x[2] = context.arg(6);
    z_init(context, true, window_bits, level)
}

fn builtin_inflate_init(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    z_init(context, false, 15, 0)
}

fn builtin_inflate_init2(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    // (strm, windowBits, version, size): version in x2, z_init reads x1.
    let window_bits = context.arg(1) as i32;
    context.cpu.x[1] = context.arg(2);
    z_init(context, false, window_bits, 0)
}

fn z_run(context: &mut HostContext<'_>, deflate: bool) -> HostResult<HostReturn> {
    // deflate(strm, flush) / inflate(strm, flush)
    let stream = context.arg(0);
    let flush = context.arg(1) as i32;
    if stream == 0 {
        return Ok(Z_STREAM_ERROR.into());
    }
    let state_ptr = zstream_state(context, stream)?;
    let next_in = context.memory.read_int(stream + zstream::NEXT_IN, 8)?;
    let avail_in = read_u32(context, stream + zstream::AVAIL_IN)? as usize;
    let next_out = context.memory.read_int(stream + zstream::NEXT_OUT, 8)?;
    let avail_out = read_u32(context, stream + zstream::AVAIL_OUT)? as usize;
    let input = if avail_in == 0 {
        Vec::new()
    } else {
        context.read_bytes(next_in, avail_in)?
    };
    let mut output = vec![0u8; avail_out];
    let Some(state) = context.state.android.z_streams.get_mut(&state_ptr) else {
        return Ok(Z_STREAM_ERROR.into());
    };
    let (consumed, produced, status) = match state {
        ZState::Deflate(compress) if deflate => {
            let before_in = compress.total_in();
            let before_out = compress.total_out();
            let flush_mode = match flush {
                1 | 2 => flate2::FlushCompress::Partial,
                3 => flate2::FlushCompress::Sync,
                4 => flate2::FlushCompress::Finish,
                _ => flate2::FlushCompress::None,
            };
            match compress.compress(&input, &mut output, flush_mode) {
                Ok(status) => (
                    (compress.total_in() - before_in) as usize,
                    (compress.total_out() - before_out) as usize,
                    status,
                ),
                Err(_) => return Ok(Z_STREAM_ERROR.into()),
            }
        }
        ZState::Inflate(decompress) if !deflate => {
            let before_in = decompress.total_in();
            let before_out = decompress.total_out();
            let flush_mode = if flush == 4 {
                flate2::FlushDecompress::Finish
            } else {
                flate2::FlushDecompress::None
            };
            match decompress.decompress(&input, &mut output, flush_mode) {
                Ok(status) => (
                    (decompress.total_in() - before_in) as usize,
                    (decompress.total_out() - before_out) as usize,
                    status,
                ),
                Err(_) => return Ok(Z_DATA_ERROR.into()),
            }
        }
        _ => return Ok(Z_STREAM_ERROR.into()),
    };
    if produced > 0 {
        context.write_bytes(next_out, &output[..produced])?;
    }
    write_u64(
        context,
        stream + zstream::NEXT_IN,
        next_in + consumed as u64,
    )?;
    write_u32(
        context,
        stream + zstream::AVAIL_IN,
        (avail_in - consumed) as u32,
    )?;
    let total_in = context.memory.read_int(stream + zstream::TOTAL_IN, 8)?;
    write_u64(
        context,
        stream + zstream::TOTAL_IN,
        total_in + consumed as u64,
    )?;
    write_u64(
        context,
        stream + zstream::NEXT_OUT,
        next_out + produced as u64,
    )?;
    write_u32(
        context,
        stream + zstream::AVAIL_OUT,
        (avail_out - produced) as u32,
    )?;
    let total_out = context.memory.read_int(stream + zstream::TOTAL_OUT, 8)?;
    write_u64(
        context,
        stream + zstream::TOTAL_OUT,
        total_out + produced as u64,
    )?;
    Ok(match status {
        flate2::Status::StreamEnd => Z_STREAM_END,
        flate2::Status::Ok | flate2::Status::BufError => {
            if produced == 0 && consumed == 0 && avail_out == 0 {
                Z_BUF_ERROR
            } else {
                Z_OK
            }
        }
    }
    .into())
}

fn builtin_deflate(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    z_run(context, true)
}

fn builtin_inflate(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    z_run(context, false)
}

fn z_end(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let stream = context.arg(0);
    if stream == 0 {
        return Ok(Z_STREAM_ERROR.into());
    }
    let state_ptr = zstream_state(context, stream)?;
    if context.state.android.z_streams.remove(&state_ptr).is_some() {
        context.heap.free(state_ptr);
        write_u64(context, stream + zstream::STATE, 0)?;
        Ok(Z_OK.into())
    } else {
        Ok(Z_STREAM_ERROR.into())
    }
}

fn builtin_deflate_end(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    z_end(context)
}

fn builtin_inflate_end(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    z_end(context)
}

fn z_reset(context: &mut HostContext<'_>, deflate: bool) -> HostResult<HostReturn> {
    let stream = context.arg(0);
    if stream == 0 {
        return Ok(Z_STREAM_ERROR.into());
    }
    let state_ptr = zstream_state(context, stream)?;
    match context.state.android.z_streams.get_mut(&state_ptr) {
        Some(ZState::Deflate(compress)) if deflate => compress.reset(),
        Some(ZState::Inflate(decompress)) if !deflate => decompress.reset(false),
        _ => return Ok(Z_STREAM_ERROR.into()),
    }
    write_u64(context, stream + zstream::TOTAL_IN, 0)?;
    write_u64(context, stream + zstream::TOTAL_OUT, 0)?;
    Ok(Z_OK.into())
}

fn builtin_deflate_reset(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    z_reset(context, true)
}

fn builtin_inflate_reset(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    z_reset(context, false)
}

fn guest_cstring(context: &mut HostContext<'_>, text: &str) -> HostResult<u64> {
    let address = alloc_handle(context, text.len() + 1)?;
    let mut bytes = text.as_bytes().to_vec();
    bytes.push(0);
    context.write_bytes(address, &bytes)?;
    Ok(address)
}

fn builtin_zlib_version(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    if context.state.android.zlib_version_ptr == 0 {
        let ptr = guest_cstring(context, "1.3.1")?;
        context.state.android.zlib_version_ptr = ptr;
    }
    Ok(context.state.android.zlib_version_ptr.into())
}

fn builtin_zerror(context: &mut HostContext<'_>) -> HostResult<HostReturn> {
    let code = context.arg(0) as i32;
    if let Some(ptr) = context.state.android.zerror_ptrs.get(&code).copied() {
        return Ok(ptr.into());
    }
    let text = match code {
        0 | 1 => "stream end",
        2 => "need dictionary",
        -1 => "file error",
        -2 => "stream error",
        -3 => "data error",
        -4 => "insufficient memory",
        -5 => "buffer error",
        -6 => "incompatible version",
        _ => "unknown error",
    };
    let ptr = guest_cstring(context, text)?;
    context.state.android.zerror_ptrs.insert(code, ptr);
    Ok(ptr.into())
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
    // record_arg: buffer[*(u32*)(base+0x13b0)++] = (u8)x0, buffer at
    // base+0x13b8; ret. Destructor-order probe.
    const RECORD_ARG: u64 = 0x4c0;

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
        code(
            &mut buf,
            RECORD_ARG,
            &[
                0xB000_0001, // adrp x1, 0x1000
                0x910E_C021, // add x1, x1, #0x3b0 (counter)
                0xB940_0022, // ldr w2, [x1]
                0x9100_2023, // add x3, x1, #8 (buffer)
                0x3822_6860, // strb w0, [x3, x2]
                0x1100_0442, // add w2, w2, #1
                0xB900_0022, // str w2, [x1]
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
    /// Minimal stored-entry ZIP (an APK is a ZIP) with the given
    /// entries, for asset tests.
    fn build_apk(entries: &[(&str, &[u8])]) -> Vec<u8> {
        let mut out = Vec::new();
        let mut central = Vec::new();
        for (name, data) in entries {
            let offset = out.len() as u32;
            let crc = crc32_update(0, data);
            out.extend_from_slice(&0x0403_4b50u32.to_le_bytes());
            out.extend_from_slice(&20u16.to_le_bytes()); // version
            out.extend_from_slice(&0u16.to_le_bytes()); // flags
            out.extend_from_slice(&0u16.to_le_bytes()); // stored
            out.extend_from_slice(&0u16.to_le_bytes()); // time
            out.extend_from_slice(&0u16.to_le_bytes()); // date
            out.extend_from_slice(&crc.to_le_bytes());
            out.extend_from_slice(&(data.len() as u32).to_le_bytes());
            out.extend_from_slice(&(data.len() as u32).to_le_bytes());
            out.extend_from_slice(&(name.len() as u16).to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes()); // extra
            out.extend_from_slice(name.as_bytes());
            out.extend_from_slice(data);

            central.extend_from_slice(&0x0201_4b50u32.to_le_bytes());
            central.extend_from_slice(&20u16.to_le_bytes());
            central.extend_from_slice(&20u16.to_le_bytes());
            central.extend_from_slice(&0u16.to_le_bytes());
            central.extend_from_slice(&0u16.to_le_bytes());
            central.extend_from_slice(&0u16.to_le_bytes());
            central.extend_from_slice(&0u16.to_le_bytes());
            central.extend_from_slice(&crc.to_le_bytes());
            central.extend_from_slice(&(data.len() as u32).to_le_bytes());
            central.extend_from_slice(&(data.len() as u32).to_le_bytes());
            central.extend_from_slice(&(name.len() as u16).to_le_bytes());
            central.extend_from_slice(&0u16.to_le_bytes()); // extra
            central.extend_from_slice(&0u16.to_le_bytes()); // comment
            central.extend_from_slice(&0u16.to_le_bytes()); // disk
            central.extend_from_slice(&0u16.to_le_bytes()); // internal attrs
            central.extend_from_slice(&0u32.to_le_bytes()); // external attrs
            central.extend_from_slice(&offset.to_le_bytes());
            central.extend_from_slice(name.as_bytes());
        }
        let central_offset = out.len() as u32;
        out.extend_from_slice(&central);
        out.extend_from_slice(&0x0605_4b50u32.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
        out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
        out.extend_from_slice(&(central.len() as u32).to_le_bytes());
        out.extend_from_slice(&central_offset.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out
    }

    fn guest_scratch(process: &mut GuestProcess, size: u64) -> u64 {
        stub_call(process, "malloc", [size, 0, 0, 0, 0, 0, 0, 0])
    }

    #[test]
    fn guest_reads_asset_from_synthetic_apk() {
        let mut process = load_minimal();
        let apk = build_apk(&[
            ("assets/data/hello.txt", b"hello-asset"),
            ("assets/top.bin", &[1, 2, 3, 4]),
            ("classes.dex", b"not-an-asset"),
        ]);
        let count = process
            .bridge_mut()
            .expect("bridge")
            .set_assets_apk(apk)
            .expect("assets from apk");
        assert_eq!(count, 2);
        let manager = stub_call(&mut process, "AAssetManager_fromJava", [0; 8]);
        assert_ne!(manager, 0);
        let scratch = guest_scratch(&mut process, 256);
        write_guest(&mut process, scratch, b"data/hello.txt\0");
        let asset = stub_call(
            &mut process,
            "AAssetManager_open",
            [manager, scratch, 0, 0, 0, 0, 0, 0],
        );
        assert_ne!(asset, 0);
        assert_eq!(
            stub_call(
                &mut process,
                "AAsset_getLength",
                [asset, 0, 0, 0, 0, 0, 0, 0]
            ),
            11
        );
        let buffer = scratch + 64;
        assert_eq!(
            stub_call(
                &mut process,
                "AAsset_read",
                [asset, buffer, 5, 0, 0, 0, 0, 0]
            ),
            5
        );
        assert_eq!(&read_guest(&process, buffer, 5), b"hello");
        assert_eq!(
            stub_call(
                &mut process,
                "AAsset_getRemainingLength",
                [asset, 0, 0, 0, 0, 0, 0, 0]
            ),
            6
        );
        // Seek back and read through the buffer form.
        assert_eq!(
            stub_call(&mut process, "AAsset_seek", [asset, 6, 0, 0, 0, 0, 0, 0]),
            6
        );
        let whole = stub_call(
            &mut process,
            "AAsset_getBuffer",
            [asset, 0, 0, 0, 0, 0, 0, 0],
        );
        assert_ne!(whole, 0);
        assert_eq!(&read_guest(&process, whole, 11), b"hello-asset");
        assert_eq!(
            stub_call(
                &mut process,
                "AAsset_isAllocated",
                [asset, 0, 0, 0, 0, 0, 0, 0]
            ),
            1
        );
        stub_call(&mut process, "AAsset_close", [asset, 0, 0, 0, 0, 0, 0, 0]);
        // Missing asset and bad manager fail as NULL, not a fake handle.
        write_guest(&mut process, scratch, b"nope.txt\0");
        assert_eq!(
            stub_call(
                &mut process,
                "AAssetManager_open",
                [manager, scratch, 0, 0, 0, 0, 0, 0]
            ),
            0
        );
        assert_eq!(
            stub_call(
                &mut process,
                "AAssetManager_open",
                [0xdead, scratch, 0, 0, 0, 0, 0, 0]
            ),
            0
        );
        // Configuration model round-trips through guest calls.
        let config = stub_call(&mut process, "AConfiguration_new", [0; 8]);
        assert_eq!(
            stub_call(
                &mut process,
                "AConfiguration_getDensity",
                [config, 0, 0, 0, 0, 0, 0, 0]
            ),
            320
        );
        stub_call(
            &mut process,
            "AConfiguration_setDensity",
            [config, 420, 0, 0, 0, 0, 0, 0],
        );
        assert_eq!(
            stub_call(
                &mut process,
                "AConfiguration_getDensity",
                [config, 0, 0, 0, 0, 0, 0, 0]
            ),
            420
        );
        write_guest(&mut process, scratch, b"es\0");
        stub_call(
            &mut process,
            "AConfiguration_setLanguage",
            [config, scratch, 0, 0, 0, 0, 0, 0],
        );
        stub_call(
            &mut process,
            "AConfiguration_getLanguage",
            [config, buffer, 0, 0, 0, 0, 0, 0],
        );
        assert_eq!(&read_guest(&process, buffer, 2), b"es");
    }

    #[test]
    fn guest_reads_injected_touch_and_looper_events() {
        let mut process = load_minimal();
        let base = process.config().load_base;
        let _ = base;
        process
            .bridge_mut()
            .expect("bridge")
            .inject_touch_event(0, 123.5, 456.25, 0);
        process
            .bridge_mut()
            .expect("bridge")
            .inject_key_event(0, 29, 0); // AKEYCODE_A
        assert_eq!(stub_call(&mut process, "AInputQueue_hasEvents", [0; 8]), 1);
        let scratch = guest_scratch(&mut process, 256);
        assert_eq!(
            stub_call(
                &mut process,
                "AInputQueue_getEvent",
                [0, scratch, 0, 0, 0, 0, 0, 0]
            ),
            0
        );
        let event = process.read_u64(scratch).unwrap();
        assert_ne!(event, 0);
        assert_eq!(
            stub_call(
                &mut process,
                "AInputEvent_getType",
                [event, 0, 0, 0, 0, 0, 0, 0]
            ),
            AINPUT_EVENT_TYPE_MOTION as u64
        );
        assert_eq!(
            stub_call(
                &mut process,
                "AMotionEvent_getAction",
                [event, 0, 0, 0, 0, 0, 0, 0]
            ),
            0
        );
        assert_eq!(
            stub_call(
                &mut process,
                "AMotionEvent_getPointerCount",
                [event, 0, 0, 0, 0, 0, 0, 0]
            ),
            1
        );
        // Float getters return in s0.
        let get_x = process
            .bridge()
            .expect("bridge")
            .stub_address("AMotionEvent_getX")
            .unwrap();
        assert!(matches!(
            process.call(get_x, [event, 0, 0, 0, 0, 0, 0, 0], 1000),
            CallOutcome::Returned(_)
        ));
        let x = f32::from_bits(process.interpreter().cpu.v[0] as u32);
        assert_eq!(x, 123.5);
        stub_call(
            &mut process,
            "AInputQueue_finishEvent",
            [0, event, 1, 0, 0, 0, 0, 0],
        );
        // Key event next.
        assert_eq!(
            stub_call(
                &mut process,
                "AInputQueue_getEvent",
                [0, scratch, 0, 0, 0, 0, 0, 0]
            ),
            0
        );
        let event = process.read_u64(scratch).unwrap();
        assert_eq!(
            stub_call(
                &mut process,
                "AInputEvent_getType",
                [event, 0, 0, 0, 0, 0, 0, 0]
            ),
            AINPUT_EVENT_TYPE_KEY as u64
        );
        assert_eq!(
            stub_call(
                &mut process,
                "AKeyEvent_getKeyCode",
                [event, 0, 0, 0, 0, 0, 0, 0]
            ),
            29
        );
        // Queue drained: getEvent reports empty, hasEvents 0.
        assert_eq!(
            stub_call(
                &mut process,
                "AInputQueue_getEvent",
                [0, scratch, 0, 0, 0, 0, 0, 0]
            ),
            u64::MAX
        );
        assert_eq!(stub_call(&mut process, "AInputQueue_hasEvents", [0; 8]), 0);
        // Looper: injected event polls out with ident/fd/data; empty is
        // ALOOPER_POLL_TIMEOUT (-3); wake is -1.
        let looper = stub_call(&mut process, "ALooper_prepare", [1, 0, 0, 0, 0, 0, 0, 0]);
        assert_ne!(looper, 0);
        assert_eq!(stub_call(&mut process, "ALooper_forThread", [0; 8]), looper);
        process
            .bridge_mut()
            .expect("bridge")
            .inject_looper_event(7, 42, 1, 0x1234);
        assert_eq!(
            stub_call(
                &mut process,
                "ALooper_pollOnce",
                [0, scratch, scratch + 8, scratch + 16, 0, 0, 0, 0]
            ),
            7
        );
        assert_eq!(process.read_u64(scratch).unwrap() as u32, 42);
        assert_eq!(process.read_u64(scratch + 16).unwrap(), 0x1234);
        assert_eq!(
            stub_call(&mut process, "ALooper_pollOnce", [0, 0, 0, 0, 0, 0, 0, 0]),
            (-3i64) as u64
        );
        stub_call(&mut process, "ALooper_wake", [looper, 0, 0, 0, 0, 0, 0, 0]);
        assert_eq!(
            stub_call(&mut process, "ALooper_pollOnce", [0, 0, 0, 0, 0, 0, 0, 0]),
            (-1i64) as u64
        );
    }

    #[test]
    fn guest_audio_pcm_is_captured_opensl_and_aaudio() {
        let mut process = load_minimal();
        let base = process.config().load_base;
        let scratch = guest_scratch(&mut process, 4096);
        let call_at = |process: &mut GuestProcess, address: u64, args: [u64; 8]| match process
            .call(address, args, 1_000_000)
        {
            CallOutcome::Returned(value) => value,
            other => panic!("call at {address:#x} failed: {other:?}"),
        };
        let vtable_fn = |process: &GuestProcess, object: u64, index: u64| {
            let vtable = process.read_u64(object).unwrap();
            process.read_u64(vtable + index * 8).unwrap()
        };
        // slCreateEngine(&engine, 0, NULL, 0, NULL, NULL)
        assert_eq!(
            stub_call(
                &mut process,
                "slCreateEngine",
                [scratch, 0, 0, 0, 0, 0, 0, 0]
            ),
            0
        );
        let engine = process.read_u64(scratch).unwrap();
        assert_ne!(engine, 0);
        // (*engine)->Realize(engine, 0); GetInterface(engine, SL_IID_ENGINE, &iface)
        let realize = vtable_fn(&process, engine, 0);
        assert_eq!(
            call_at(&mut process, realize, [engine, 0, 0, 0, 0, 0, 0, 0]),
            0
        );
        let get_interface = vtable_fn(&process, engine, 3);
        let iid_engine = process
            .bridge()
            .expect("bridge")
            .stub_address("SL_IID_ENGINE")
            .unwrap();
        assert_eq!(
            call_at(
                &mut process,
                get_interface,
                [engine, iid_engine, scratch + 8, 0, 0, 0, 0, 0]
            ),
            0
        );
        let engine_iface = process.read_u64(scratch + 8).unwrap();
        // CreateOutputMix(engineIface, &mix, 0, NULL, NULL) — vtable idx 7.
        let create_mix = vtable_fn(&process, engine_iface, 7);
        assert_eq!(
            call_at(
                &mut process,
                create_mix,
                [engine_iface, scratch + 16, 0, 0, 0, 0, 0, 0]
            ),
            0
        );
        // CreateAudioPlayer with PCM format: 2ch, 48kHz (milliHz), 16-bit.
        let format = scratch + 64;
        write_guest(&mut process, format, &2u32.to_le_bytes()); // SL_DATAFORMAT_PCM
        write_guest(&mut process, format + 4, &2u32.to_le_bytes());
        write_guest(&mut process, format + 8, &48_000_000u32.to_le_bytes());
        write_guest(&mut process, format + 12, &16u32.to_le_bytes());
        let source = scratch + 128;
        write_guest(&mut process, source, &0u64.to_le_bytes()); // locator
        write_guest(&mut process, source + 8, &format.to_le_bytes());
        let create_player = vtable_fn(&process, engine_iface, 2);
        assert_eq!(
            call_at(
                &mut process,
                create_player,
                [engine_iface, scratch + 24, source, 0, 0, 0, 0, 0]
            ),
            0
        );
        let player = process.read_u64(scratch + 24).unwrap();
        assert_ne!(player, 0);
        // Buffer queue interface + callback (guest ONCE_INIT increments
        // a counter at base+0x13b0), then Enqueue 480 frames of PCM.
        let player_get_interface = vtable_fn(&process, player, 3);
        let iid_bq = process
            .bridge()
            .expect("bridge")
            .stub_address("SL_IID_ANDROIDSIMPLEBUFFERQUEUE")
            .unwrap();
        assert_eq!(
            call_at(
                &mut process,
                player_get_interface,
                [player, iid_bq, scratch + 32, 0, 0, 0, 0, 0]
            ),
            0
        );
        let queue = process.read_u64(scratch + 32).unwrap();
        let register_callback = vtable_fn(&process, queue, 3);
        write_guest(&mut process, base + 0x13b0, &[0; 8]);
        assert_eq!(
            call_at(
                &mut process,
                register_callback,
                [queue, base + ONCE_INIT, 0, 0, 0, 0, 0, 0]
            ),
            0
        );
        let pcm = scratch + 512;
        write_guest(&mut process, pcm, &vec![0x5au8; 480 * 4]);
        let enqueue = vtable_fn(&process, queue, 0);
        assert_eq!(
            call_at(&mut process, enqueue, [queue, pcm, 480 * 4, 0, 0, 0, 0, 0]),
            0
        );
        let capture = process.bridge().expect("bridge").audio_capture();
        assert_eq!(capture.bytes_captured(), 480 * 4);
        assert_eq!(capture.frames_captured(), 480);
        assert_eq!(capture.buffers_captured(), 1);
        assert_eq!(capture.sample_rate(), 48_000);
        assert_eq!(capture.channel_count(), 2);
        assert!(capture.pcm().iter().all(|byte| *byte == 0x5a));
        // Buffer callback fired exactly once.
        assert_eq!(process.read_u64(base + 0x13b0).unwrap() as u32, 1);
        // Play interface state round-trip.
        let iid_play = process
            .bridge()
            .expect("bridge")
            .stub_address("SL_IID_PLAY")
            .unwrap();
        assert_eq!(
            call_at(
                &mut process,
                player_get_interface,
                [player, iid_play, scratch + 40, 0, 0, 0, 0, 0]
            ),
            0
        );
        let play = process.read_u64(scratch + 40).unwrap();
        let set_play_state = vtable_fn(&process, play, 0);
        assert_eq!(
            call_at(&mut process, set_play_state, [play, 3, 0, 0, 0, 0, 0, 0]),
            0
        );
        let get_play_state = vtable_fn(&process, play, 1);
        assert_eq!(
            call_at(
                &mut process,
                get_play_state,
                [play, scratch + 48, 0, 0, 0, 0, 0, 0]
            ),
            0
        );
        assert_eq!(process.read_u64(scratch + 48).unwrap() as u32, 3);

        // AAudio: builder -> stream -> write 240 frames -> state.
        assert_eq!(
            stub_call(
                &mut process,
                "AAudio_createStreamBuilder",
                [scratch, 0, 0, 0, 0, 0, 0, 0]
            ),
            0
        );
        let builder = process.read_u64(scratch).unwrap();
        stub_call(
            &mut process,
            "AAudioStreamBuilder_setSampleRate",
            [builder, 44_100, 0, 0, 0, 0, 0, 0],
        );
        stub_call(
            &mut process,
            "AAudioStreamBuilder_setChannelCount",
            [builder, 1, 0, 0, 0, 0, 0, 0],
        );
        assert_eq!(
            stub_call(
                &mut process,
                "AAudioStreamBuilder_openStream",
                [builder, scratch + 8, 0, 0, 0, 0, 0, 0]
            ),
            0
        );
        let stream = process.read_u64(scratch + 8).unwrap();
        assert_eq!(
            stub_call(
                &mut process,
                "AAudioStream_requestStart",
                [stream, 0, 0, 0, 0, 0, 0, 0]
            ),
            0
        );
        assert_eq!(
            stub_call(
                &mut process,
                "AAudioStream_getState",
                [stream, 0, 0, 0, 0, 0, 0, 0]
            ),
            4
        );
        assert_eq!(
            stub_call(
                &mut process,
                "AAudioStream_write",
                [stream, pcm, 240, 0, 0, 0, 0, 0]
            ),
            240
        );
        assert_eq!(
            stub_call(
                &mut process,
                "AAudioStream_getFramesWritten",
                [stream, 0, 0, 0, 0, 0, 0, 0]
            ),
            240
        );
        let capture = process.bridge().expect("bridge").audio_capture();
        assert_eq!(capture.frames_captured(), 480 + 240);
        assert_eq!(capture.sample_rate(), 44_100);
        assert_eq!(
            stub_call(
                &mut process,
                "AAudioStream_close",
                [stream, 0, 0, 0, 0, 0, 0, 0]
            ),
            0
        );
    }

    #[test]
    fn guest_libz_crc_adler_and_deflate_roundtrip() {
        let mut process = load_minimal();
        let scratch = guest_scratch(&mut process, 8192);
        write_guest(&mut process, scratch, b"123456789");
        assert_eq!(
            stub_call(&mut process, "crc32", [0, scratch, 9, 0, 0, 0, 0, 0]),
            0xCBF4_3926
        );
        write_guest(&mut process, scratch, b"Wikipedia");
        assert_eq!(
            stub_call(&mut process, "adler32", [1, scratch, 9, 0, 0, 0, 0, 0]),
            0x11E6_0398
        );
        // compress2 -> uncompress round-trip.
        let payload: Vec<u8> = (0..2000u32).map(|i| (i % 251) as u8).collect();
        let source = scratch + 1024;
        write_guest(&mut process, source, &payload);
        let bound = stub_call(&mut process, "compressBound", [2000, 0, 0, 0, 0, 0, 0, 0]);
        assert!(bound > 2000);
        let dest = scratch + 4096;
        let dest_len = scratch + 512;
        write_guest(&mut process, dest_len, &bound.to_le_bytes());
        assert_eq!(
            stub_call(
                &mut process,
                "compress2",
                [dest, dest_len, source, 2000, 6, 0, 0, 0]
            ),
            0
        );
        let compressed_len = process.read_u64(dest_len).unwrap();
        assert!(compressed_len < 2000, "deflate shrinks: {compressed_len}");
        let back = scratch + 6144;
        write_guest(&mut process, dest_len, &2000u64.to_le_bytes());
        assert_eq!(
            stub_call(
                &mut process,
                "uncompress",
                [back, dest_len, dest, compressed_len, 0, 0, 0, 0]
            ),
            0
        );
        assert_eq!(process.read_u64(dest_len).unwrap(), 2000);
        assert_eq!(read_guest(&process, back, 2000), payload);
        // Streaming deflate -> inflate through z_stream structs.
        let stream = scratch + 256;
        write_guest(&mut process, stream, &[0u8; 112]);
        write_guest(&mut process, scratch + 384, b"1.3.1\0");
        assert_eq!(
            stub_call(
                &mut process,
                "deflateInit_",
                [stream, 6, scratch + 384, 112, 0, 0, 0, 0]
            ),
            0
        );
        write_guest(&mut process, stream, &source.to_le_bytes()); // next_in
        write_guest(&mut process, stream + 8, &2000u32.to_le_bytes()); // avail_in
        write_guest(&mut process, stream + 24, &dest.to_le_bytes()); // next_out
        write_guest(&mut process, stream + 32, &2048u32.to_le_bytes()); // avail_out
        assert_eq!(
            stub_call(&mut process, "deflate", [stream, 4, 0, 0, 0, 0, 0, 0]),
            1 // Z_STREAM_END
        );
        let total_out = process.read_u64(stream + 40).unwrap();
        assert!(total_out > 0 && total_out < 2000);
        assert_eq!(
            stub_call(&mut process, "deflateEnd", [stream, 0, 0, 0, 0, 0, 0, 0]),
            0
        );
        write_guest(&mut process, stream, &[0u8; 112]);
        assert_eq!(
            stub_call(
                &mut process,
                "inflateInit_",
                [stream, scratch + 384, 112, 0, 0, 0, 0, 0]
            ),
            0
        );
        write_guest(&mut process, stream, &dest.to_le_bytes());
        write_guest(&mut process, stream + 8, &(total_out as u32).to_le_bytes());
        write_guest(&mut process, stream + 24, &back.to_le_bytes());
        write_guest(&mut process, stream + 32, &2048u32.to_le_bytes());
        assert_eq!(
            stub_call(&mut process, "inflate", [stream, 0, 0, 0, 0, 0, 0, 0]),
            1
        );
        assert_eq!(process.read_u64(stream + 40).unwrap(), 2000);
        assert_eq!(read_guest(&process, back, 2000), payload);
        assert_eq!(
            stub_call(&mut process, "inflateEnd", [stream, 0, 0, 0, 0, 0, 0, 0]),
            0
        );
    }
    #[test]
    fn cxa_atexit_destructors_run_in_reverse_order_on_exit() {
        let mut process = load_minimal();
        let base = process.config().load_base;
        let dso = process
            .bridge()
            .unwrap()
            .stub_address("__dso_handle")
            .expect("__dso_handle resolves");
        assert_eq!(dso, DSO_HANDLE_ADDRESS);
        for arg in [1u64, 2, 3] {
            assert_eq!(
                stub_call(
                    &mut process,
                    "__cxa_atexit",
                    [base + RECORD_ARG, arg, dso, 0, 0, 0, 0, 0]
                ),
                0
            );
        }
        assert_eq!(process.bridge().unwrap().state().pending_atexit(), 3);
        let exit = process.bridge().unwrap().stub_address("exit").unwrap();
        assert_eq!(
            process.call(exit, [5, 0, 0, 0, 0, 0, 0, 0], 100_000),
            CallOutcome::Exited(5)
        );
        // Reverse registration order: 3, 2, 1.
        assert_eq!(read_guest(&process, base + 0x13b8, 3), vec![3, 2, 1]);
        assert_eq!(process.bridge().unwrap().state().pending_atexit(), 0);
    }

    #[test]
    fn cxa_finalize_runs_only_that_dso_and_exit_immediate_skips() {
        let mut process = load_minimal();
        let base = process.config().load_base;
        let dso_a = DSO_HANDLE_ADDRESS;
        let dso_b = DSO_HANDLE_ADDRESS + 0x100;
        for (arg, dso) in [(1u64, dso_a), (2, dso_b), (3, dso_a)] {
            stub_call(
                &mut process,
                "__cxa_atexit",
                [base + RECORD_ARG, arg, dso, 0, 0, 0, 0, 0],
            );
        }
        stub_call(&mut process, "__cxa_finalize", [dso_a, 0, 0, 0, 0, 0, 0, 0]);
        assert_eq!(read_guest(&process, base + 0x13b8, 2), vec![3, 1]);
        assert_eq!(process.bridge().unwrap().state().pending_atexit(), 1);
        // _exit does not run the remaining destructor.
        let exit = process.bridge().unwrap().stub_address("_exit").unwrap();
        assert_eq!(
            process.call(exit, [9, 0, 0, 0, 0, 0, 0, 0], 100_000),
            CallOutcome::Exited(9)
        );
        assert_eq!(process.bridge().unwrap().state().pending_atexit(), 1);
    }

    #[test]
    fn stack_chk_fail_aborts_with_recorded_message() {
        let mut process = load_minimal();
        let guard = process
            .bridge()
            .unwrap()
            .stub_address("__stack_chk_guard")
            .expect("__stack_chk_guard resolves");
        assert_eq!(guard, STACK_CHK_GUARD_ADDRESS);
        let canary = process.read_u64(guard).unwrap();
        assert_ne!(canary, 0);
        assert_eq!(canary & 0xff, 0);
        let fail = process
            .bridge()
            .unwrap()
            .stub_address("__stack_chk_fail")
            .unwrap();
        assert_eq!(
            process.call(fail, [0; 8], 100_000),
            CallOutcome::Exited(ABORT_EXIT_CODE)
        );
        let entries = process.bridge().unwrap().log().entries();
        assert!(entries
            .iter()
            .any(|entry| entry.render().contains("__stack_chk_fail")));
    }

    #[test]
    fn operator_new_delete_and_aligned_variants() {
        let mut process = load_minimal();
        let ptr = stub_call(&mut process, "_Znwm", [64, 0, 0, 0, 0, 0, 0, 0]);
        assert_ne!(ptr, 0);
        assert_eq!(ptr % 16, 0);
        write_guest(&mut process, ptr, b"object");
        assert_eq!(
            stub_call(
                &mut process,
                "malloc_usable_size",
                [ptr, 0, 0, 0, 0, 0, 0, 0]
            ),
            64
        );
        stub_call(&mut process, "_ZdlPv", [ptr, 0, 0, 0, 0, 0, 0, 0]);
        // Aligned new honours the alignment; aligned delete frees it.
        let aligned = stub_call(
            &mut process,
            "_ZnwmSt11align_val_t",
            [32, 256, 0, 0, 0, 0, 0, 0],
        );
        assert_eq!(aligned % 256, 0);
        stub_call(
            &mut process,
            "_ZdlPvSt11align_val_t",
            [aligned, 256, 0, 0, 0, 0, 0, 0],
        );
        // nothrow new on an impossible size returns null, not abort.
        assert_eq!(
            stub_call(
                &mut process,
                "_ZnwmRKSt9nothrow_t",
                [u64::MAX, 0, 0, 0, 0, 0, 0, 0]
            ),
            0
        );
    }

    #[test]
    fn cxa_guard_static_initialization() {
        let mut process = load_minimal();
        let base = process.config().load_base;
        let guard = base + 0x1200;
        write_guest(&mut process, guard, &[0u8; 8]);
        // First acquire: caller must initialize.
        assert_eq!(
            stub_call(
                &mut process,
                "__cxa_guard_acquire",
                [guard, 0, 0, 0, 0, 0, 0, 0]
            ),
            1
        );
        stub_call(
            &mut process,
            "__cxa_guard_release",
            [guard, 0, 0, 0, 0, 0, 0, 0],
        );
        // Second acquire: already initialized.
        assert_eq!(
            stub_call(
                &mut process,
                "__cxa_guard_acquire",
                [guard, 0, 0, 0, 0, 0, 0, 0]
            ),
            0
        );
        // Abort resets an in-progress guard so init can retry.
        write_guest(&mut process, guard, &[0u8; 8]);
        assert_eq!(
            stub_call(
                &mut process,
                "__cxa_guard_acquire",
                [guard, 0, 0, 0, 0, 0, 0, 0]
            ),
            1
        );
        stub_call(
            &mut process,
            "__cxa_guard_abort",
            [guard, 0, 0, 0, 0, 0, 0, 0],
        );
        assert_eq!(
            stub_call(
                &mut process,
                "__cxa_guard_acquire",
                [guard, 0, 0, 0, 0, 0, 0, 0]
            ),
            1
        );
    }

    #[test]
    fn system_properties_semaphores_and_auxval() {
        let mut process = load_minimal();
        let base = process.config().load_base;
        let scratch = base + 0x1200;
        write_guest(&mut process, scratch, b"ro.build.version.sdk\0");
        let len = stub_call(
            &mut process,
            "__system_property_get",
            [scratch, scratch + 64, 0, 0, 0, 0, 0, 0],
        );
        assert_eq!(len, 2);
        assert_eq!(read_guest(&process, scratch + 64, 3), b"34\0");
        let handle = stub_call(
            &mut process,
            "__system_property_find",
            [scratch, 0, 0, 0, 0, 0, 0, 0],
        );
        assert_ne!(handle, 0);
        write_guest(&mut process, scratch, b"ro.nope.missing\0");
        assert_eq!(
            stub_call(
                &mut process,
                "__system_property_find",
                [scratch, 0, 0, 0, 0, 0, 0, 0]
            ),
            0
        );
        // getauxval(AT_PAGESZ) and an unknown type failing honestly.
        assert_eq!(
            stub_call(&mut process, "getauxval", [6, 0, 0, 0, 0, 0, 0, 0]),
            4096
        );
        assert_eq!(
            stub_call(&mut process, "getauxval", [999, 0, 0, 0, 0, 0, 0, 0]),
            u64::MAX
        );
        // Semaphore round-trip; trywait on zero is EAGAIN.
        let sem = scratch + 256;
        assert_eq!(
            stub_call(&mut process, "sem_init", [sem, 0, 1, 0, 0, 0, 0, 0]),
            0
        );
        assert_eq!(
            stub_call(&mut process, "sem_wait", [sem, 0, 0, 0, 0, 0, 0, 0]),
            0
        );
        assert_eq!(
            stub_call(&mut process, "sem_trywait", [sem, 0, 0, 0, 0, 0, 0, 0]),
            u64::MAX
        );
        assert_eq!(
            process.read_u64(ERRNO_ADDRESS).unwrap() as u32 as i32,
            EAGAIN
        );
        assert_eq!(
            stub_call(&mut process, "sem_post", [sem, 0, 0, 0, 0, 0, 0, 0]),
            0
        );
        assert_eq!(
            stub_call(
                &mut process,
                "sem_getvalue",
                [sem, scratch + 512, 0, 0, 0, 0, 0, 0]
            ),
            0
        );
        assert_eq!(process.read_u64(scratch + 512).unwrap() as u32, 1);
    }
}
