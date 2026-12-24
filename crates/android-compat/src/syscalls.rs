//! AArch64 Linux/Android syscall numbers and how the runtime must treat
//! each one. Classification only: nothing here executes a syscall.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SyscallClass {
    /// Can be forwarded to the host kernel once arguments (fds, pointers)
    /// are translated.
    ForwardToHost,
    /// Must be emulated inside the runtime (guest memory, threads, signals).
    EmulateInRuntime,
    /// Must not be provided; guest gets an error.
    Blocked,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SyscallInfo {
    pub number: u32,
    pub name: &'static str,
    pub class: SyscallClass,
    pub note: &'static str,
}

const fn sc(
    number: u32,
    name: &'static str,
    class: SyscallClass,
    note: &'static str,
) -> SyscallInfo {
    SyscallInfo {
        number,
        name,
        class,
        note,
    }
}

use SyscallClass::{Blocked, EmulateInRuntime, ForwardToHost};

/// Relevant AArch64 generic syscall numbers (asm-generic numbering, which
/// Android on arm64 uses).
pub static SYSCALLS: &[SyscallInfo] = &[
    sc(17, "getcwd", ForwardToHost, "virtual app working directory"),
    sc(19, "eventfd2", EmulateInRuntime, "guest fd table"),
    sc(20, "epoll_create1", EmulateInRuntime, "guest fd table"),
    sc(21, "epoll_ctl", EmulateInRuntime, "guest fd table"),
    sc(
        22,
        "epoll_pwait",
        EmulateInRuntime,
        "guest fd table and signal mask",
    ),
    sc(23, "dup", EmulateInRuntime, "guest fd table"),
    sc(24, "dup3", EmulateInRuntime, "guest fd table"),
    sc(
        25,
        "fcntl",
        EmulateInRuntime,
        "fd flags live in the guest table",
    ),
    sc(
        29,
        "ioctl",
        Blocked,
        "device ioctls are not forwarded blindly",
    ),
    sc(34, "mkdirat", ForwardToHost, "path translation required"),
    sc(35, "unlinkat", ForwardToHost, "path translation required"),
    sc(40, "mount", Blocked, "no mount operations for guest code"),
    sc(
        43,
        "statfs",
        EmulateInRuntime,
        "report virtual filesystem, not host layout",
    ),
    sc(48, "faccessat", ForwardToHost, "path translation required"),
    sc(49, "chdir", EmulateInRuntime, "virtual working directory"),
    sc(
        56,
        "openat",
        EmulateInRuntime,
        "path translation plus guest fd table",
    ),
    sc(57, "close", EmulateInRuntime, "guest fd table"),
    sc(59, "pipe2", EmulateInRuntime, "guest fd table"),
    sc(62, "lseek", ForwardToHost, "after fd translation"),
    sc(63, "read", ForwardToHost, "after fd and buffer translation"),
    sc(
        64,
        "write",
        ForwardToHost,
        "after fd and buffer translation",
    ),
    sc(
        66,
        "writev",
        ForwardToHost,
        "after fd and iovec translation",
    ),
    sc(67, "pread64", ForwardToHost, "after fd translation"),
    sc(68, "pwrite64", ForwardToHost, "after fd translation"),
    sc(
        78,
        "readlinkat",
        ForwardToHost,
        "path translation; /proc/self links are virtual",
    ),
    sc(79, "newfstatat", ForwardToHost, "path translation required"),
    sc(80, "fstat", ForwardToHost, "after fd translation"),
    sc(93, "exit", EmulateInRuntime, "guest thread teardown"),
    sc(94, "exit_group", EmulateInRuntime, "guest process teardown"),
    sc(
        96,
        "set_tid_address",
        EmulateInRuntime,
        "guest TLS/thread identity",
    ),
    sc(
        98,
        "futex",
        EmulateInRuntime,
        "guest synchronisation over host futex or runtime queues",
    ),
    sc(
        99,
        "set_robust_list",
        EmulateInRuntime,
        "guest thread state",
    ),
    sc(
        101,
        "nanosleep",
        ForwardToHost,
        "host sleep; signal interruption semantics differ",
    ),
    sc(
        105,
        "init_module",
        Blocked,
        "kernel modules are never loaded for guest code",
    ),
    sc(
        113,
        "clock_gettime",
        ForwardToHost,
        "clock id mapping exists in this crate",
    ),
    sc(
        117,
        "ptrace",
        Blocked,
        "no tracing of host or guest from inside the sandbox",
    ),
    sc(124, "sched_yield", ForwardToHost, "host scheduler"),
    sc(
        129,
        "kill",
        EmulateInRuntime,
        "only guest pids may be signalled",
    ),
    sc(
        131,
        "tgkill",
        EmulateInRuntime,
        "only guest threads may be signalled",
    ),
    sc(
        134,
        "rt_sigaction",
        EmulateInRuntime,
        "guest signal dispositions",
    ),
    sc(
        135,
        "rt_sigprocmask",
        EmulateInRuntime,
        "guest signal masks",
    ),
    sc(
        139,
        "rt_sigreturn",
        EmulateInRuntime,
        "guest signal frame unwinding in the translator",
    ),
    sc(142, "reboot", Blocked, "never"),
    sc(
        160,
        "uname",
        EmulateInRuntime,
        "must not leak host identity as a device fingerprint",
    ),
    sc(
        167,
        "prctl",
        EmulateInRuntime,
        "only safe options; name setting is guest-local",
    ),
    sc(172, "getpid", EmulateInRuntime, "virtual guest pid"),
    sc(174, "getuid", EmulateInRuntime, "virtual Android app uid"),
    sc(178, "gettid", EmulateInRuntime, "virtual guest tid"),
    sc(
        198,
        "socket",
        EmulateInRuntime,
        "guest fd table plus network policy",
    ),
    sc(200, "bind", ForwardToHost, "after fd translation"),
    sc(201, "listen", ForwardToHost, "after fd translation"),
    sc(202, "accept", EmulateInRuntime, "new guest fd allocation"),
    sc(203, "connect", ForwardToHost, "after fd translation"),
    sc(
        206,
        "sendto",
        ForwardToHost,
        "after fd and buffer translation",
    ),
    sc(
        207,
        "recvfrom",
        ForwardToHost,
        "after fd and buffer translation",
    ),
    sc(
        208,
        "setsockopt",
        ForwardToHost,
        "option filtering required",
    ),
    sc(209, "getsockopt", ForwardToHost, "after fd translation"),
    sc(214, "brk", EmulateInRuntime, "guest heap break"),
    sc(215, "munmap", EmulateInRuntime, "guest address space"),
    sc(216, "mremap", EmulateInRuntime, "guest address space"),
    sc(
        220,
        "clone",
        EmulateInRuntime,
        "guest thread creation; flags must be filtered",
    ),
    sc(
        221,
        "execve",
        Blocked,
        "guest code must not replace the runtime process",
    ),
    sc(
        222,
        "mmap",
        EmulateInRuntime,
        "guest address space; file mappings need translation",
    ),
    sc(
        226,
        "mprotect",
        EmulateInRuntime,
        "guest page protections; W^X policy",
    ),
    sc(
        233,
        "madvise",
        EmulateInRuntime,
        "guest address space hints",
    ),
    sc(
        261,
        "prlimit64",
        EmulateInRuntime,
        "virtual resource limits",
    ),
    sc(276, "renameat2", ForwardToHost, "path translation required"),
    sc(
        278,
        "getrandom",
        ForwardToHost,
        "host entropy; this is how arc4random gets wired",
    ),
    sc(
        283,
        "membarrier",
        EmulateInRuntime,
        "translator memory-model coordination",
    ),
    sc(
        293,
        "rseq",
        Blocked,
        "restartable sequences need translator support first",
    ),
    sc(
        435,
        "clone3",
        Blocked,
        "use filtered clone until clone3 semantics are modelled",
    ),
    sc(
        437,
        "openat2",
        EmulateInRuntime,
        "path translation plus guest fd table",
    ),
];

#[must_use]
pub fn classify(number: u32) -> Option<&'static SyscallInfo> {
    SYSCALLS.iter().find(|s| s.number == number)
}

#[must_use]
pub fn classify_name(name: &str) -> Option<&'static SyscallInfo> {
    SYSCALLS.iter().find(|s| s.name == name)
}

/// Unknown syscalls default to blocked: fail closed.
#[must_use]
pub fn class_or_blocked(number: u32) -> SyscallClass {
    classify(number).map_or(SyscallClass::Blocked, |s| s.class)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn known_numbers_classify() {
        assert_eq!(classify(63).map(|s| s.name), Some("read"));
        assert_eq!(
            classify(222).map(|s| s.class),
            Some(SyscallClass::EmulateInRuntime)
        );
        assert_eq!(classify(98).map(|s| s.name), Some("futex"));
        assert_eq!(classify_name("rt_sigaction").map(|s| s.number), Some(134));
        assert_eq!(classify_name("openat").map(|s| s.number), Some(56));
    }

    #[test]
    fn dangerous_syscalls_are_blocked() {
        for name in [
            "execve",
            "mount",
            "ptrace",
            "reboot",
            "init_module",
            "clone3",
        ] {
            assert_eq!(
                classify_name(name).map(|s| s.class),
                Some(SyscallClass::Blocked),
                "{name} must be blocked"
            );
        }
    }

    #[test]
    fn unknown_syscalls_fail_closed_and_numbers_are_unique() {
        assert_eq!(class_or_blocked(9999), SyscallClass::Blocked);
        let mut numbers: Vec<u32> = SYSCALLS.iter().map(|s| s.number).collect();
        numbers.sort_unstable();
        numbers.dedup();
        assert_eq!(numbers.len(), SYSCALLS.len());
    }
}
