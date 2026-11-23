"""Constrain the Linux subprocess before parsing uploaded bytes."""

import ctypes
import errno
import resource

# Python, NumPy, ONNX and ONNX Runtime are imported before entering this filter.
# Only already-open pipes remain available for job input/output.
SYSCALLS = (
    "read", "write", "readv", "writev", "close", "fstat", "newfstatat",
    "lseek", "fcntl", "mmap", "mprotect", "munmap", "mremap", "madvise", "brk",
    "futex", "sched_getaffinity", "sched_yield", "getcpu", "getpid", "gettid",
    "getuid", "getgid", "geteuid", "getegid", "clock_gettime", "clock_getres",
    "gettimeofday", "getrandom", "getrusage", "uname", "nanosleep", "clock_nanosleep",
    "rt_sigaction", "rt_sigprocmask", "rt_sigreturn", "sigaltstack",
    "restart_syscall", "exit", "exit_group",
)


def restrict_process():
    memory = 512 * 1024 * 1024
    resource.setrlimit(resource.RLIMIT_AS, (memory, memory))
    resource.setrlimit(resource.RLIMIT_CPU, (90, 91))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))

    seccomp = ctypes.CDLL("libseccomp.so.2")
    seccomp.seccomp_init.argtypes = [ctypes.c_uint32]
    seccomp.seccomp_init.restype = ctypes.c_void_p
    seccomp.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
    seccomp.seccomp_syscall_resolve_name.restype = ctypes.c_int
    seccomp.seccomp_rule_add.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint]
    seccomp.seccomp_rule_add.restype = ctypes.c_int
    seccomp.seccomp_load.argtypes = [ctypes.c_void_p]
    seccomp.seccomp_load.restype = ctypes.c_int
    seccomp.seccomp_release.argtypes = [ctypes.c_void_p]
    seccomp.seccomp_release.restype = None

    context = seccomp.seccomp_init(0x00050000 | errno.EPERM)  # SCMP_ACT_ERRNO
    if not context:
        raise RuntimeError("Seccomp could not initialize.")
    try:
        for name in SYSCALLS:
            number = seccomp.seccomp_syscall_resolve_name(name.encode("ascii"))
            if number >= 0 and seccomp.seccomp_rule_add(context, 0x7FFF0000, number, 0) < 0:
                raise RuntimeError("A seccomp rule could not be enabled.")
        if seccomp.seccomp_load(context) < 0:
            raise RuntimeError("The inference process could not enter its sandbox.")
    finally:
        seccomp.seccomp_release(context)
