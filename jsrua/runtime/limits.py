"""Linux bootstrap shared by the Python and JS workers."""
import ctypes as c
import errno
import resource


def restrict():
    # No path operations (including /proc), sockets, process creation, exec,
    # ptrace, signals to other processes or descriptor transfer.
    lib = c.CDLL("libseccomp.so.2")
    lib.seccomp_init.restype = c.c_void_p
    ctx = c.c_void_p(lib.seccomp_init(0x00050000 | errno.EPERM))
    if not ctx:
        raise RuntimeError("seccomp init")
    names = ("read write close exit exit_group brk mmap munmap mremap mprotect "
             "madvise futex clock_gettime gettimeofday rt_sigaction rt_sigreturn "
             "rt_sigprocmask sigaltstack getpid gettid getrandom sched_yield")
    for name in names.split():
        num = lib.seccomp_syscall_resolve_name(name.encode())
        if num >= 0 and lib.seccomp_rule_add(ctx, 0x7fff0000, num, 0):
            raise RuntimeError("seccomp rule")
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_CPU, (15, 16))
    limit = 1536 * 1024 * 1024
    resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
    if c.CDLL(None).prctl(38, 1, 0, 0, 0) or lib.seccomp_load(ctx):
        raise RuntimeError("seccomp unavailable")
