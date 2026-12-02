// fork() and the extension modules (docs/decisions/0012-fork.md): a child made by fork() has only
// the forking thread, with copies of the parent's locks and of its thread pools' records.
//
// - hold_across_fork<get>(): the mutex get() returns is locked before a fork and unlocked after it
//   in the parent and in the child, so that the child's copy is free (a lock another thread held
//   at the fork stays locked in the child otherwise). Register once per module copy.
// - The OpenMP team guard (petakit5d._ext.core only): GNU libgomp keeps a pool of worker threads
//   per calling thread after a region of more than one thread; a child's region on the forking
//   thread takes the parent's workers, which the child does not have, and waits for them forever.
//   Before a fork the forking thread's idle team is released (omp_pause_resource_all), so that the
//   child starts without one and libgomp makes it a new one of the size its kernels ask for. The
//   parent's next region makes its team again. Built where the runtime is GNU libgomp with
//   omp_pause_resource_all (Linux, PK5D_OPENMP_PAUSE); LLVM's libomp (macOS) handles fork itself,
//   and Windows has no fork.
//   A team that may be a parent's is never released: releasing it waits for threads that are not
//   in the process. Only the first thread of a process that loaded core after it was forked
//   without exec can hold one; core marks that thread "stale" when it loads, the package clears
//   the mark when the process had no OpenMP runtime at its start (petakit5d._ext.load).
#pragma once

#include <mutex>

#if !defined(_WIN32)
#include <pthread.h>
#endif

#if defined(PK5D_OPENMP_PAUSE)
#include <dirent.h>
#include <omp.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

#include <atomic>
#include <cstdio>
#include <cstring>
#endif

namespace pk5d::fork {

// get()'s mutex locked before a fork, unlocked after it in the parent and the child (false where
// there is no fork, or when the handlers could not be registered)
template <std::mutex& (*get)()>
inline bool hold_across_fork() {
#if !defined(_WIN32)
    return pthread_atfork(+[] { get().lock(); }, +[] { get().unlock(); }, +[] { get().unlock(); }) == 0;
#else
    return false;
#endif
}

// the team guard's state, as petakit5d._ext.core.fork_guard() reports it
struct GuardState {
    bool built = false;      // compiled in (PK5D_OPENMP_PAUSE)
    bool installed = false;  // the fork handlers registered
    bool stale = false;      // the first thread's team may be a parent's: never released
    long released = 0;       // forks before which the forking thread's team was released (or it had none)
    long skipped = 0;        // forks by the stale thread (its team kept)
};

#if defined(PK5D_OPENMP_PAUSE)
namespace detail {

inline std::atomic<long>& stale_tid() {
    static std::atomic<long> t{0};
    return t;
}
inline std::atomic<long>& n_released() {
    static std::atomic<long> n{0};
    return n;
}
inline std::atomic<long>& n_skipped() {
    static std::atomic<long> n{0};
    return n;
}
inline bool& installed() {
    static bool i = false;
    return i;
}
// whether this thread's last fork kept its team (two threads may fork at once)
inline bool& kept_here() {
    static thread_local bool k = false;
    return k;
}

// (glibc 2.28 has no gettid())
inline long this_tid() { return static_cast<long>(syscall(SYS_gettid)); }

// the process was made by fork() without exec: PF_FORKNOEXEC (0x40) in the flags of its first
// thread, field 9 of /proc/self/stat (after the name in brackets); false when it can't be read
inline bool forked_without_exec() {
    std::FILE* f = std::fopen("/proc/self/stat", "r");
    if (f == nullptr) return false;
    char buf[1024];
    const size_t n = std::fread(buf, 1, sizeof(buf) - 1, f);
    std::fclose(f);
    buf[n] = 0;
    const char* p = std::strrchr(buf, ')');
    char state = 0;
    long ppid = 0, pgrp = 0, session = 0, tty = 0, tpgid = 0;
    unsigned long flags = 0;
    if (p == nullptr ||
        std::sscanf(p + 1, " %c %ld %ld %ld %ld %ld %lu", &state, &ppid, &pgrp, &session, &tty, &tpgid, &flags) != 7) {
        return false;
    }
    return (flags & 0x40UL) != 0;
}

// the threads of the process (/proc/self/task), or 0 when they can't be counted
inline int task_count() {
    DIR* d = opendir("/proc/self/task");
    if (d == nullptr) return 0;
    int n = 0;
    while (const struct dirent* e = readdir(d)) {
        if (e->d_name[0] != '.') n++;
    }
    closedir(d);
    return n;
}

// whether the package's before-fork hook counted this thread's release for its coming fork (the
// count only: the prepare handler releases again in any case)
inline bool& counted_here() {
    static thread_local bool c = false;
    return c;
}

// this thread's team released (-1 inside a parallel region: nothing released there; 0 also
// without a team, where it is a check of the thread's own state)
inline bool release_team() { return omp_pause_resource_all(omp_pause_soft) == 0; }

// workers of a team whose thread just ended end on their own, unwinding (pthread_exit) through the
// loader's lock where the unwinder takes it (glibc before 2.35, or a libgcc without
// _dl_find_object); a child with a copy of that lock held hangs at its own next release (its
// workers' unwinding), exception or module load. So the fork waits while the process's thread
// count changes (checked every 0.2 ms, about 10 ms at most; once it has fallen, two equal checks
// in a row), in the prepare handler, next to the clone: it only sleeps and reads /proc, so it
// can't deadlock there. This narrows the race; it doesn't close it (decision 0012).
inline void wait_for_ending_threads() {
    int n = task_count();
    bool fell = false;
    int equal = 0;
    for (int i = 0; i < 50 && n > 0; i++) {
        struct timespec pause_200us = {0, 200000};
        nanosleep(&pause_200us, nullptr);
        const int m = task_count();
        if (m == n) {
            if (!fell || ++equal >= 2) break;
        } else {
            fell = fell || m < n;
            equal = 0;
            n = m;
        }
    }
}

inline void prepare() {
    kept_here() = stale_tid().load(std::memory_order_relaxed) == this_tid();
    const bool counted = counted_here();
    counted_here() = false;
    if (kept_here()) {
        n_skipped().fetch_add(1, std::memory_order_relaxed);
        return;
    }
    // always, also after the hook's release: a team the thread made since (another before-fork
    // hook), or a fork the hook didn't precede (made in C), is released here
    if (release_team() && !counted) n_released().fetch_add(1, std::memory_order_relaxed);
    wait_for_ending_threads();
}

// the child's first thread is the forking thread: stale if its team was kept
inline void child() { stale_tid().store(kept_here() ? this_tid() : 0, std::memory_order_relaxed); }

}  // namespace detail
#endif

// registers the team guard once (core's import); whether it is installed
inline bool install_team_guard() {
#if defined(PK5D_OPENMP_PAUSE)
    static const bool done = [] {
        if (detail::forked_without_exec()) detail::stale_tid().store(static_cast<long>(getpid()));
        detail::installed() = pthread_atfork(detail::prepare, nullptr, detail::child) == 0;
        return detail::installed();
    }();
    return done;
#else
    return false;
#endif
}

// before a fork made through Python (the package's before-fork hook calls it without the interpreter
// lock): the release, so that a thread that holds the loader's lock and needs the interpreter lock
// (a dl_iterate_phdr callback in Python) can finish while the released workers unwind through that
// lock. The prepare handler releases again (then a no-op) and waits for ending threads.
inline void release_before_fork() {
#if defined(PK5D_OPENMP_PAUSE)
    if (!detail::installed() || detail::stale_tid().load(std::memory_order_relaxed) == detail::this_tid()) return;
    if (detail::release_team()) {
        detail::n_released().fetch_add(1, std::memory_order_relaxed);
        detail::counted_here() = true;
    }
#endif
}

// the process had no OpenMP runtime when it started (the package knows): no team came with the fork
inline void clear_stale() {
#if defined(PK5D_OPENMP_PAUSE)
    detail::stale_tid().store(0, std::memory_order_relaxed);
#endif
}

inline GuardState team_guard_state() {
    GuardState s;
#if defined(PK5D_OPENMP_PAUSE)
    s.built = true;
    s.installed = detail::installed();
    s.stale = detail::stale_tid().load(std::memory_order_relaxed) != 0;
    s.released = detail::n_released().load(std::memory_order_relaxed);
    s.skipped = detail::n_skipped().load(std::memory_order_relaxed);
#endif
    return s;
}

}  // namespace pk5d::fork
