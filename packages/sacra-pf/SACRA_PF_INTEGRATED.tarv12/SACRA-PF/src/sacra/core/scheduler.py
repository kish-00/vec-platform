"""Non-preemptive fixed-allocation insertion scheduler (paper Eq. 10).

Each execution context (vehicle CPU or MEC server) owns a pool of cores; each
core keeps a sorted list of busy intervals [start, end). A task with duration
tau and ready time r is placed at the earliest time t >= r such that some core
is continuously free for tau (insertion into gaps allowed).

Eq.(10) instantaneous capacity constraint: at any instant t the set of tasks
running on a context occupies at most one interval per core, i.e. the number
of concurrently running tasks never exceeds the core count. This holds by
construction of the interval placement (verified in tests).
"""
from bisect import insort


class CorePool:
    """A fixed set of identical cores with insertion scheduling."""
    __slots__ = ("n_cores", "busy")

    def __init__(self, n_cores: int):
        self.n_cores = n_cores
        self.busy = [[] for _ in range(n_cores)]   # per-core sorted (start, end)

    def earliest_slot(self, ready: float, dur: float) -> float:
        """Earliest start >= ready with `dur` free on some core (insertion)."""
        best = None
        for core in self.busy:
            cur = ready
            for (s, e) in core:
                if e <= cur:
                    continue
                if s - cur >= dur:
                    break
                cur = max(cur, e)
            else:
                pass
            if best is None or cur < best:
                best = cur
        return best

    def earliest_slot_core(self, ready: float, dur: float):
        """As earliest_slot but also returns the core index chosen.

        Fast path: if some core is entirely free from `ready` onward, the
        answer is `ready` itself and the scan stops early (cannot improve).
        """
        best, best_core = None, 0
        for ci, core in enumerate(self.busy):
            if not core or core[-1][1] <= ready:
                cur = ready                      # whole tail free
            else:
                cur = ready
                for (s, e) in core:
                    if e <= cur:
                        continue
                    if s - cur >= dur:
                        break
                    cur = max(cur, e)
            if best is None or cur < best:
                best, best_core = cur, ci
                if best == ready:
                    break                        # cannot do better
        return best, best_core

    def allocate(self, ready: float, dur: float):
        """Place a task of length dur at the earliest slot >= ready.

        Returns a rollback token (core_index, (start, end)); the ACTUAL start
        is the scanned earliest slot, never earlier than `ready`, and the
        interval never overlaps existing ones (Eq. 10 capacity by construction).
        """
        s0, ci = self.earliest_slot_core(ready, dur)
        tok = (ci, (s0, s0 + dur))
        insort(self.busy[ci], tok[1])
        return tok

    def rollback(self, token):
        ci, interval = token
        self.busy[ci].remove(interval)

    def load_at(self, t: float) -> float:
        """Instantaneous utilisation proxy: fraction of cores busy at t."""
        n = sum(1 for core in self.busy for (s, e) in core if s <= t < e)
        return n / max(1, self.n_cores)
