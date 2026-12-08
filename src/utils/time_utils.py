import time, atexit, threading, functools, os, json, sys
from collections import defaultdict

class _Timer:
    def __init__(self):
        self._lock = threading.Lock()
        self._stacks = defaultdict(list)  # per-thread stack of (name, t0, child_dur)
        self._stats = defaultdict(lambda: {"total":0.0, "count":0, "max":0.0})

    def span(self, name: str):
        tid = threading.get_ident()
        st = self._stacks[tid]
        t0 = time.perf_counter()
        st.append((name, t0, 0.0))

        class _CM:
            def __enter__(_): return _
            def __exit__(_, exc_type, exc, tb):
                t1 = time.perf_counter()
                nm, t0i, child = st.pop()
                dur = t1 - t0i
                excl = dur - child
                with self._lock:
                    s = self._stats[nm]
                    s["total"] += excl
                    s["count"] += 1
                    if excl > s["max"]: s["max"] = excl
                if st:
                    # add *inclusive* time into parent's child accumulator
                    pn, pt0, pchild = st[-1]
                    st[-1] = (pn, pt0, pchild + dur)
        return _CM()

    def timed(self, name: str | None = None):
        def deco(fn):
            label = name or f"{fn.__module__}.{fn.__qualname__}"
            @functools.wraps(fn)
            def wrap(*a, **k):
                with self.span(label):
                    return fn(*a, **k)
            return wrap
        return deco

    def _rows(self):
        with self._lock:
            return sorted(
                ((v["total"], v["count"], v["max"], k) for k, v in self._stats.items()),
                reverse=True
            )

    def report(self, top: int = 50, file=sys.stdout):
        rows = self._rows()
        print("\n=== Timer report (exclusive time) ===", file=file)
        print(f"{'Total(s)':>10} {'Count':>7} {'Avg(ms)':>9} {'Max(ms)':>9}  Label", file=file)
        for tot, cnt, mx, label in rows[:top]:
            avg = (tot/cnt*1000) if cnt else 0.0
            print(f"{tot:10.3f} {cnt:7d} {avg:9.2f} {mx*1000:9.2f}  {label}", file=file)

    def dump_json(self):
        out = os.getenv("TIMER_OUT")
        if not out: return
        data = {}
        with self._lock:
            for k, v in self._stats.items():
                data[k] = {"total": v["total"], "count": v["count"], "max": v["max"]}
        path = f"{out}.{os.getpid()}.json"
        with open(path, "w") as f:
            json.dump(data, f)

timer = _Timer()

def _finalize():
    timer.report()
    timer.dump_json()

atexit.register(_finalize)