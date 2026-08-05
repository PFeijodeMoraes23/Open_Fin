"""utils/resource_guard.py — keep the dashboard scrapers strictly subordinate to
the machine's priority research jobs.

Author: Pedro Feijo de Moraes

These scrapers are the LOWEST-priority workload on this machine: the user's
python/julia research jobs must never be starved of RAM or CPU by them, and must
never be pushed toward OOM. Three cooperative mechanisms, all stdlib (ctypes on
Windows, /proc + os.nice elsewhere):

1. :func:`set_low_priority` — the scraper de-prioritises ITSELF at startup
   (Windows BELOW_NORMAL/IDLE priority class, POSIX ``nice``). We only ever lower
   our own priority; other processes are never touched, suspended, or killed.
2. :class:`ResourceGate` — checked before every batch of work. If free RAM falls
   below ``pause_below_gb`` (or an external pause sentinel file exists), the
   scraper *pauses in place* and re-checks every ``poll`` seconds, resuming only
   once free RAM recovers past ``resume_above_gb`` (hysteresis, so it doesn't
   flap on the boundary). Work already checkpointed as shards is never lost
   while paused.

   RAM — not CPU — is the gating signal by design. The priority jobs legitimately
   run the CPU at ~100% for hours; since this workload is network-bound (it sleeps
   on sockets, not on the scheduler), a CPU threshold would park it forever while
   costing the priority jobs nothing. CPU courtesy is delivered by mechanism (1)
   instead, which is what the Windows scheduler actually acts on. A
   ``cpu_pause_pct`` condition is still available but defaults to OFF.
3. The pause sentinel — a file path any supervisor (the Open_Finance_Competition
   runner's watchdog) can create to force an immediate, global pause, and delete
   to resume.

Memory pressure is judged on FREE PHYSICAL RAM, deliberately not on our own
footprint: what matters is the headroom left for the priority jobs.
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

IS_WINDOWS = sys.platform == "win32"


# --------------------------------------------------------------------------- #
# Memory
# --------------------------------------------------------------------------- #
def free_ram_gb() -> float | None:
    """Free physical RAM in GiB, or None if it cannot be determined."""
    if IS_WINDOWS:
        try:
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong),
                            ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong),
                            ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong),
                            ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong),
                            ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

            st = MEMORYSTATUSEX()
            st.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
                return st.ullAvailPhys / (1024 ** 3)
        except Exception:
            pass
        try:                                    # PowerShell CIM fallback (KiB)
            out = subprocess.run(
                ["powershell", "-NoProfile", "-Command",
                 "(Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory"],
                capture_output=True, text=True, timeout=20)
            return float(out.stdout.strip()) / (1024 ** 2)
        except Exception:
            return None
    try:                                        # Linux
        info = {}
        for line in Path("/proc/meminfo").read_text().splitlines():
            k, _, v = line.partition(":")
            info[k.strip()] = v.strip()
        kb = info.get("MemAvailable") or info.get("MemFree") or "0 kB"
        return float(kb.split()[0]) / (1024 ** 2)
    except Exception:
        return None


# --------------------------------------------------------------------------- #
# CPU
# --------------------------------------------------------------------------- #
_last_cpu: tuple[int, int] | None = None


def cpu_busy_pct() -> float | None:
    """System-wide CPU busy %, measured between successive calls (None on first)."""
    global _last_cpu
    if IS_WINDOWS:
        try:
            import ctypes
            from ctypes import wintypes

            idle, kern, user = wintypes.FILETIME(), wintypes.FILETIME(), wintypes.FILETIME()
            if not ctypes.windll.kernel32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kern),
                                                         ctypes.byref(user)):
                return None

            def _q(ft):
                return (ft.dwHighDateTime << 32) | ft.dwLowDateTime

            idle_t, total_t = _q(idle), _q(kern) + _q(user)   # kernel time includes idle
        except Exception:
            return None
    else:
        try:
            parts = Path("/proc/stat").read_text().split("\n")[0].split()[1:]
            vals = [int(x) for x in parts]
            idle_t, total_t = vals[3] + (vals[4] if len(vals) > 4 else 0), sum(vals)
        except Exception:
            return None
    prev, _last_cpu = _last_cpu, (idle_t, total_t)
    if prev is None:
        return None
    d_idle, d_total = idle_t - prev[0], total_t - prev[1]
    if d_total <= 0:
        return None
    return max(0.0, min(100.0, 100.0 * (1.0 - d_idle / d_total)))


# --------------------------------------------------------------------------- #
# Self-deprioritisation
# --------------------------------------------------------------------------- #
def set_low_priority(idle: bool = False) -> str:
    """Lower THIS process's scheduling priority. Never touches other processes."""
    if IS_WINDOWS:
        try:
            import ctypes
            IDLE, BELOW_NORMAL = 0x00000040, 0x00004000
            cls = IDLE if idle else BELOW_NORMAL
            h = ctypes.windll.kernel32.GetCurrentProcess()
            if ctypes.windll.kernel32.SetPriorityClass(h, cls):
                return "idle" if idle else "below-normal"
        except Exception:
            pass
        return "unchanged"
    try:
        os.nice(19 if idle else 10)
        return "nice+19" if idle else "nice+10"
    except Exception:
        return "unchanged"


# --------------------------------------------------------------------------- #
# The gate
# --------------------------------------------------------------------------- #
class ResourceGate:
    """Cooperative pause/resume gate honouring RAM, CPU and an external sentinel.

    ``pause_below_gb`` < ``resume_above_gb`` gives hysteresis. Set
    ``pause_below_gb=0`` to disable the RAM condition, ``cpu_pause_pct=None`` to
    disable the CPU condition.
    """

    def __init__(self, pause_below_gb: float = 2.5, resume_above_gb: float = 3.5,
                 cpu_pause_pct: float | None = None, poll: float = 20.0,
                 sentinel: Path | None = None, log=None):
        self.pause_below_gb = pause_below_gb
        self.resume_above_gb = max(resume_above_gb, pause_below_gb)
        self.cpu_pause_pct = cpu_pause_pct
        self.poll = poll
        self.sentinel = Path(sentinel) if sentinel else None
        self.log = log
        self.paused_seconds = 0.0
        self.pause_events = 0
        cpu_busy_pct()                       # prime the CPU delta baseline

    # -- conditions --------------------------------------------------------- #
    def _blocker(self, resuming: bool) -> str | None:
        if self.sentinel is not None and self.sentinel.exists():
            return "supervisor pause sentinel present"
        if self.pause_below_gb > 0:
            free = free_ram_gb()
            threshold = self.resume_above_gb if resuming else self.pause_below_gb
            if free is not None and free < threshold:
                return f"free RAM {free:.2f} GB < {threshold:.2f} GB"
        if self.cpu_pause_pct is not None:
            busy = cpu_busy_pct()
            if busy is not None and busy > self.cpu_pause_pct:
                return f"CPU busy {busy:.0f}% > {self.cpu_pause_pct:.0f}%"
        return None

    def status(self) -> str:
        free, busy = free_ram_gb(), cpu_busy_pct()
        return (f"free RAM {free:.2f} GB" if free is not None else "free RAM n/a") + \
               (f", CPU {busy:.0f}%" if busy is not None else "")

    # -- the call sites ----------------------------------------------------- #
    def wait_ok(self) -> None:
        """Block (sync) while a resource condition is red. Safe to call often."""
        blocker = self._blocker(resuming=False)
        if blocker is None:
            return
        self.pause_events += 1
        t0 = time.time()
        if self.log:
            self.log.warning("PAUSING for priority jobs: %s (checkpointed work is safe)", blocker)
        while blocker is not None:
            time.sleep(self.poll)
            blocker = self._blocker(resuming=True)
            if blocker and self.log and int(time.time() - t0) % 300 < self.poll:
                self.log.info("  still paused (%.0f min): %s", (time.time() - t0) / 60, blocker)
        waited = time.time() - t0
        self.paused_seconds += waited
        if self.log:
            self.log.info("RESUMING after %.1f min paused (%s)", waited / 60, self.status())

    async def await_ok(self) -> None:
        """Async twin: yields the event loop while paused."""
        import asyncio
        blocker = self._blocker(resuming=False)
        if blocker is None:
            return
        self.pause_events += 1
        t0 = time.time()
        if self.log:
            self.log.warning("PAUSING for priority jobs: %s (checkpointed work is safe)", blocker)
        while blocker is not None:
            await asyncio.sleep(self.poll)
            blocker = self._blocker(resuming=True)
            if blocker and self.log and int(time.time() - t0) % 300 < self.poll:
                self.log.info("  still paused (%.0f min): %s", (time.time() - t0) / 60, blocker)
        waited = time.time() - t0
        self.paused_seconds += waited
        if self.log:
            self.log.info("RESUMING after %.1f min paused (%s)", waited / 60, self.status())

    def summary(self) -> str:
        return (f"{self.pause_events} pause event(s), {self.paused_seconds / 60:.1f} min paused"
                if self.pause_events else "never paused")


def add_resource_args(ap) -> None:
    """Attach the standard resource-courtesy flags to an ArgumentParser."""
    ap.add_argument("--pause-below-gb", type=float, default=2.5,
                    help="pause while free RAM is under this (0 disables)")
    ap.add_argument("--resume-above-gb", type=float, default=3.5,
                    help="resume only once free RAM recovers past this (hysteresis)")
    ap.add_argument("--cpu-pause-pct", type=float, default=-1.0,
                    help="pause while system CPU exceeds this (negative = OFF, the default: "
                         "the priority jobs legitimately peg the CPU at ~100%%, and this "
                         "workload is network-bound, so CPU gating would park it forever; "
                         "CPU courtesy comes from --priority instead)")
    ap.add_argument("--pause-sentinel", default=None,
                    help="path a supervisor can create to force a pause")
    ap.add_argument("--priority", choices=["below-normal", "idle", "normal"],
                    default="below-normal", help="own scheduling priority")


def gate_from_args(args, log=None) -> ResourceGate:
    """Build a ResourceGate from add_resource_args() flags + apply --priority."""
    if args.priority != "normal":
        applied = set_low_priority(idle=(args.priority == "idle"))
        if log:
            log.info("process priority: %s", applied)
    gate = ResourceGate(pause_below_gb=args.pause_below_gb,
                        resume_above_gb=args.resume_above_gb,
                        cpu_pause_pct=None if args.cpu_pause_pct < 0 else args.cpu_pause_pct,
                        sentinel=args.pause_sentinel, log=log)
    if log:
        log.info("resource gate: pause<%.1fGB resume>%.1fGB cpu>%s%% | now: %s",
                 args.pause_below_gb, args.resume_above_gb,
                 "off" if args.cpu_pause_pct < 0 else f"{args.cpu_pause_pct:.0f}", gate.status())
    return gate


__all__ = ["free_ram_gb", "cpu_busy_pct", "set_low_priority", "ResourceGate",
           "add_resource_args", "gate_from_args"]
