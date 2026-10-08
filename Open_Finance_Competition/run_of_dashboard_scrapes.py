"""run_of_dashboard_scrapes.py — orchestrate the Open Finance dashboard pulls.

Author: Pedro Feijo de Moraes

Runs the Open_Finance_Debt dashboard scrapers (a SIBLING folder) in dependency
order, with two courtesy mechanisms because this pipeline is the LOWEST-priority
workload on the machine and must never push the user's research jobs toward OOM:

  * a START TIMER (--not-before) so nothing fires until the priority jobs are
    expected to be done; the process idles at ~30 MB and no CPU until then;
  * a WATCHDOG thread that samples free RAM every --watch-interval seconds for
    the whole run. Under memory pressure it drops a pause sentinel file; every
    scraper checks that file between batches and parks itself (work already done
    is checkpointed as shards, so nothing is lost). The sentinel is removed once
    free RAM recovers past the resume threshold.

RAM, not CPU, is the gating signal: the priority jobs legitimately peg the CPU
for hours, while this pipeline is network-bound (it sleeps on sockets). CPU
courtesy is delivered by running the runner and every child at BELOW_NORMAL
priority, which is what the scheduler actually acts on. --cpu-pause-pct exists
but is OFF by default.

The runner NEVER kills, suspends, or renices any other process. It only waits,
lowers ITS OWN priority, and asks its own children to pause.

Stages
------
    1-3   smoke tests   (~60 requests total; validate filter composition first)
    4-5   refresh national evolution/status/rankings + consents
    6     funnels       (opt-in: --funnels, needs Playwright/Chromium)
    7     institution panel   ~1.6k requests   -> of_org_week (REPLACED), etc.
    8     bilateral network   ~13.1k requests  -> of_pair_week
    9     endpoint tensor     ~7k requests     -> of_org_endpoint_week
    10    offline consistency checks (no network)
    11    pair x API joint layer  ~5k + sparse  -> of_pair_api_mix / of_pair_api_week
    12    offline consistency checks again, now including the pair x API identities
    13    per-layer network analysis (offline; needs stage 11's panels)
    14    per-institution funnels  ~88 requests  -> funnels_org_week
          (opt-in: --org-funnels; the same Server Action as stage 6, with its
          correlations slot FILLED with organisation UUIDs, 5 per body)

Usage (from Open-Finance/Code/Open_Fin/):
    python Open_Finance_Competition/run_of_dashboard_scrapes.py --list
    python Open_Finance_Competition/run_of_dashboard_scrapes.py --not-before 2026-08-06T01:00
    python Open_Finance_Competition/run_of_dashboard_scrapes.py --only 7 --force
    python Open_Finance_Competition/run_of_dashboard_scrapes.py --only 14 --org-funnels
"""
from __future__ import annotations

import argparse
import datetime as dt
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE = HERE.parent
OFD = CODE / "Open_Finance_Debt"
LOGS = HERE / "logs"
SENTINEL = LOGS / "PAUSE_SCRAPERS"
_W = 78

# (stage, script_dir, script, args, description, network)
STEPS = [
    (1, OFD, "scrape_20_of_institution_panel.py", ["--smoke"],
     "Smoke: rosters/catalogs + one org through each axis", True),
    (2, OFD, "scrape_21_of_network.py", ["--smoke"],
     "Smoke: bilateral pair composition vs capped ranking", True),
    (3, OFD, "scrape_22_of_endpoint_tensor.py", ["--smoke"],
     "Smoke: 3-way composition probe + one org tensor", True),
    (4, OFD, "scrape_2_pull_dashboard.py", [],
     "Refresh national evolution/status/rankings (anchor panel)", True),
    (5, OFD, "scrape_3_consents.py", [],
     "Refresh active + unique consents", True),
    (6, OFD, "scrape_4_funnels.py", [],
     "Funnels via Server Action (4 req) — opt-in: --funnels", True),
    (7, OFD, "scrape_20_of_institution_panel.py", [],
     "Institution panel + national refresh + endpoint catalog (~1.6k req)", True),
    (8, OFD, "scrape_21_of_network.py", [],
     "Bilateral transmitter x receiver matrix (~13.1k req)", True),
    (9, OFD, "scrape_22_of_endpoint_tensor.py", [],
     "Per-institution endpoint tensor (~7k req)", True),
    (10, HERE, "check_of_consistency.py", [],
     "Offline cross-panel consistency checks", False),
    (11, HERE, "scrape_23_of_pair_api.py", [],
     "Pair x API joint layer (tier1 ~5k pairs + sparse tier2)", True),
    (12, HERE, "check_of_consistency.py", [],
     "Offline re-check incl. pair x API (I/J)", False),
    (13, HERE, "net_4_layers.py", [],
     "Per-layer network analysis (information-type layers)", False),
    (14, OFD, "scrape_5_funnels_by_institution.py", [],
     "Per-institution funnels (~88 req) - opt-in: --org-funnels", True),
]
# Stages skipped unless explicitly enabled, each behind its OWN flag (below).
# 6  = national funnels (may need Playwright for the Server Action hash)
# 14 = the same action with its correlations slot filled per organisation
OPT_IN = {6, 14}
# Scrapers that accept the resource-courtesy flags (--max-rps, the pause sentinel,
# --priority). Stage 6 joined them on 2026-08-26: it used to run un-paced and deaf
# to the watchdog because its 4 Server Action requests go through the SYNC client.
# Stage 14 joined on 2026-08-27; like stage 6 it drives the SYNC client, so it needs
# --max-rps and the pause sentinel handed to it explicitly.
RESOURCE_STAGES = {1, 2, 3, 6, 7, 8, 9, 11, 14}

# Which CLI flag opts each OPT_IN stage in. Keeping them separate matters: stage 6 is
# 4 requests against the national series, stage 14 is ~88 against 286 institutions, and
# --funnels should not silently drag the second one along.
OPT_IN_FLAG = {6: "funnels", 14: "org_funnels"}

# --------------------------------------------------------------------------- #
sys.path.insert(0, str(OFD))
try:
    from utils.resource_guard import free_ram_gb, cpu_busy_pct, set_low_priority
except Exception:                                  # keep the runner standalone-safe
    def free_ram_gb():
        return None

    def cpu_busy_pct():
        return None

    def set_low_priority(idle=False):
        return "unchanged"


def _log(msg: str) -> None:
    line = f"{dt.datetime.now():%Y-%m-%d %H:%M:%S}  {msg}"
    print(line, flush=True)
    try:
        LOGS.mkdir(parents=True, exist_ok=True)
        with (LOGS / "run_of_dashboard.log").open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")
    except Exception:
        pass


def _banner(msg: str, char: str = "=") -> None:
    _log(char * _W)
    _log(msg)
    _log(char * _W)


# --------------------------------------------------------------------------- #
# Start timer
# --------------------------------------------------------------------------- #
def wait_until(not_before: dt.datetime) -> None:
    """Idle (coarse ticks, no CPU) until the wall clock reaches not_before."""
    now = dt.datetime.now()
    if now >= not_before:
        return
    _banner(f"WAITING until {not_before:%Y-%m-%d %H:%M} "
            f"({(not_before - now).total_seconds() / 3600:.1f} h from now)")
    _log("The priority research jobs own the machine until then. Idling.")
    last_report = 0.0
    while True:
        now = dt.datetime.now()
        remaining = (not_before - now).total_seconds()
        if remaining <= 0:
            break
        if time.time() - last_report > 1800:                # heartbeat every 30 min
            _log(f"  countdown: {remaining / 3600:.1f} h remaining "
                 f"| {_res_str()}")
            last_report = time.time()
        time.sleep(min(300.0, max(5.0, remaining)))
    _banner(f"TIMER REACHED {not_before:%Y-%m-%d %H:%M} — starting pipeline")


def _res_str() -> str:
    free, busy = free_ram_gb(), cpu_busy_pct()
    return ((f"free RAM {free:.2f} GB" if free is not None else "free RAM n/a") +
            (f", CPU {busy:.0f}%" if busy is not None else ""))


# --------------------------------------------------------------------------- #
# Watchdog
# --------------------------------------------------------------------------- #
class Watchdog(threading.Thread):
    """Samples RAM/CPU and toggles the pause sentinel the children honour."""

    def __init__(self, pause_below: float, resume_above: float, cpu_pause: float | None,
                 interval: float):
        super().__init__(daemon=True)
        self.pause_below = pause_below
        self.resume_above = resume_above
        self.cpu_pause = cpu_pause
        self.interval = interval
        self._stop = threading.Event()
        self.paused = False
        self.pause_events = 0
        self.paused_seconds = 0.0
        self._t_paused = 0.0

    def run(self) -> None:
        cpu_busy_pct()                                   # prime the delta baseline
        while not self._stop.wait(self.interval):
            free, busy = free_ram_gb(), cpu_busy_pct()
            if not self.paused:
                why = None
                if free is not None and free < self.pause_below:
                    why = f"free RAM {free:.2f} GB < {self.pause_below:.2f} GB"
                elif self.cpu_pause is not None and busy is not None and busy > self.cpu_pause:
                    why = f"CPU {busy:.0f}% > {self.cpu_pause:.0f}%"
                if why:
                    try:
                        SENTINEL.parent.mkdir(parents=True, exist_ok=True)
                        SENTINEL.write_text(why, encoding="utf-8")
                    except Exception:
                        pass
                    self.paused = True
                    self.pause_events += 1
                    self._t_paused = time.time()
                    _log(f"WATCHDOG: pausing scrapers — {why} (priority jobs come first)")
            else:
                recovered = free is None or free > self.resume_above
                cpu_ok = self.cpu_pause is None or busy is None or busy <= self.cpu_pause
                if recovered and cpu_ok:
                    try:
                        SENTINEL.unlink(missing_ok=True)
                    except Exception:
                        pass
                    self.paused = False
                    waited = time.time() - self._t_paused
                    self.paused_seconds += waited
                    _log(f"WATCHDOG: resuming scrapers after {waited / 60:.1f} min ({_res_str()})")

    def stop(self) -> None:
        self._stop.set()
        try:
            SENTINEL.unlink(missing_ok=True)
        except Exception:
            pass

    def summary(self) -> str:
        return (f"{self.pause_events} watchdog pause(s), {self.paused_seconds / 60:.1f} min paused"
                if self.pause_events else "watchdog never had to pause the scrapers")


# --------------------------------------------------------------------------- #
def run_step(stage: int, script_dir: Path, script: str, extra: list[str],
             desc: str, cli) -> int:
    path = script_dir / script
    if not path.exists():
        _log(f"[SKIP] stage {stage}: {script} not found at {path}")
        return 0
    args = list(extra)
    if stage in RESOURCE_STAGES:
        args += ["--pause-sentinel", str(SENTINEL),
                 "--pause-below-gb", str(cli.pause_below_gb),
                 "--resume-above-gb", str(cli.resume_above_gb),
                 "--cpu-pause-pct", str(cli.cpu_pause_pct),
                 "--priority", cli.child_priority,
                 "--max-rps", str(cli.max_rps)]
        if cli.concurrency:
            args += ["--concurrency", str(cli.concurrency)]
        if cli.dry_run:
            args += ["--dry-run"]
    _banner(f"STAGE {stage}: {desc}")
    _log(f"$ {script} {' '.join(args)}   [{_res_str()}]")
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    t0 = time.perf_counter()
    rc = subprocess.call([sys.executable, str(path), *args], cwd=str(CODE), env=env)
    dur = time.perf_counter() - t0
    _log(f"stage {stage} finished rc={rc} in {dur / 60:.1f} min")
    return rc


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--not-before", default=None,
                    help="don't start before this local time (YYYY-MM-DDTHH:MM)")
    ap.add_argument("--from", dest="from_stage", type=int, default=None)
    ap.add_argument("--only", type=int, default=None)
    ap.add_argument("--skip", default="", help="comma list of stages to skip")
    ap.add_argument("--list", action="store_true", help="print the stage table and exit")
    ap.add_argument("--funnels", action="store_true", help="include stage 6 (Playwright)")
    ap.add_argument("--org-funnels", action="store_true",
                    help="include stage 14 (per-institution funnels, ~88 requests)")
    ap.add_argument("--force", action="store_true", help="ignore --not-before")
    ap.add_argument("--dry-run", action="store_true", help="pass --dry-run to the new scrapers")
    ap.add_argument("--concurrency", type=int, default=None)
    ap.add_argument("--max-rps", type=float, default=1.0,
                    help="process-wide request-rate ceiling passed to every scraper. The "
                         "dashboard sits behind a CloudFront WAF that blocked a ~8 req/s run "
                         "on 2026-08-06; this machine's IP is SHARED, so a block would hit "
                         "other people too. Keep this low.")
    ap.add_argument("--pause-below-gb", type=float, default=2.5)
    ap.add_argument("--resume-above-gb", type=float, default=3.5)
    ap.add_argument("--cpu-pause-pct", type=float, default=-1.0,
                    help="pause on system CPU above this (negative = OFF, the default: the "
                         "priority jobs peg the CPU legitimately and this workload is "
                         "network-bound; CPU courtesy comes from --child-priority)")
    ap.add_argument("--watch-interval", type=float, default=20.0)
    ap.add_argument("--child-priority", choices=["below-normal", "idle", "normal"],
                    default="below-normal")
    ap.add_argument("--no-watchdog", action="store_true")
    cli = ap.parse_args()

    steps = STEPS
    if cli.only is not None:
        steps = [s for s in steps if s[0] == cli.only]
    if cli.from_stage is not None:
        steps = [s for s in steps if s[0] >= cli.from_stage]
    skip = {int(x) for x in cli.skip.split(",") if x.strip()}
    skip |= {stage for stage, flag in OPT_IN_FLAG.items() if not getattr(cli, flag, False)}
    steps = [s for s in steps if s[0] not in skip]

    if cli.list:
        print(f"{'#':>3}  {'net':>3}  script                                description")
        for stage, _d, script, extra, desc, net in STEPS:
            mark = "opt" if stage in OPT_IN else ("net" if net else "-")
            if stage in OPT_IN_FLAG:
                desc = f"{desc}  [--{OPT_IN_FLAG[stage].replace('_', '-')}]"
            print(f"{stage:>3}  {mark:>3}  {script + ' ' + ' '.join(extra):<38}  {desc}")
        print(f"\nselected now: {[s[0] for s in steps]}")
        return 0

    LOGS.mkdir(parents=True, exist_ok=True)
    try:
        SENTINEL.unlink(missing_ok=True)                 # clear any stale sentinel
    except Exception:
        pass

    _banner("Open Finance dashboard pipeline")
    _log(f"priority of this runner: {set_low_priority()}  |  {_res_str()}")
    _log(f"stages selected: {[s[0] for s in steps]}")

    if cli.not_before and not cli.force:
        try:
            target = dt.datetime.fromisoformat(cli.not_before)
        except ValueError:
            _log(f"bad --not-before {cli.not_before!r}; expected YYYY-MM-DDTHH:MM")
            return 2
        wait_until(target)
    elif cli.not_before:
        _log(f"--force: ignoring --not-before {cli.not_before}")

    dog = None
    if not cli.no_watchdog:
        dog = Watchdog(cli.pause_below_gb, cli.resume_above_gb,
                       None if cli.cpu_pause_pct < 0 else cli.cpu_pause_pct,
                       cli.watch_interval)
        dog.start()
        _log(f"watchdog armed: pause<{cli.pause_below_gb}GB resume>{cli.resume_above_gb}GB "
             f"cpu>{cli.cpu_pause_pct}% every {cli.watch_interval:.0f}s -> {SENTINEL.name}")

    t_all = time.perf_counter()
    try:
        for stage, sdir, script, extra, desc, _net in steps:
            rc = run_step(stage, sdir, script, extra, desc, cli)
            if rc != 0:
                _banner(f"FAILED at stage {stage} (rc={rc}) — resume with --from {stage}", char="!")
                return rc
    except KeyboardInterrupt:
        _banner("INTERRUPTED — completed shards are checkpointed; re-run to resume", char="!")
        return 130
    finally:
        if dog:
            dog.stop()
            _log(dog.summary())

    _banner(f"ALL STAGES OK in {(time.perf_counter() - t_all) / 60:.1f} min  |  {_res_str()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
