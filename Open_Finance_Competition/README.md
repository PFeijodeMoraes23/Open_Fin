# Open_Finance_Competition

Orchestration for the Open Finance Brasil dashboard pulls. The scrapers themselves live
in the sibling [`Open_Finance_Debt/`](../Open_Finance_Debt/) subproject (and write their
outputs there); this folder holds the runner that sequences them and the offline checker
that validates the result.

| File | What it does |
| --- | --- |
| [`run_of_dashboard_scrapes.py`](run_of_dashboard_scrapes.py) | Runs the dashboard chain in order (smoke → refresh → Phase-C pulls → checks) with a timed start and a RAM watchdog |
| [`check_of_consistency.py`](check_of_consistency.py) | Offline accounting identities across the panels (no network) |
| `logs/` | Run log + the watchdog's pause sentinel (gitignored) |

## Resource courtesy

This pipeline is the **lowest-priority workload** on the machine. It must never push the
user's research jobs toward OOM, so:

- `--not-before YYYY-MM-DDTHH:MM` idles (no CPU, ~30 MB) until the priority jobs are done;
- the runner and every child run at **BELOW_NORMAL** priority — that, not a CPU threshold,
  is how CPU is yielded (the priority jobs legitimately peg the CPU, and these scrapers are
  network-bound, so CPU gating would park them forever);
- a **watchdog** samples free RAM every 20 s and drops a pause sentinel under pressure;
  the scrapers check it between batches and park themselves until RAM recovers
  (`--pause-below-gb` / `--resume-above-gb`, hysteresis to avoid flapping);
- nothing else on the machine is ever killed, suspended, or renice'd — the runner only waits.

Work is checkpointed as shards, so pausing, interrupting, or crashing loses nothing:
re-running resumes where it stopped.

## Run

```bash
# from Open-Finance/Code/
python Open_Finance_Competition/run_of_dashboard_scrapes.py --list
python Open_Finance_Competition/run_of_dashboard_scrapes.py --not-before 2026-08-06T01:00
python Open_Finance_Competition/run_of_dashboard_scrapes.py --from 8      # resume
python Open_Finance_Competition/run_of_dashboard_scrapes.py --funnels     # include Playwright stage
python Open_Finance_Competition/check_of_consistency.py                   # checks only
```

Roughly 21.7k HTTP requests / 45–75 min of network time when unpaused. See
[`../Open_Finance_Debt/DISCOVERY.md`](../Open_Finance_Debt/DISCOVERY.md) §Phase C for the
API schema these scrapers exploit.
