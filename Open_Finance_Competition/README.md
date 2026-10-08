# Open_Finance_Competition

Orchestration for the Open Finance Brasil dashboard pulls. The scrapers themselves live
in the sibling [`Open_Finance_Debt/`](../Open_Finance_Debt/) subproject (and write their
outputs there); this folder holds the runner that sequences them and the offline checker
that validates the result.

| File | What it does |
| --- | --- |
| [`run_of_dashboard_scrapes.py`](run_of_dashboard_scrapes.py) | Runs the dashboard chain in order (smoke → refresh → Phase-C pulls → checks) with a timed start and a RAM watchdog |
| [`check_of_consistency.py`](check_of_consistency.py) | Offline accounting identities across the panels (no network) |
| `net_1_quality.py` … `net_7_gravity.py` | The analysis chain over the scraped panels (see below) |
| [`make_network_report.py`](make_network_report.py) | Renders the deliverable from stored panels only — it runs no estimation of its own |
| `logs/` | Run log + the watchdog's pause sentinel (gitignored) |

## Analysis chain

The `net_*` scripts turn the bilateral panels into the transmission-network study.
Each one writes its outputs to `../Open_Finance_Debt/processed/` and self-asserts before
writing; run them in order from `Open-Finance/Code/Open_Fin/`:

```bash
python Open_Finance_Competition/net_1_quality.py        # coverage, success shares, flags
python Open_Finance_Competition/net_2_build.py          # nodes, edges (weekly/monthly/quarterly)
python Open_Finance_Competition/net_3_structure.py      # global, centrality, meso, temporal
python Open_Finance_Competition/net_4_layers.py         # information-type layers
python Open_Finance_Competition/net_5_attributes.py     # institution attributes
python Open_Finance_Competition/net_6_outcomes.py       # position vs deposits/spreads
python Open_Finance_Competition/net_7_gravity.py        # dyadic two-part gravity model
python Open_Finance_Competition/net_8_viz.py            # maps + net_explorer.html (LAST)
python Open_Finance_Competition/check_of_consistency.py # must stay 0 FAIL
python Open_Finance_Competition/make_network_report.py --pdf --tex
```

`net_7_gravity.py` models the dyad universe itself (89 × 46 potential transactional-data
pairs) rather than aggregate structure, so it depends on net_2, net_3 and net_6, and
optionally on net_5 plus the pair × API scrape for its leave-one-out product-mix covariate.
It needs `pyfixest` and `linearmodels` (see `../Open_Finance_Debt/requirements.txt`).

**`net_8_viz.py` runs last, not fourth.** Its static figures need only net_2/net_3, but the
interactive explorer enriches nodes from net_6 (attributes), net_7 (section-10 exposure) and
net_8 (the gravity fit gap). Each is optional and the explorer degrades gracefully without
them, so running it earlier is not an error — it just silently produces an explorer missing
those colourings. Re-running it alone costs about a minute:
`python Open_Finance_Competition/net_8_viz.py --only html`.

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
# from Open-Finance/Code/Open_Fin/
python Open_Finance_Competition/run_of_dashboard_scrapes.py --list
python Open_Finance_Competition/run_of_dashboard_scrapes.py --not-before 2026-08-06T01:00
python Open_Finance_Competition/run_of_dashboard_scrapes.py --from 8      # resume
python Open_Finance_Competition/run_of_dashboard_scrapes.py --funnels     # include Playwright stage
python Open_Finance_Competition/check_of_consistency.py                   # checks only
```

Roughly 21.7k HTTP requests / 45–75 min of network time when unpaused. See
[`../Open_Finance_Debt/DISCOVERY.md`](../Open_Finance_Debt/DISCOVERY.md) §Phase C for the
API schema these scrapers exploit.
