# MemScope (AMAS v3) - Advanced Memory Architecture Simulator

**Python + Streamlit - educational / research simulator for the whole memory system**
cache hierarchy - TLB - virtual memory - banked DRAM - energy - multi-process - multi-core coherence

## 1. Run it on Windows (step by step)

1. **Install Python** (3.10 - 3.13 recommended) from <https://www.python.org/downloads/>.
   On the first installer screen tick **"Add python.exe to PATH"**, then click *Install Now*.
2. **Extract the ZIP** (right-click -> *Extract All...*) to a normal folder such as `C:\Users\<you>\Downloads\AMAS`.
   Do not run it from inside the ZIP.
3. Open the extracted folder, then the inner **`memsim_project`** folder (the one that contains `streamlit_app.py`).
4. **Double-click `run_dashboard.bat`.** A black window opens and, on the first run only, creates a private
   `.venv` and installs the packages (2-5 minutes, needs internet).
5. When you see `Local URL: http://localhost:8501` your browser opens automatically. If it does not, open that
   address yourself.
6. To stop, press **Ctrl+C** in the black window (or just close it). Next time, step 4 starts in seconds.

Manual alternative (PowerShell, inside `memsim_project`):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1          # if blocked: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
python -m pip install -r requirements.txt
python -m streamlit run streamlit_app.py
```

macOS / Linux: `./run_dashboard.sh`.

**Run the tests:** double-click `run_tests.bat` (78 tests) or `python -m unittest discover -s tests`.
**Quick feature tour without the GUI:** `python scripts\v3_showcase.py`.

### Troubleshooting
| Problem | Fix |
|---|---|
| `Python was not found` | Re-install Python and tick *Add to PATH*; or install from the Microsoft Store. |
| `pip` fails to build a package | Delete the `.venv` folder and use Python 3.12 or 3.13. |
| Port 8501 busy | `python -m streamlit run streamlit_app.py --server.port 8502` |
| Page shows old code | Press **R** in the browser tab ("Rerun") or refresh. |
| Simulation feels slow | Lower *Maximum accesses* (pure-Python engine, roughly 150-250k accesses/second). |

## 2. What is new in v3

| Area | Feature |
|---|---|
| Replacement | **SRRIP / BRRIP** (RRIP family) in addition to LRU, FIFO, Random, LFU, MRU, PLRU |
| Caches | **Victim cache**, per-set miss counters (heat maps), effective miss rate |
| Main memory | **Banked DRAM** with open/closed-page row buffer: row hit / empty / conflict, activates, bank load |
| Virtual memory | **ASIDs**: per-process page tables, ASID-tagged TLB *or* flush-on-switch, multi-process traces, TLB reach |
| CPU | **Memory-level-parallelism** estimate (MLP / MSHRs) |
| Energy | Dynamic + leakage **energy model**, energy per access, energy-delay product |
| Coherence | **MOESI** (Owned state), BusUpgr, latency model, **true vs false sharing** classification, hot lines, 7 scenarios |
| Workloads | 13 built-ins incl. **5-point stencil**, **sparse matrix-vector (SpMV)**, tiled matmul, cyclic thrash loop; trace upload |
| Analysis | **Belady OPT** bound, parameter **sweeps**, A/B **comparison**, rule-based **insights** |
| Dashboard | 7 workspaces, presets, heat maps, richer PDF/CSV/JSON export, works with old and new Streamlit |

## 3. Dashboard workspaces

* **Overview** - what's new, quick start, last result.
* **Simulator** - built-in workload, several processes (ASID demo) or an uploaded trace. Tabs: Overview + insights,
  Caches (3C, set heat map), Translation & VM, DRAM - Energy - MLP, Timeline, Export.
* **Compare** - machine A (sidebar) vs machine B (your changes) on one workload; headline metrics and speed-up.
* **Sweeps** - vary L1 size, associativity, block size, page size, physical memory, TLB entries, DRAM banks, MLP or
  victim entries and plot the metrics you care about.
* **Policy Lab** - every replacement policy vs Belady's optimal algorithm (gap to OPT).
* **Multi-Core** - MESI or MOESI, 7 sharing patterns, MESI-vs-MOESI and false-sharing (unpadded vs padded) experiments.
* **Learn** - concept notes, interactive AMAT calculator, quiz.

Good first experiments
1. *Policy Lab* -> workload "Cyclic loop (thrash)": LRU misses 100 %, BRRIP less, OPT shows the limit.
2. Sidebar preset **Conflict-miss lab** -> *Simulator* -> "Strided": compare victim cache 0 vs 8.
3. *Simulator* -> "Several processes", untick **ASID-tagged TLB**, see the TLB flushes in *Translation & VM*.
4. *Multi-Core* -> "False sharing: unpadded vs padded".
5. *Sweeps* -> "L1D size" on "Matrix multiply" to find the knee of the curve.

## 4. Command line (unchanged, plus new options)

```bash
python -m memsim config
python -m memsim run -w matmul:n=64,order=ikj,tile=8
python -m memsim run -w seq:n=100000 -s caches.0.policy=srrip -s caches.0.victim_entries=4
python -m memsim run -w chase:nodes=4096 -s memory.model=dram -s cpu.mlp=1
python -m memsim run -p "seq:n=50000;zipf:n=50000;chase:nodes=2048,steps=50000" -q 1000 -s asid_enabled=false
python -m memsim run -t my_trace.txt.gz -j stats.json
python scripts/run_experiments.py --quick      # NOTE: overwrites results/*.csv
```

Python API:

```python
from memsim import run_simulation, sweep, policy_lab, insights, DEFAULT_CONFIG
h = run_simulation(DEFAULT_CONFIG, "zipf:n=20000", timeline=0)
print(h.report())
print(insights(h.summary()))
rows = policy_lab("loop:footprint=40000,reps=10,stride=64", 50000, 32768, 64, 8)
```

New configuration keys: `caches[i].victim_entries`, `memory = {"model": "dram", "banks": 8, "row_size": 2048,
"page_policy": "open|closed", "mapping": "row_bank_col|line_interleave", "t_row_hit/empty/conflict": ...}`,
`asid_enabled`, `cpu = {"mlp": 1, "mshrs": 10}`, `energy = {coefficient overrides}`.

## 5. Architecture

```text
 Streamlit dashboard (7 workspaces)            CLI / scripts
              \                                    /
               memsim.analysis  (run, sweep, OPT policy lab, compare, insights)
                  |                                   |
         MemoryHierarchy                         MESISimulator
   TLBs -> page walk (per-ASID tables)      MESI / MOESI, false-sharing classifier
   L1I/L1D -> L2 -> L3 (+victim, RRIP, ...)
   -> DRAM (flat or banked row buffer)
   energy + MLP estimators
```

```text
memsim_project/
|-- streamlit_app.py          dashboard
|-- run_dashboard.bat / .sh   launchers (create .venv automatically)
|-- run_tests.bat
|-- memsim/
|   |-- cache.py  tlb.py  vm.py  hierarchy.py  trace.py  config.py  cli.py
|   |-- dram.py        banked DRAM / row buffer          (v3)
|   |-- energy.py      energy model                      (v3)
|   |-- multicore.py   MESI / MOESI + sharing scenarios  (v3 rewrite)
|   `-- analysis.py    sweeps, OPT lab, compare, insights (v3)
|-- scripts/           run_experiments.py, plot_results.py, v3_showcase.py
|-- tests/             78 tests
|-- configs/  results/ (original datasets and plots)
`-- .streamlit/config.toml
```

## 6. Model assumptions and limitations (please read before quoting numbers)

* In-order, blocking, trace-driven timing core. The **MLP estimate** divides the cycles of accesses that reached DRAM by
  `min(MLP, MSHRs)`; it assumes those misses are independent and does not model queueing or bank conflicts between them.
* **DRAM** model: per-bank row buffer with three latencies; no refresh, bus contention, channels or scheduling.
* **Energy** coefficients are illustrative (nJ per access, leakage per cycle) and not calibrated to any process; use them
  for *relative* comparisons.
* **Coherence** is a snooping-bus protocol-state model with a simple latency table. It is separate from the
  single-core timing hierarchy (invalidations do not yet feed back into `MemoryHierarchy`).
* **ASIDs**: processes share physical memory, DRAM and caches (physically indexed); there is no kernel code, shared
  pages or page-table sharing. Mixed page sizes / transparent huge pages are not modelled (choose one page size).
* Caches store tags and state, not data values. PLRU assumes power-of-two associativity; RRIP uses 2-bit RRPVs.
* **OPT** is evaluated on the data-access stream of one cache (no prefetching, no write effects).

## 7. Suggested future work
Inclusive/exclusive hierarchies, MSHR-accurate out-of-order core, DRAM scheduling (FR-FCFS), mixed page sizes,
directory coherence, NUMA, integrating coherence invalidations into the timing hierarchy.
