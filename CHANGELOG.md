# Changelog

## 3.0.0 - AMAS v3 ("higher level")
**Engine**
- New replacement policies: SRRIP and BRRIP (RRIP family) next to LRU/FIFO/Random/LFU/MRU/PLRU.
- Victim cache (`victim_entries`) with correct dirty write-back handling; "effective miss rate" statistic.
- Banked DRAM model with open/closed-page row buffer (hit / empty / conflict latencies, activate counts, bank load).
- Address-space IDs: per-process page tables, ASID-tagged TLBs or flush-on-switch, multi-process traces (`--procs`).
- First-order energy model (dynamic + leakage, energy-delay product) and memory-level-parallelism estimate.
- Coherence: MOESI (Owned state), BusUpgr accounting, latency model, true/false-sharing classification, hot-block report, 7 sharing scenarios.
- New workloads: 5-point stencil, sparse matrix-vector product.
- Per-set miss counters (heat maps), TLB reach in summaries.

**Analysis**
- `memsim.analysis`: `run_simulation`, `sweep`, `policy_lab` (with Belady OPT), `compare`, rule-based `insights`.

**Dashboard (complete redesign)**
- Seven workspaces: Overview, Simulator, Compare, Sweeps, Policy Lab, Multi-Core, Learn.
- Presets, trace upload, multi-process mode, set heat maps, DRAM/energy/MLP tab, automatic insights, richer PDF report.
- Compatible with old and new Streamlit versions (replaces the deprecated `use_container_width`).

**Tooling**
- Windows launcher creates its own virtual environment (the bundled `.venv` is no longer shipped).
- 39 -> 78 unit tests; `scripts/v3_showcase.py`; `.streamlit/config.toml` dark theme.

## 2.0.0 - AMAS upgrade
- Streamlit dashboard, LFU/MRU/PLRU, Clock page replacement, MESI simulator, policy lab, exports.

## 1.0.0 - Original simulator
- Multi-level cache, TLB, page table, demand paging, prefetchers, 3C misses, workloads and experiments.
