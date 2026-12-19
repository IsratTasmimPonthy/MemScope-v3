"""MemScope (AMAS v3) - memory architecture simulator dashboard."""
import copy
import io
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from memsim.analysis import (compare, insights, policy_lab, run_simulation, sweep,
                             DEFAULT_METRICS)
from memsim.cache import POLICIES
from memsim.config import DEFAULT_CONFIG, parse_size
from memsim.multicore import MESISimulator, SCENARIOS, scenario_trace

st.set_page_config(page_title="MemScope | See inside your computer's memory", page_icon="🧠",
                   layout="wide")

# ---- Streamlit version compatibility (use_container_width was replaced by width) ----
try:
    _V = tuple(int(x) for x in st.__version__.split(".")[:2])
except ValueError:
    _V = (1, 32)
STRETCH = {"width": "stretch"} if _V >= (1, 50) else {"use_container_width": True}

PLOT_LAYOUT = dict(template="plotly_dark", margin=dict(l=10, r=10, t=50, b=10),
                   paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")


_chart_no = [0]      # reset on every script run, so auto-generated keys stay stable


def chart(fig, **kw):
    fig.update_layout(**PLOT_LAYOUT)
    _chart_no[0] += 1
    kw.setdefault("key", "amas_chart_%d" % _chart_no[0])
    st.plotly_chart(fig, **STRETCH, **kw)


def table(df, **kw):
    st.dataframe(df, hide_index=True, **STRETCH, **kw)


def btn(label, **kw):
    return st.button(label, **STRETCH, **kw)


st.markdown("""<style>
.block-container{padding-top:1.2rem;padding-bottom:2rem;max-width:1500px}
[data-testid="stMetric"]{background:linear-gradient(135deg,#0f1c33,#14284a);border:1px solid #27406a;
 padding:12px 14px;border-radius:14px}
[data-testid="stMetricValue"]{font-size:1.55rem}
.hero{padding:24px 28px;border-radius:20px;background:linear-gradient(115deg,#0f2742,#13566a 70%,#1a7a73);
 border:1px solid #2d6e78;margin-bottom:16px}
.hero h1{color:#f3f9ff;margin:0;font-size:2rem}.hero p{color:#cfe6ee;margin:6px 0 0}
.card{background:#101c32;border:1px solid #243a5c;border-radius:14px;padding:16px 18px;height:100%}
.card h4{margin:0 0 6px 0;color:#7ee0d3}.card p{margin:0;color:#b8c9dc;font-size:.92rem}
.small-note{color:#7f93ab;font-size:.82rem}
</style>""", unsafe_allow_html=True)

# --------------------------------------------------------------------------
# Presets and sidebar state
# --------------------------------------------------------------------------
KEYS = ["l1_size", "l2_size", "l3_size", "assoc", "block", "l1_policy", "l2_policy",
        "prefetch", "victim", "page_size", "frame_policy", "physical_memory",
        "dram_model", "dram_policy", "mlp", "asid"]
BASE = dict(l1_size="32KB", l2_size="256KB", l3_size="8MB", assoc=8, block=64,
            l1_policy="lru", l2_policy="lru", prefetch="none", victim=0,
            page_size="4KB", frame_policy="lru", physical_memory="256MB",
            dram_model="Banked DRAM (row buffer)", dram_policy="open", mlp=1, asid=True)
PRESETS = {
    "Laptop / desktop (default)": {},
    "Embedded microcontroller": dict(l1_size="4KB", l2_size="64KB", l3_size="1MB", assoc=2,
                                     block=32, physical_memory="16MB", dram_model="Flat latency"),
    "Server core": dict(l1_size="64KB", l2_size="1MB", l3_size="16MB", assoc=16, prefetch="stride",
                        l1_policy="srrip", l2_policy="srrip", victim=8, page_size="2MB", mlp=8,
                        physical_memory="1GB"),
    "Conflict-miss lab": dict(l1_size="8KB", assoc=1, victim=8),
    "TLB stress lab": dict(page_size="4KB", l1_size="16KB", physical_memory="64MB"),
}
DRAM_CHOICES = ["Flat latency", "Banked DRAM (row buffer)"]
WORKLOADS = {
    "Sequential scan": "seq:n=20000",
    "Strided (conflict stress)": "strided:n=20000,stride=4096,count=16",
    "Random": "random:n=20000,footprint=1048576",
    "Zipf (hot / cold data)": "zipf:n=20000,footprint=1048576",
    "Pointer chasing": "chase:nodes=2048,steps=12000",
    "Matrix multiply (ikj)": "matmul:n=32,order=ikj",
    "Matrix multiply (ijk)": "matmul:n=32,order=ijk",
    "Matrix multiply tiled": "matmul:n=32,order=ikj,tile=8",
    "Matrix transpose": "transpose:n=64",
    "STREAM triad": "triad:n=12000",
    "5-point stencil": "stencil:n=64,sweeps=2",
    "Sparse matrix-vector (SpMV)": "spmv:rows=1024,nnz_per_row=8,cols=65536",
    "Cyclic loop (thrash)": "loop:footprint=40000,reps=10,stride=64",
}
MLP_HINT = {"Pointer chasing": 1, "Sequential scan": 8, "STREAM triad": 8,
            "Sparse matrix-vector (SpMV)": 6}

for k, v in BASE.items():
    st.session_state.setdefault(k, v)
st.session_state.setdefault("page", "🏠 Overview")
st.session_state.setdefault("results", {})


def apply_preset():
    vals = dict(BASE)
    vals.update(PRESETS[st.session_state["preset"]])
    for k, v in vals.items():
        st.session_state[k] = v


def params():
    return {k: st.session_state[k] for k in KEYS}


def make_config(P):
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    blk = P["block"]
    l2a = min(P["assoc"], parse_size(P["l2_size"]) // blk)
    l3a = min(max(P["assoc"], 4), parse_size(P["l3_size"]) // blk)
    l1a = min(P["assoc"], parse_size(P["l1_size"]) // blk)
    cfg["caches"][0].update({"size": P["l1_size"], "block_size": blk, "assoc": l1a,
                             "policy": P["l1_policy"],
                             "prefetcher": None if P["prefetch"] == "none" else P["prefetch"],
                             "victim_entries": int(P["victim"])})
    cfg["caches"][1].update({"size": P["l2_size"], "block_size": blk, "assoc": l2a,
                             "policy": P["l2_policy"]})
    cfg["caches"][2].update({"size": P["l3_size"], "block_size": blk, "assoc": l3a,
                             "policy": P["l2_policy"]})
    cfg["l1i"]["block_size"] = blk
    cfg["l1i"]["assoc"] = min(8, parse_size(cfg["l1i"]["size"]) // blk)
    cfg["page_size"] = P["page_size"]
    cfg["physical_memory"] = P["physical_memory"]
    cfg["frame_policy"] = P["frame_policy"]
    cfg["asid_enabled"] = bool(P["asid"])
    cfg["cpu"] = {"mlp": P["mlp"], "mshrs": 10}
    if P["dram_model"] == DRAM_CHOICES[1]:
        cfg["memory"] = {"latency": 200, "model": "dram", "page_policy": P["dram_policy"]}
    return cfg


with st.sidebar:
    st.markdown("### 🔬 MemScope")
    st.caption("See inside your computer's memory")
    PAGES = ["🏠 Overview", "🧪 Simulator", "⚖️ Compare", "📈 Sweeps", "🔬 Policy Lab",
             "🧵 Multi-Core", "🎓 Learn"]
    st.radio("Workspace", PAGES, key="page")
    st.divider()
    st.subheader("⚙️ Machine configuration")
    st.selectbox("Preset", list(PRESETS), key="preset", on_change=apply_preset)
    with st.expander("Caches", expanded=True):
        st.select_slider("L1D size", ["4KB", "8KB", "16KB", "32KB", "64KB", "128KB"], key="l1_size")
        st.select_slider("L2 size", ["64KB", "128KB", "256KB", "512KB", "1MB"], key="l2_size")
        st.select_slider("L3 size", ["1MB", "2MB", "4MB", "8MB", "16MB"], key="l3_size")
        st.selectbox("Associativity", [1, 2, 4, 8, 16], key="assoc")
        st.selectbox("Block size (B)", [16, 32, 64, 128], key="block")
        st.selectbox("L1D replacement", list(POLICIES), key="l1_policy")
        st.selectbox("L2/L3 replacement", list(POLICIES), key="l2_policy")
        st.selectbox("L1D prefetcher", ["none", "nextline", "stride"], key="prefetch")
        st.selectbox("L1D victim cache (entries)", [0, 4, 8, 16], key="victim")
    with st.expander("Virtual memory"):
        st.selectbox("Page size", ["4KB", "16KB", "64KB", "2MB"], key="page_size")
        st.selectbox("Frame replacement", ["lru", "fifo", "random", "clock"], key="frame_policy")
        st.selectbox("Physical memory", ["8MB", "16MB", "64MB", "256MB", "1GB"], key="physical_memory")
        st.checkbox("ASID-tagged TLB (multi-process runs)", key="asid")
    with st.expander("DRAM & CPU"):
        st.selectbox("Main memory model", DRAM_CHOICES, key="dram_model")
        st.selectbox("Row-buffer policy", ["open", "closed"], key="dram_policy")
        st.slider("Memory-level parallelism (estimate)", 1, 10, key="mlp",
                  help="Average number of independent DRAM misses overlapped. 1 = blocking CPU.")
    st.caption("Configuration changes apply to the next run.")

page = st.session_state["page"]


def go_to(p):
    st.session_state["page"] = p


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def simulate(label, cfg, workload=None, trace_path=None, limit=30000, procs=None, quantum=2000):
    h = run_simulation(cfg, workload=workload, trace_path=trace_path, limit=limit,
                       procs=procs, quantum=quantum)
    s = h.summary()
    return {"label": label, "summary": s, "timeline": h.timeline, "cfg": cfg,
            "set_misses": h.cache_set_misses(), "insights": insights(s, cfg),
            "elapsed": h.elapsed, "sets": {c.name: c.num_sets for c in h.all_caches}}


def build_pdf_report(res):
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
    summary = res["summary"]
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, rightMargin=16 * mm, leftMargin=16 * mm,
                            topMargin=16 * mm, bottomMargin=16 * mm)
    styles = getSampleStyleSheet()
    head = colors.HexColor("#173b57")

    def tbl(rows, widths=None, small=False):
        t = Table(rows, colWidths=widths, repeatRows=1)
        t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), head),
                               ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                               ("GRID", (0, 0), (-1, -1), .4, colors.HexColor("#b8c7d3")),
                               ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f0f5f8")]),
                               ("FONTSIZE", (0, 0), (-1, -1), 8 if small else 9),
                               ("PADDING", (0, 0), (-1, -1), 5)]))
        return t
    S = []
    S.append(Paragraph("AMAS - Memory Architecture Simulator", styles["Title"]))
    S.append(Paragraph("Simulation performance report", styles["Heading2"]))
    S.append(Paragraph("Workload: %s" % res["label"], styles["BodyText"]))
    S.append(Spacer(1, 5 * mm))
    e, m = summary["energy"], summary["mlp_model"]
    S.append(tbl([["Metric", "Result"],
                  ["Memory accesses", "{:,}".format(summary["accesses"])],
                  ["Overall AMAT", "%.3f cycles/access" % summary["amat"]],
                  ["AMAT excluding page faults", "%.3f" % summary["amat_excl_faults"]],
                  ["Translation / cache / fault cycles per access", "%.3f / %.3f / %.3f" % (
                      summary["avg_translation_cycles"], summary["avg_cache_cycles"], summary["avg_fault_cycles"])],
                  ["Page faults", str(summary["vm"]["page_faults"])],
                  ["DRAM reads / writes", "%s / %s" % (summary["memory"]["reads"], summary["memory"]["writes"])],
                  ["Energy (illustrative)", "%.1f uJ  (%.3f nJ/access)" % (e["total_nj"] / 1000, e["per_access_nj"])],
                  ["MLP-adjusted AMAT (x%.1f)" % m["effective_mlp"], "%.3f cycles/access" % m["estimated_amat"]]],
                 [85 * mm, 85 * mm]))
    S.append(Spacer(1, 6 * mm))
    S.append(Paragraph("Cache levels", styles["Heading2"]))
    rows = [["Cache", "Accesses", "Misses", "Miss %", "Compuls.", "Capacity", "Conflict", "Victim hits"]]
    for n, d in summary["caches"].items():
        rows.append([n, d["accesses"], d["misses"], "%.2f" % (100 * d["miss_rate"]),
                     d["compulsory"], d["capacity"], d["conflict"], d["victim_hits"]])
    S.append(tbl(rows, small=True))
    if summary["dram"]:
        d = summary["dram"]
        S.append(Spacer(1, 4 * mm))
        S.append(Paragraph("DRAM: row-buffer hit rate %.1f%%, %d conflicts, %d activates." % (
            100 * d["row_hit_rate"], d["row_conflicts"], d["activates"]), styles["BodyText"]))
    S.append(Spacer(1, 6 * mm))
    S.append(Paragraph("Automatic insights", styles["Heading2"]))
    for lvl, msg in res["insights"]:
        S.append(Paragraph("&bull; " + msg.replace("&", "&amp;").replace("<", "&lt;"), styles["BodyText"]))
    doc.build(S)
    return buf.getvalue()


def show_insights(items):
    for lvl, msg in items:
        {"good": st.success, "warn": st.warning, "tip": st.info, "info": st.info}[lvl](msg)


def show_results(res):
    s = res["summary"]
    st.caption("Last run: **%s** · %s accesses simulated in %.2fs" % (
        res["label"], "{:,}".format(s["accesses"]), res["elapsed"]))
    t_ov, t_c, t_vm, t_dram, t_time, t_exp = st.tabs(
        ["📊 Overview", "🗄️ Caches", "🗺️ Translation & VM", "⚡ DRAM · Energy · MLP",
         "⏱️ Timeline", "⬇️ Export"])
    l1 = s["caches"]["L1D"]
    tlb0 = next(iter(s["tlbs"].values()))
    with t_ov:
        a, b, c, d, e, f = st.columns(6)
        a.metric("Accesses", "{:,}".format(s["accesses"]))
        b.metric("AMAT", "%.2f cyc" % s["amat"])
        c.metric("L1D miss rate", "%.2f %%" % (100 * l1["miss_rate"]))
        d.metric("L1 TLB miss", "%.2f %%" % (100 * tlb0["miss_rate"]))
        e.metric("Page faults", "{:,}".format(s["vm"]["page_faults"]))
        f.metric("Energy / access", "%.2f nJ" % s["energy"]["per_access_nj"])
        st.subheader("💡 Automatic insights")
        show_insights(res["insights"])
        lat = pd.DataFrame({"Component": ["Translation", "Cache + DRAM", "Page faults"],
                            "Cycles per access": [s["avg_translation_cycles"], s["avg_cache_cycles"],
                                                  s["avg_fault_cycles"]]})
        chart(px.bar(lat, x="Cycles per access", y="Component", orientation="h",
                     color="Component", title="Where the time goes (average cycles per access)"))
    with t_c:
        rows = []
        for n, d in s["caches"].items():
            rows.append({"Cache": n, "Accesses": d["accesses"], "Hits": d["hits"], "Misses": d["misses"],
                         "Hit %": round(100 * d["hit_rate"], 2), "Miss %": round(100 * d["miss_rate"], 2),
                         "Global miss %": round(100 * d["global_miss_rate"], 3),
                         "Evictions": d["evictions"], "Writebacks": d["writebacks"],
                         "Victim hits": d["victim_hits"], "Prefetch useful": d["prefetch_useful"],
                         "Prefetch issued": d["prefetch_issued"]})
        df = pd.DataFrame(rows)
        table(df)
        c1, c2 = st.columns(2)
        with c1:
            chart(px.bar(df, x="Cache", y=["Hit %", "Miss %"], barmode="group",
                         title="Local hit / miss rate per level"))
        with c2:
            m3 = pd.DataFrame([{"Cache": n, "Type": k.capitalize(), "Misses": d[k]}
                               for n, d in s["caches"].items() if d["accesses"]
                               for k in ("compulsory", "capacity", "conflict")])
            if not m3.empty:
                chart(px.bar(m3, x="Cache", y="Misses", color="Type", barmode="stack",
                             title="3C miss classification per level"))
        names = [n for n in res["set_misses"] if sum(res["set_misses"][n]) > 0]
        if names:
            pick = st.selectbox("Set-miss heat map for", names, index=names.index("L1D") if "L1D" in names else 0)
            arr = np.array(res["set_misses"][pick], dtype=float)
            w = 16 if len(arr) >= 16 else len(arr)
            pad = (-len(arr)) % w
            grid = np.pad(arr, (0, pad)).reshape(-1, w)
            if grid.shape[0] > 64:                     # keep big caches readable
                step = int(np.ceil(grid.shape[0] / 64))
                grid = np.array([grid[i:i + step].sum(axis=0) for i in range(0, grid.shape[0], step)])
            chart(px.imshow(grid, aspect="auto", color_continuous_scale="Turbo",
                            labels=dict(x="set (column)", y="set group (row)", color="misses"),
                            title="Which sets take the misses? Hot stripes = conflict pressure"))
    with t_vm:
        v = s["vm"]
        a, b, c, d = st.columns(4)
        a.metric("Page walks", "{:,}".format(v["page_walks"]))
        b.metric("Page faults", "{:,}".format(v["page_faults"]))
        c.metric("Page evictions", "{:,}".format(v["page_evictions"]))
        d.metric("Dirty evictions", "{:,}".format(v["dirty_page_evictions"]))
        table(pd.DataFrame([{"TLB": n, "Lookups": x["lookups"], "Hits": x["hits"], "Misses": x["misses"],
                             "Miss %": round(100 * x["miss_rate"], 3),
                             "Reach (KB)": s["tlb_reach_bytes"][n] // 1024} for n, x in s["tlbs"].items()]))
        sc = s["scheduling"]
        if sc["context_switches"]:
            st.info("**%d context switches** across %d address spaces · ASID %s · **%d TLB flushes**" % (
                sc["context_switches"], sc["address_spaces"], "ON" if sc["asid_enabled"] else "OFF",
                sc["tlb_flushes"]))
    with t_dram:
        c1, c2 = st.columns(2)
        d = s["dram"]
        with c1:
            if d:
                chart(px.pie(pd.DataFrame({"Outcome": ["Row hit", "Row empty", "Row conflict"],
                                           "Count": [d["row_hits"], d["row_empty"], d["row_conflicts"]]}),
                             names="Outcome", values="Count", hole=.5,
                             title="DRAM row-buffer outcomes (%.0f%% hit)" % (100 * d["row_hit_rate"])))
                chart(px.bar(pd.DataFrame({"Bank": range(len(d["bank_accesses"])), "Accesses": d["bank_accesses"]}),
                             x="Bank", y="Accesses", title="Bank load balance"))
            else:
                st.info("Flat DRAM latency selected. Choose **Banked DRAM** in the sidebar to see row-buffer behaviour.")
        with c2:
            bd = {k: v for k, v in s["energy"]["breakdown"].items() if v > 0}
            chart(px.pie(pd.DataFrame({"Component": list(bd), "nJ": list(bd.values())}),
                         names="Component", values="nJ", hole=.5,
                         title="Energy breakdown (%.1f uJ, illustrative)" % (s["energy"]["total_nj"] / 1000)))
        m = s["mlp_model"]
        a, b, c = st.columns(3)
        a.metric("DRAM-bound share of cycles", "%.0f %%" % (100 * m["dram_bound_cycle_share"]))
        b.metric("MLP-adjusted AMAT (x%.0f)" % m["effective_mlp"], "%.2f cyc" % m["estimated_amat"],
                 "%.2fx faster" % m["speedup"] if m["speedup"] > 1.005 else None)
        c.metric("Energy-delay product", "%.2e" % s["energy"]["energy_delay_product"])
        st.caption("MLP and energy are first-order estimates: MLP divides DRAM-bound cycles by min(MLP, MSHRs); "
                   "energy uses illustrative per-event coefficients (see memsim/energy.py).")
    with t_time:
        if res["timeline"]:
            tdf = pd.DataFrame(res["timeline"])
            chart(px.line(tdf, x="Access #", y="Latency (cycles)", color="Operation", log_y=True,
                          title="Per-access latency, first %d accesses (log scale)" % len(tdf)))
            chart(px.line(tdf, x="Access #", y="Cumulative cycles", title="Cumulative cycles"))
            with st.expander("Inspect individual accesses"):
                table(tdf)
    with t_exp:
        flat = pd.json_normalize(s, sep=".")
        flat = flat[[c for c in flat.columns if not isinstance(flat[c].iloc[0], list)]]
        st.download_button("⬇ Summary (CSV)", flat.to_csv(index=False), "amas_summary.csv", "text/csv")
        st.download_button("⬇ Full result (JSON)", json.dumps(s, indent=2, default=str),
                           "amas_result.json", "application/json")
        st.download_button("⬇ Configuration used (JSON)", json.dumps(res["cfg"], indent=2, default=str),
                           "amas_config.json", "application/json")
        try:
            st.download_button("⬇ PDF performance report", build_pdf_report(res),
                               "amas_report.pdf", "application/pdf")
        except Exception as ex:                      # reportlab missing, etc.
            st.warning("PDF export unavailable: %s" % ex)


# --------------------------------------------------------------------------
# Pages
# --------------------------------------------------------------------------
st.markdown('<div class="hero"><h1>🔬 MemScope</h1>'
            '<p><b>See inside your computer\'s memory.</b> Caches · TLB · virtual memory · DRAM · energy · multi-core coherence</p></div>',
            unsafe_allow_html=True)

if page == "🏠 Overview":
    c1, c2, c3 = st.columns(3)
    c1.markdown('<div class="card"><h4>🧪 Simulate</h4><p>Run 13 built-in workloads, your own trace file, or several '
                'processes sharing one machine. Get AMAT, 3C misses, set heat maps, DRAM row-buffer stats, '
                'energy and automatic tuning advice.</p></div>', unsafe_allow_html=True)
    c2.markdown('<div class="card"><h4>📈 Explore</h4><p>Compare two machines side by side, sweep any parameter '
                'to find the knee of the curve, and measure every replacement policy against Belady\'s '
                'optimal algorithm.</p></div>', unsafe_allow_html=True)
    c3.markdown('<div class="card"><h4>🧵 Understand</h4><p>Watch MESI/MOESI coherence traffic, expose false '
                'sharing, and learn with an interactive AMAT calculator and quiz.</p></div>',
                unsafe_allow_html=True)
    st.markdown("")
    st.subheader("What's new in v3")
    st.markdown("""
- **New engine features:** SRRIP/BRRIP policies, victim cache, banked **DRAM row-buffer** model, **ASID** multi-process address spaces, **MOESI**, false-sharing detection, **energy** and **MLP** models.
- **New workloads:** 5-point stencil, sparse matrix-vector product, tiled matmul, cyclic thrash loop.
- **New workspaces:** Compare, Sweeps, Policy Lab (with Belady OPT), redesigned Multi-Core lab, Learn page with calculator + quiz.
- **Quality:** automatic insights, set-miss heat maps, trace upload (`.txt` / `.gz`), presets, 70+ unit tests.
""")
    st.button("▶ Start with a demo simulation", type="primary",
              on_click=go_to, args=("🧪 Simulator",))
    last = st.session_state["results"].get("sim")
    if last:
        st.subheader("Your last simulation")
        a, b, c = st.columns(3)
        a.metric("Workload", last["label"][:28])
        b.metric("AMAT", "%.2f cycles" % last["summary"]["amat"])
        c.metric("L1D miss rate", "%.2f %%" % (100 * last["summary"]["caches"]["L1D"]["miss_rate"]))

elif page == "🧪 Simulator":
    st.subheader("Simulator")
    mode = st.radio("Input", ["Built-in workload", "Several processes (ASID demo)", "Upload trace file"],
                    horizontal=True)
    limit = st.slider("Maximum accesses", 1000, 250000, 30000, step=1000)
    workload = trace_file = procs = None
    label = ""
    quantum = 2000
    if mode == "Built-in workload":
        wname = st.selectbox("Workload", list(WORKLOADS))
        custom = st.text_input("…or custom spec (optional)", placeholder="matmul:n=48,order=ikj,tile=8")
        workload = custom.strip() or WORKLOADS[wname]
        label = workload
        if not custom.strip() and wname in MLP_HINT:
            st.caption("💡 Typical memory-level parallelism for this pattern is about **%d** "
                       "(set it in the sidebar to see the MLP-adjusted estimate)." % MLP_HINT[wname])
    elif mode == "Several processes (ASID demo)":
        pick = st.multiselect("Processes (each gets its own address space)", list(WORKLOADS),
                              default=["Sequential scan", "Zipf (hot / cold data)", "Pointer chasing"])
        quantum = st.slider("Scheduling quantum (accesses)", 200, 10000, 1500, step=100)
        procs = [WORKLOADS[p] for p in pick]
        label = " | ".join(pick)
        st.caption("Toggle **ASID-tagged TLB** in the sidebar and compare TLB flushes and AMAT.")
    else:
        up = st.file_uploader("Trace file (one access per line: `R 0x1000`, `W 4096`, `I 0x400000`)",
                              type=["txt", "gz", "trc", "log", "din"])
        if up is not None:
            suffix = ".gz" if up.name.endswith(".gz") else ".txt"
            tmp = os.path.join(tempfile.gettempdir(), "amas_upload" + suffix)
            with open(tmp, "wb") as fh:
                fh.write(up.getvalue())
            trace_file, label = tmp, "trace: " + up.name
    if btn("▶ Run simulation", type="primary"):
        if mode == "Several processes (ASID demo)" and len(procs or []) < 2:
            st.error("Pick at least two processes.")
        elif mode == "Upload trace file" and not trace_file:
            st.error("Upload a trace file first.")
        else:
            try:
                with st.spinner("Simulating…"):
                    st.session_state["results"]["sim"] = simulate(
                        label, make_config(params()), workload, trace_file, limit, procs, quantum)
            except Exception as ex:
                st.error("Simulation error: %s" % ex)
    res = st.session_state["results"].get("sim")
    if res:
        show_results(res)
    else:
        st.info("Pick a machine in the sidebar, choose a workload and press **Run simulation**.")

elif page == "⚖️ Compare":
    st.subheader("Compare two machines on the same workload")
    st.caption("Machine **A** is the sidebar configuration. Machine **B** = A plus the changes you pick below.")
    wname = st.selectbox("Workload", list(WORKLOADS), index=5)
    limit = st.slider("Accesses", 2000, 100000, 20000, step=2000)
    P = params()
    c = st.columns(4)
    B = dict(P)
    B["l1_size"] = c[0].select_slider("B: L1D size", ["4KB", "8KB", "16KB", "32KB", "64KB", "128KB"], P["l1_size"])
    B["assoc"] = c[1].selectbox("B: associativity", [1, 2, 4, 8, 16], [1, 2, 4, 8, 16].index(P["assoc"]))
    B["l1_policy"] = c[2].selectbox("B: L1D policy", list(POLICIES), list(POLICIES).index(P["l1_policy"]))
    B["prefetch"] = c[3].selectbox("B: prefetcher", ["none", "nextline", "stride"],
                                   ["none", "nextline", "stride"].index(P["prefetch"]))
    c = st.columns(4)
    B["victim"] = c[0].selectbox("B: victim cache", [0, 4, 8, 16], [0, 4, 8, 16].index(P["victim"]))
    B["page_size"] = c[1].selectbox("B: page size", ["4KB", "16KB", "64KB", "2MB"],
                                    ["4KB", "16KB", "64KB", "2MB"].index(P["page_size"]))
    B["dram_model"] = c[2].selectbox("B: memory", DRAM_CHOICES, DRAM_CHOICES.index(P["dram_model"]))
    B["mlp"] = c[3].slider("B: MLP", 1, 10, P["mlp"])
    if btn("▶ Run comparison", type="primary"):
        try:
            with st.spinner("Running both machines…"):
                ra = simulate("A", make_config(P), WORKLOADS[wname], limit=limit)
                rb = simulate("B", make_config(B), WORKLOADS[wname], limit=limit)
            st.session_state["results"]["cmp"] = (ra, rb, wname)
        except Exception as ex:
            st.error("Simulation error: %s" % ex)
    if "cmp" in st.session_state["results"]:
        ra, rb, wn = st.session_state["results"]["cmp"]
        rows = compare(ra["summary"], rb["summary"])
        df = pd.DataFrame(rows)
        faster = ra["summary"]["cycles"] / rb["summary"]["cycles"] if rb["summary"]["cycles"] else 1
        st.success("On **%s**, machine B is **%.2fx %s** than machine A." % (
            wn, faster if faster >= 1 else 1 / faster, "faster" if faster >= 1 else "slower"))
        table(df.round(3))
        long = pd.melt(df[df["Metric"] != "Total cycles"], id_vars="Metric", value_vars=["A", "B"],
                       var_name="Machine", value_name="Value")
        chart(px.bar(long, x="Metric", y="Value", color="Machine", barmode="group", log_y=True,
                     title="Metric comparison (log scale)"))
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Insights for A**")
            show_insights(ra["insights"][:4])
        with c2:
            st.markdown("**Insights for B**")
            show_insights(rb["insights"][:4])

elif page == "📈 Sweeps":
    st.subheader("Parameter sweeps")
    SW = {
        "L1D size": (["caches.0.size"], ["4KB", "8KB", "16KB", "32KB", "64KB", "128KB"], {}),
        "L1D associativity": (["caches.0.assoc"], [1, 2, 4, 8, 16], {}),
        "Block size (all levels)": (["caches.0.block_size", "caches.1.block_size", "caches.2.block_size",
                                     "l1i.block_size"], [16, 32, 64, 128, 256], {}),
        "Page size": (["page_size"], ["4KB", "16KB", "64KB", "256KB", "2MB"], {}),
        "Physical memory": (["physical_memory"], ["4MB", "8MB", "16MB", "32MB", "64MB", "256MB"], {}),
        "L1 TLB entries": (["tlbs.0.entries"], [8, 16, 32, 64, 128, 256], {}),
        "DRAM banks": (["memory.banks"], [1, 2, 4, 8, 16, 32], {"memory": {"latency": 200, "model": "dram"}}),
        "Memory-level parallelism": (["cpu.mlp"], [1, 2, 4, 8, 10], {}),
        "Victim-cache entries": (["caches.0.victim_entries"], [0, 2, 4, 8, 16], {}),
    }
    c1, c2, c3 = st.columns([2, 2, 1])
    pname = c1.selectbox("Parameter to vary", list(SW))
    wname = c2.selectbox("Workload", list(WORKLOADS), index=5)
    limit = c3.number_input("Accesses", 2000, 100000, 15000, step=1000)
    metrics = st.multiselect("Metrics", list(DEFAULT_METRICS), default=["AMAT (cycles)", "L1D miss rate %"])
    if btn("▶ Run sweep", type="primary"):
        paths, values, extra = SW[pname]
        cfg = make_config(params())
        for k, v in extra.items():
            cfg[k] = copy.deepcopy(v)
        with st.spinner("Running %d simulations…" % len(values)):
            rows = sweep(cfg, WORKLOADS[wname], int(limit), paths, values)
        st.session_state["results"]["sweep"] = (pname, wname, rows)
    if "sweep" in st.session_state["results"]:
        pname, wname, rows = st.session_state["results"]["sweep"]
        df = pd.DataFrame(rows)
        df["value"] = df["value"].astype(str)
        if "error" in df:
            bad = df[df["error"].notna()]
            if not bad.empty:
                st.warning("Skipped invalid points: " + "; ".join(
                    "%s (%s)" % (r["value"], r["error"]) for _, r in bad.iterrows()))
            df = df[df["error"].isna()].drop(columns="error")
        shown = [m for m in metrics if m in df.columns]
        if shown and not df.empty:
            for m in shown:
                fig = px.line(df, x="value", y=m, markers=True, title="%s vs %s  (%s)" % (m, pname, wname))
                fig.update_xaxes(title=pname, type="category")
                chart(fig)
            table(df.round(4))
            st.download_button("⬇ Sweep data (CSV)", df.to_csv(index=False), "amas_sweep.csv", "text/csv")

elif page == "🔬 Policy Lab":
    st.subheader("Replacement-policy lab (with Belady's optimal bound)")
    st.caption("Runs one cache against the data-access stream of a workload. **OPT** evicts the block used farthest "
               "in the future - no real policy can beat it, so the gap shows how much room is left.")
    c = st.columns(4)
    wname = c[0].selectbox("Workload", list(WORKLOADS), index=len(WORKLOADS) - 1)
    size = c[1].select_slider("Cache size", ["4KB", "8KB", "16KB", "32KB", "64KB"], "32KB")
    assoc = c[2].selectbox("Associativity", [1, 2, 4, 8, 16], 3)
    limit = c[3].number_input("Accesses", 2000, 100000, 40000, step=2000)
    chosen = st.multiselect("Policies", list(POLICIES), default=list(POLICIES))
    if btn("▶ Compare policies", type="primary"):
        with st.spinner("Simulating %d policies + OPT…" % len(chosen)):
            rows = policy_lab(WORKLOADS[wname], int(limit), parse_size(size), 64, assoc, chosen)
        st.session_state["results"]["policy"] = (wname, rows)
    if "policy" in st.session_state["results"]:
        wname, rows = st.session_state["results"]["policy"]
        df = pd.DataFrame([r for r in rows if "error" not in r])
        table(df.round(3))
        df["Kind"] = np.where(df["Policy"].str.startswith("OPT"), "Optimal bound", "Real policy")
        chart(px.bar(df, x="Policy", y="Miss rate %", color="Kind",
                     color_discrete_map={"Optimal bound": "#2dd4bf", "Real policy": "#5b8def"},
                     title="Miss rate on %s" % wname))
        real = df[df["Kind"] == "Real policy"]
        if not real.empty:
            best = real.loc[real["Misses"].idxmin()]
            st.info("Best real policy: **%s** with %.2f%% misses - %.1f%% above the OPT lower bound." % (
                best["Policy"], best["Miss rate %"], best["Gap to OPT %"]))

elif page == "🧵 Multi-Core":
    st.subheader("Multi-core cache-coherence lab")
    c = st.columns(4)
    cores = c[0].slider("Cores", 2, 8, 4)
    lines = c[1].slider("Cache lines / core", 2, 256, 32)
    bs = c[2].selectbox("Block size (B)", [32, 64, 128], 1)
    rounds = c[3].slider("Rounds", 2, 60, 12)
    scen = st.selectbox("Sharing pattern", list(SCENARIOS), format_func=lambda k: "%s - %s" % (k, SCENARIOS[k]))
    mode = st.radio("Mode", ["Single run", "MESI vs MOESI", "False sharing: unpadded vs padded"], horizontal=True)

    def run_coh(protocol, scenario):
        sim = MESISimulator(cores, lines, bs, protocol=protocol)
        sim.run(scenario_trace(scenario, cores, bs, rounds))
        return sim

    COLORS = {"M": "background-color:#7f1d1d", "O": "background-color:#78350f",
              "E": "background-color:#14532d", "S": "background-color:#1e3a8a",
              "I": "background-color:#1f2937;color:#6b7280"}

    if btn("▶ Run coherence simulation", type="primary"):
        if mode == "Single run":
            st.session_state["results"]["coh"] = ("single", {"MESI": run_coh("mesi", scen)})
        elif mode == "MESI vs MOESI":
            st.session_state["results"]["coh"] = ("cmp", {"MESI": run_coh("mesi", scen),
                                                          "MOESI": run_coh("moesi", scen)})
        else:
            st.session_state["results"]["coh"] = ("fs", {"Unpadded": run_coh("mesi", "false_sharing"),
                                                         "Padded": run_coh("mesi", "false_sharing_padded")})
    if "coh" in st.session_state["results"]:
        kind, sims = st.session_state["results"]["coh"]
        rows = []
        for n, sim in sims.items():
            d = sim.stats.as_dict()
            rows.append({"Run": n, "Cycles": d["total_cycles"], "Cycles/access": round(d["avg_cycles_per_access"], 2),
                         "BusRd": d["bus_read"], "BusRdX/Upgr": d["bus_read_exclusive"],
                         "Invalidations": d["invalidations"], "False-sharing inv.": d["false_sharing_invalidations"],
                         "True-sharing inv.": d["true_sharing_invalidations"], "Writebacks": d["writebacks"],
                         "Cache-to-cache": d["cache_to_cache_transfers"]})
        cdf = pd.DataFrame(rows)
        table(cdf)
        if kind != "single":
            long = pd.melt(cdf, id_vars="Run", value_vars=["Cycles", "Invalidations", "Writebacks"])
            chart(px.bar(long, x="variable", y="value", color="Run", barmode="group",
                         title="Protocol / layout comparison"))
        if kind == "fs":
            a, b = sims["Unpadded"].stats.total_cycles, sims["Padded"].stats.total_cycles
            st.success("Padding each variable to its own cache block cuts coherence cost by **%.1fx** "
                       "(%d → %d cycles)." % (a / b if b else 0, a, b))
        elif kind == "cmp":
            m, o = sims["MESI"].stats, sims["MOESI"].stats
            msg = "MOESI performed **%d** writebacks vs **%d** for MESI." % (o.writebacks, m.writebacks)
            if o.writebacks < m.writebacks:
                msg += " The Owned state lets a dirty block be shared without updating memory."
            else:
                msg += " This pattern has no dirty block shared between readers, so the Owned state does not help."
            st.info(msg)
        first = next(iter(sims.values()))
        last = list(sims.values())[-1]
        for n, sim in sims.items():
            with st.expander("Events and final states - %s" % n, expanded=(len(sims) == 1)):
                ev = pd.DataFrame(sim.events)
                table(ev, height=300)
                snap = pd.DataFrame(sim.state_snapshot())
                if not snap.empty:
                    st.dataframe(snap.style.map(lambda v: COLORS.get(v, ""), subset=[c for c in snap.columns if c != "block"]),
                                 hide_index=True, **STRETCH)
                chart(px.bar(pd.DataFrame({"Core": ["Core %d" % i for i in range(sim.cores)],
                                           "Cycles": sim.core_cycles}), x="Core", y="Cycles",
                             title="Coherence cycles per core"))
                hb = sim.hot_blocks()
                if hb:
                    st.markdown("**Hottest blocks (most invalidations)**")
                    table(pd.DataFrame(hb))
        st.download_button("⬇ Event trace (CSV)", pd.DataFrame(last.events).to_csv(index=False),
                           "coherence_trace.csv", "text/csv")
    st.caption("Protocol-state teaching model with a simple latency table - not a cycle-accurate interconnect.")

else:
    st.subheader("Learning center")
    tabs = st.tabs(["📘 Concepts", "🧮 AMAT calculator", "📝 Quiz"])
    with tabs[0]:
        topics = {
            "Cache hit / miss & AMAT": "AMAT = hit time + miss rate × miss penalty. For a hierarchy it nests: "
                                       "`h1 + m1·(h2 + m2·(h3 + m3·mem))`.",
            "3C misses": "**Compulsory**: first touch. **Capacity**: even a fully-associative cache of the same size "
                         "would miss. **Conflict**: only the limited associativity caused it - more ways, a victim "
                         "cache or a smarter policy fixes these.",
            "Replacement policies": "LRU is the baseline. **RRIP** (SRRIP/BRRIP) predicts re-reference distance and "
                                    "resists scans and thrashing; BRRIP keeps part of a cyclic working set alive. "
                                    "**OPT** (Belady) is the unreachable lower bound.",
            "Victim cache": "A tiny fully-associative buffer that holds recently evicted lines; it converts many "
                            "conflict misses in direct-mapped / low-associativity caches into 1-cycle hits.",
            "TLB, paging & ASIDs": "The TLB caches virtual→physical translations; its *reach* = entries × page size. "
                                   "ASID tags let several processes share the TLB without flushing it on each "
                                   "context switch.",
            "DRAM row buffer": "A DRAM bank keeps one row open. Same-row accesses are fast (row hit); a different "
                               "row costs precharge + activate (row conflict). Streaming code enjoys ~95% hits, "
                               "random access does not.",
            "MLP": "Memory-level parallelism: independent misses can overlap in an out-of-order core. Pointer "
                   "chasing has MLP = 1; streaming loops approach the MSHR count.",
            "MESI / MOESI & false sharing": "M = dirty private, E = clean private, S = shared, I = invalid; MOESI adds "
                                            "**O** = dirty shared owner. *False sharing*: different variables in the "
                                            "same block ping-pong the line - pad them.",
        }
        for t, body in topics.items():
            with st.expander(t):
                st.markdown(body)
        st.markdown("**Try it:** run *Cyclic loop (thrash)* in the Policy Lab, then compare LRU, BRRIP and OPT.")
    with tabs[1]:
        c = st.columns(5)
        h1 = c[0].number_input("L1 hit (cyc)", 1.0, 20.0, 4.0)
        m1 = c[1].slider("L1 miss rate", 0.0, 1.0, 0.05, 0.01)
        h2 = c[2].number_input("L2 hit (cyc)", 1.0, 60.0, 12.0)
        m2 = c[3].slider("L2 local miss rate", 0.0, 1.0, 0.30, 0.01)
        mem = c[4].number_input("Memory (cyc)", 20.0, 1000.0, 200.0)
        amat = h1 + m1 * (h2 + m2 * mem)
        st.metric("AMAT", "%.2f cycles" % amat)
        parts = pd.DataFrame({"Part": ["L1 hit time", "L2 hit contribution", "Memory contribution"],
                              "Cycles": [h1, m1 * h2, m1 * m2 * mem]})
        chart(px.bar(parts, x="Cycles", y="Part", orientation="h", title="AMAT = h1 + m1·(h2 + m2·mem)"))
    with tabs[2]:
        QUIZ = [
            ("A cache miss that would also miss in a fully-associative cache of equal size is a…",
             ["Compulsory miss", "Capacity miss", "Conflict miss"], 1),
            ("What does an ASID-tagged TLB avoid?", ["Page faults", "Flushing the TLB on context switches",
                                                     "Cache conflicts"], 1),
            ("Which policy is the unreachable lower bound on misses?", ["LRU", "SRRIP", "Belady OPT"], 2),
            ("Pointer chasing typically has memory-level parallelism of…", ["1", "4", "10"], 0),
            ("In MOESI, the Owned state lets a dirty block be shared without…",
             ["Invalidating sharers", "Writing it back to memory", "A bus transaction"], 1),
        ]
        score = 0
        answers = []
        for i, (q, opts, ans) in enumerate(QUIZ):
            answers.append(st.radio("%d. %s" % (i + 1, q), opts, index=None, key="quiz%d" % i))
        if st.button("Check answers"):
            for (q, opts, ans), given in zip(QUIZ, answers):
                score += int(given == opts[ans])
            (st.success if score >= 4 else st.info)("Score: %d / %d" % (score, len(QUIZ)))

st.divider()
st.markdown('<p class="small-note">MemScope v3.0 · trace-driven educational simulator · energy, MLP and coherence latencies '
            'are first-order models; results depend on configuration and workload.</p>', unsafe_allow_html=True)
