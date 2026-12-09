"""Draw paper-style figures and a summary table from benchmarks/results/speedup/*.json.

    python benchmarks/plot_speedup.py [results_dir]   # writes benchmarks/figures/*.pdf|png

Runs are grouped by "setting" (cpu-6t, cpu-2t, cuda-fp16, ...). Each setting gets its own
panel, so CPU and GPU numbers are never mixed on one axis.
"""
import json
import statistics
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ROOT = Path(__file__).resolve().parent
RESULTS = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results" / "speedup"
FIGURES = ROOT / "figures"

# Validated categorical palettes (dataviz validator, light mode).
# Model size: any three of these together pass the all-pairs check used for scatter plots.
SIZE_COLOR = {"tiny": "#257de0", "base": "#f47230", "small": "#00b894", "large-v2": "#6a4ce2"}
# Technique: adjacent-pair validated, used for grouped bars.
TECH_COLOR = {"spec": "#ec4647", "int8": "#008a17", "int8+spec": "#f2a600",
              "medusa-linear": "#257de0", "medusa-block": "#ee7fac"}
MARKER = {"fp32": "o", "spec": "^", "int8": "s", "int8+spec": "D",
          "medusa-linear": "*", "medusa-block": "P"}
TECH_LABEL = {"fp32": "greedy baseline", "spec": "speculative decoding",
              "int8": "int8 quantization", "int8+spec": "int8 + speculative",
              "medusa-linear": "Medusa-Linear heads", "medusa-block": "Medusa-Block heads"}
ORDER = ["tiny", "base", "base+spec", "base-int8", "small", "small+spec", "small-int8",
         "small-int8+spec", "large-v2", "large-v2+spec", "medusa-linear", "medusa-block"]
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
ENC, DEC = "#257de0", "#f47230"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.edgecolor": MUTED, "axes.labelcolor": TEXT, "xtick.color": MUTED, "ytick.color": MUTED,
    "text.color": TEXT, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "lines.linewidth": 2, "savefig.dpi": 300, "savefig.bbox": "tight",
})


def setting_title(setting, runs):
    gpu = next((d["gpu"] for d in runs if d.get("gpu")), None)
    if setting.startswith("cpu-"):
        return f"CPU, {setting[4:-1]} threads"
    return f"GPU ({gpu or setting.split('-')[0]}), {setting.split('-')[1]}"


def load():
    runs = {}
    for path in sorted(RESULTS.glob("*.json")):
        data = json.loads(path.read_text())
        if "summary" not in data:
            continue
        data.setdefault("setting", f"cpu-{data.get('threads', 6)}t")
        runs[(data["config"], data["setting"])] = data
    return runs


def by_setting(runs):
    out = {}
    for (config, setting), data in runs.items():
        out.setdefault(setting, []).append(data)
    for setting in out:
        out[setting].sort(key=lambda d: ORDER.index(d["config"]) if d["config"] in ORDER else 99)
    # CPU settings first (most threads first), then GPU.
    return dict(sorted(out.items(), key=lambda kv: (not kv[0].startswith("cpu"), kv[0])))


def baseline(runs, data):
    if data["technique"] == "fp32":
        return None
    return runs.get((data["size"], data["setting"]))


def save(fig, name):
    FIGURES.mkdir(exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(FIGURES / f"{name}.{ext}")
    plt.close(fig)
    print("wrote", FIGURES / f"{name}.pdf")


def pareto(points):
    front, best = [], float("inf")
    for x, y in sorted(points):
        if y < best:
            front.append((x, y))
            best = y
    return front


def fig_tradeoff(runs):
    groups = by_setting(runs)
    if not groups:
        return
    fig, axes = plt.subplots(1, len(groups), figsize=(3.3 * len(groups), 2.8), squeeze=False)
    sizes, techs = set(), set()
    for ax, (setting, rows) in zip(axes[0], groups.items()):
        pts = []
        # Alternate labels above/below in x order so neighbours with similar WER do not collide.
        rank = {id(d): i for i, d in enumerate(sorted(rows, key=lambda d: d["summary"]["asr_rtf"]))}
        for d in rows:
            x, y = d["summary"]["asr_rtf"], 100 * d["summary"]["wer"]
            pts.append((x, y))
            sizes.add(d["size"]); techs.add(d["technique"])
            ax.scatter(x, y, s=60 if d["technique"].startswith("medusa") else 44,
                       marker=MARKER[d["technique"]], color=SIZE_COLOR[d["size"]],
                       edgecolor="white", linewidth=1.5, zorder=3)
            above = rank[id(d)] % 2 == 0
            ax.annotate(d["config"], (x, y), xytext=(0, 7 if above else -9), textcoords="offset points",
                        fontsize=6.3, ha="center", va="bottom" if above else "top")
        front = pareto(pts)
        ax.plot(*zip(*front), color=MUTED, linewidth=1, linestyle="--", zorder=2)
        ax.set_title(setting_title(setting, rows), loc="left")
        ax.set_xlabel("ASR real-time factor (lower = faster)")
        ax.margins(x=0.25, y=0.15)
    axes[0][0].set_ylabel("English WER % (lower = better)")
    handles = [Line2D([], [], marker="o", linestyle="", color=SIZE_COLOR[s], markersize=6,
                      label=f"whisper-{s}") for s in SIZE_COLOR if s in sizes]
    handles += [Line2D([], [], marker=MARKER[t], linestyle="", color=MUTED, markersize=6,
                       label=TECH_LABEL[t]) for t in MARKER if t in techs]
    handles.append(Line2D([], [], color=MUTED, linewidth=1, linestyle="--", label="Pareto front"))
    fig.legend(handles=handles, loc="upper center", ncol=min(len(handles), 5), frameon=False,
               bbox_to_anchor=(0.5, 1.13))
    fig.tight_layout()
    save(fig, "fig1_tradeoff")


def fig_speedup(runs):
    groups, bars = [], {}
    for setting, rows in by_setting(runs).items():
        for d in rows:
            base = baseline(runs, d)
            if base:
                key = (setting, d["size"])
                if key not in groups:
                    groups.append(key)
                bars[key + (d["technique"],)] = base["summary"]["asr_seconds"] / d["summary"]["asr_seconds"]
    if not bars:
        return
    techs = [t for t in TECH_COLOR if any(k[2] == t for k in bars)]
    width = 0.8 / len(techs)
    fig, ax = plt.subplots(figsize=(max(4.2, 1.1 * len(groups) + 1.5), 2.7))
    for g, key in enumerate(groups):
        present = [t for t in techs if key + (t,) in bars]
        for i, tech in enumerate(present):
            value = bars[key + (tech,)]
            x = g + (i - (len(present) - 1) / 2) * width
            ax.bar(x, value, width * 0.92, color=TECH_COLOR[tech], edgecolor="white", linewidth=1)
            ax.text(x, value + 0.03, f"{value:.2f}×", ha="center", va="bottom", fontsize=6.3)
    ax.axhline(1, color=TEXT, linewidth=1)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([f"{size}\n{setting}" for setting, size in groups])
    ax.set_ylabel("ASR speedup vs greedy baseline")
    ax.grid(axis="x", visible=False)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=TECH_COLOR[t], label=TECH_LABEL[t]) for t in techs],
              frameon=False, loc="upper left", ncol=2)
    ax.set_ylim(top=ax.get_ylim()[1] * 1.2)
    ax.set_title("Speedup over the same model and hardware (1.0× = no gain)", loc="left")
    fig.tight_layout()
    save(fig, "fig2_speedup")


def fig_breakdown(runs):
    groups = by_setting(runs)
    fig, axes = plt.subplots(1, len(groups), figsize=(3.6 * len(groups), 0.32 * max(len(r) for r in groups.values()) + 1.2),
                             squeeze=False)
    for ax, (setting, rows) in zip(axes[0], groups.items()):
        n = len(rows[0]["samples"])
        for y, d in enumerate(rows):
            enc = d["summary"]["encoder_seconds"] / n
            dec = max(d["summary"]["decoder_seconds"] / n, 0)
            ax.barh(y, enc, height=0.62, color=ENC, edgecolor="white", linewidth=1)
            ax.barh(y, dec, left=enc, height=0.62, color=DEC, edgecolor="white", linewidth=1)
            ax.text(enc + dec, y, f" {enc + dec:.2f}s ({100 * enc / (enc + dec):.0f}% enc)",
                    va="center", fontsize=6.3)
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels([d["config"] for d in rows])
        ax.invert_yaxis()
        ax.set_xlabel("Mean ASR time per utterance (s)")
        ax.grid(axis="y", visible=False)
        ax.set_xlim(right=ax.get_xlim()[1] * 1.35)
        ax.set_title(setting_title(setting, rows), loc="left")
    fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=ENC, label="encoder (+ draft encoder)"),
                        plt.Rectangle((0, 0), 1, 1, color=DEC, label="token decoding")],
               frameon=False, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.08))
    fig.tight_layout()
    save(fig, "fig3_breakdown")


def fig_latency(runs):
    groups = by_setting(runs)
    setting = next(iter(groups))
    chosen = [d for d in groups[setting] if d["config"] in ("base", "small", "small+spec", "small-int8",
                                                            "large-v2", "large-v2+spec", "medusa-linear")][:4]
    colors = ["#257de0", "#f47230", "#00b894", "#f2a600"]
    edges = [3, 7, 11, 15, 19, 26]
    fig, ax = plt.subplots(figsize=(3.6, 2.7))
    for d, color in zip(chosen, colors):
        xs, means, lows, highs = [], [], [], []
        for lo, hi in zip(edges, edges[1:]):
            inside = [s for s in d["samples"] if lo <= s["audio_seconds"] < hi]
            if len(inside) < 2:
                continue
            values = [s["asr_seconds_mean"] for s in inside]
            m, sd = statistics.mean(values), statistics.stdev(values)
            xs.append(statistics.mean(s["audio_seconds"] for s in inside))
            means.append(m); lows.append(m - sd); highs.append(m + sd)
        ax.scatter([s["audio_seconds"] for s in d["samples"]], [s["asr_seconds_mean"] for s in d["samples"]],
                   s=9, color=color, alpha=0.35, linewidth=0)
        ax.plot(xs, means, color=color, label=d["config"])
        ax.fill_between(xs, lows, highs, color=color, alpha=0.15, linewidth=0)
    ax.set_xlabel("Utterance duration (s)")
    ax.set_ylabel("ASR time (s)")
    ax.legend(frameon=False, loc="upper left")
    ax.set_title(f"Latency vs length, {setting_title(setting, chosen)} (mean ± SD)", loc="left")
    fig.tight_layout()
    save(fig, "fig4_latency_vs_length")


def fig_errors(runs):
    data = next((d for (c, s), d in runs.items() if c == "base" and "chrf_pp" in d["samples"][0]), None)
    if not data:
        return
    from scipy.stats import spearmanr
    xs = [100 * s["wer"] for s in data["samples"]]
    ys = [s["chrf_pp"]["es"] for s in data["samples"]]
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    ax.scatter(xs, ys, s=22, color=SIZE_COLOR["base"], edgecolor="white", linewidth=1, zorder=3)
    rho = spearmanr(xs, ys).statistic
    ax.set_xlabel("Utterance English WER % (whisper-base.en)")
    ax.set_ylabel("Utterance Spanish chrF++")
    ax.set_title(f"ASR errors carry into translation (Spearman ρ = {rho:.2f}, n = {len(xs)})",
                 loc="left", fontsize=8)
    fig.tight_layout()
    save(fig, "fig5_error_propagation")


def table(runs):
    head = ("| Setting | Config | WER % | ASR RTF | Speedup | Encoder share | Same text as baseline "
            "| ES chrF++ | FR chrF++ | DE chrF++ |")
    lines = [head, "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for setting, rows in by_setting(runs).items():
        for d in rows:
            s, base = d["summary"], baseline(runs, d)
            speed, same = "—", "—"
            if base:
                speed = f"{base['summary']['asr_seconds'] / s['asr_seconds']:.2f}×"
                ref = {x["id"]: x["hypothesis"] for x in base["samples"]}
                same = f"{sum(ref.get(x['id']) == x['hypothesis'] for x in d['samples'])}/{len(d['samples'])}"
            tr = s.get("translation", {})
            chrf = [f"{tr[lang]['chrf_pp']:.2f}" if lang in tr else "—" for lang in ("es", "fr", "de")]
            lines.append(f"| {setting} | {d['config']} | {100 * s['wer']:.2f} | {s['asr_rtf']:.3f} | {speed} | "
                         f"{100 * s['encoder_seconds'] / s['asr_seconds']:.0f}% | {same} | {' | '.join(chrf)} |")
    out = RESULTS / "summary.md"
    out.write_text("\n".join(lines) + "\n")
    print("wrote", out)
    print("\n".join(lines))


if __name__ == "__main__":
    runs = load()
    print(f"{len(runs)} runs:", ", ".join(f"{c}@{s}" for c, s in sorted(runs)))
    if runs:
        fig_tradeoff(runs)
        fig_speedup(runs)
        fig_breakdown(runs)
        fig_latency(runs)
        fig_errors(runs)
        table(runs)
