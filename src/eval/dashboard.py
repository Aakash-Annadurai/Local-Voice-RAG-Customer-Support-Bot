"""
Eval metrics dashboard and cross-pipeline comparison export.

Loads eval/runs/*.json records, prints a console comparison table, and
renders a multi-panel matplotlib figure exported as PNG.

Usage:
    python src/eval/dashboard.py                          # All pipelines
    python src/eval/dashboard.py --pipelines baseline baseline+drone
    python src/eval/dashboard.py --metrics-only           # Console table only
"""

import argparse
import hashlib
from datetime import datetime
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import yaml


def load_config(config_path: str = "config.yaml") -> dict:
    config_path = Path(config_path)
    if config_path.exists():
        with open(config_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)
    return {}


# Fixed color palette for pipeline names
COLOR_PALETTE = [
    "#4E79A7", "#F28E2B", "#E15759", "#76B7B2",
    "#59A14F", "#EDC948", "#B07AA1", "#FF9DA7",
    "#9C755F", "#BAB0AC",
]


def pipeline_color(name: str) -> str:
    """Get a deterministic color for a pipeline name."""
    idx = int(hashlib.md5(name.encode()).hexdigest(), 16) % len(COLOR_PALETTE)
    return COLOR_PALETTE[idx]


def print_console_table(records: list[dict]):
    """Print a plain-text comparison table to the console."""
    if not records:
        print("[dashboard] No records found.")
        return

    # Header
    names = [r["pipeline_name"] for r in records]
    max_name = max(len(n) for n in names)
    col_w = max(max_name + 2, 20)

    header = f"{'Metric':<30}"
    for name in names:
        header += f"{name:>{col_w}}"
    print("\n" + "=" * len(header))
    print(header)
    print("=" * len(header))

    # Latency
    print("\n--- Latency (ms) ---")
    for key in ["asr", "embed_query", "retrieve", "llm_generate", "tts", "total_round_trip"]:
        row = f"  {key:<28}"
        for r in records:
            val = r.get("latency_ms", {}).get(key, "—")
            row += f"{val:>{col_w}}"
        print(row)

    # Memory
    print("\n--- Memory (MB) ---")
    for key in ["embedder", "llm", "asr", "tts", "index", "total_resident_peak"]:
        row = f"  {key:<28}"
        for r in records:
            val = r.get("memory_mb", {}).get(key, "—")
            row += f"{val:>{col_w}}"
        print(row)

    # Retrieval
    print("\n--- Retrieval ---")
    for key in ["recall_at_5", "recall_at_10", "mrr"]:
        row = f"  {key:<28}"
        for r in records:
            val = r.get("retrieval", {}).get(key, "—")
            if isinstance(val, float):
                val = f"{val:.4f}"
            row += f"{val:>{col_w}}"
        print(row)

    # Generation
    print("\n--- Generation ---")
    for key in ["grounded_accuracy", "hallucination_rate", "quality_score"]:
        row = f"  {key:<28}"
        for r in records:
            val = r.get("generation", {}).get(key, "—")
            if isinstance(val, float):
                val = f"{val:.4f}"
            row += f"{val:>{col_w}}"
        print(row)

    print("=" * len(header))


def render_dashboard(records: list[dict], output_path: Path, dpi: int = 200):
    """Render multi-panel matplotlib figure and save as PNG."""
    n_pipelines = len(records)
    names = [r["pipeline_name"] for r in records]
    colors = [pipeline_color(n) for n in names]

    is_comparison = n_pipelines >= 2

    has_throughput_data = sum(1 for r in records if len(r.get("retrieval", {}).get("throughput_qps_at_ef", {})) > 1) >= 2
    has_latency_dist = any("latency_dist_ms" in r for r in records)

    # List of panels to render
    panels_to_render = ["latency_bar", "memory_bar", "recall_bar", "quality_bar"]
    if has_throughput_data:
        panels_to_render.append("throughput")
    if has_latency_dist:
        panels_to_render.append("latency_box")
    if is_comparison:
        panels_to_render.append("delta")

    n_panels = len(panels_to_render)
    n_cols = min(n_panels, 4)
    n_rows = (n_panels + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 5 * n_rows))
    fig.patch.set_facecolor("#FAFAFA")

    # Flatten axes for easy iteration, handle 1D and 2D
    if n_panels == 1:
        axes_flat = [axes]
    else:
        axes_flat = axes.flatten() if isinstance(axes, np.ndarray) else [axes]

    # Hide unused axes
    for i in range(n_panels, len(axes_flat)):
        axes_flat[i].set_visible(False)

    if is_comparison:
        fig.suptitle("Pipeline Comparison", fontsize=16, fontweight="bold", y=1.05 if n_rows == 1 else 1.02)
    else:
        fig.suptitle(f"Pipeline Summary: {names[0]}", fontsize=16, fontweight="bold", y=1.05 if n_rows == 1 else 1.02)

    ax_idx = 0

    # ---- Panel: Stacked Latency Bar Chart ----
    if "latency_bar" in panels_to_render:
        ax = axes_flat[ax_idx]; ax_idx += 1
        latency_keys = ["asr", "embed_query", "retrieve", "llm_generate", "tts"]
        latency_labels = ["ASR", "Embed", "Retrieve", "Generate", "TTS"]
        latency_colors = ["#4E79A7", "#76B7B2", "#59A14F", "#F28E2B", "#E15759"]

        x = np.arange(n_pipelines)
        bottoms = np.zeros(n_pipelines)

        for ki, (key, label, lc) in enumerate(zip(latency_keys, latency_labels, latency_colors)):
            values = [r.get("latency_ms", {}).get(key, 0) for r in records]
            ax.bar(x, values, bottom=bottoms, label=label, color=lc, width=0.6)
            bottoms += np.array(values)

        ax.set_title("Latency Breakdown (ms)", fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=30, ha="right", fontsize=8)
        ax.legend(fontsize=7, loc="upper right")
        ax.set_ylabel("ms")

    # ---- Panel: Stacked Memory Bar Chart ----
    if "memory_bar" in panels_to_render:
        ax = axes_flat[ax_idx]; ax_idx += 1
        mem_keys = ["embedder", "llm", "asr", "tts", "index"]
        mem_labels = ["Embedder", "LLM", "ASR", "TTS", "Index"]
        mem_colors = ["#4E79A7", "#F28E2B", "#E15759", "#76B7B2", "#59A14F"]

        x = np.arange(n_pipelines)
        bottoms = np.zeros(n_pipelines)
        for ki, (key, label, mc) in enumerate(zip(mem_keys, mem_labels, mem_colors)):
            values = [r.get("memory_mb", {}).get(key, 0) for r in records]
            ax.bar(x, values, bottom=bottoms, label=label, color=mc, width=0.6)
            bottoms += np.array(values)

        ax.set_title("Memory Breakdown (MB)", fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=30, ha="right", fontsize=8)
        ax.legend(fontsize=7, loc="upper right")
        ax.set_ylabel("MB")

    # ---- Panel: Grouped Retrieval Recall Bars ----
    if "recall_bar" in panels_to_render:
        ax = axes_flat[ax_idx]; ax_idx += 1
        x = np.arange(n_pipelines)
        bar_width = 0.35
        recall5 = [r.get("retrieval", {}).get("recall_at_5", 0) for r in records]
        recall10 = [r.get("retrieval", {}).get("recall_at_10", 0) for r in records]

        ax.bar(x - bar_width / 2, recall5, bar_width, label="Recall@5", color="#4E79A7")
        ax.bar(x + bar_width / 2, recall10, bar_width, label="Recall@10", color="#F28E2B")

        ax.set_title("Retrieval Recall", fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=30, ha="right", fontsize=8)
        ax.set_ylim(0, 1.1)
        ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0))
        ax.legend(fontsize=8)
        ax.set_ylabel("Recall")

    # ---- Panel: Grouped Generation Quality Bars ----
    if "quality_bar" in panels_to_render:
        ax = axes_flat[ax_idx]; ax_idx += 1
        x = np.arange(n_pipelines)
        bar_width = 0.35
        quality = [r.get("generation", {}).get("quality_score", 0) for r in records]
        grounded = [r.get("generation", {}).get("grounded_accuracy", 0) for r in records]

        ax.bar(x - bar_width / 2, quality, bar_width, label="Quality Score", color="#59A14F")
        ax.bar(x + bar_width / 2, grounded, bar_width, label="Grounded Acc.", color="#76B7B2")

        ax.set_title("Generation Quality", fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=30, ha="right", fontsize=8)
        ax.set_ylim(0, 1.1)
        ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0))
        ax.legend(fontsize=8)
        ax.set_ylabel("Score")

    # ---- Panel: Throughput vs Recall ----
    if "throughput" in panels_to_render:
        ax = axes_flat[ax_idx]; ax_idx += 1
        for i, r in enumerate(records):
            tp_data = r.get("retrieval", {}).get("throughput_qps_at_ef", {})
            if len(tp_data) > 1:
                efs = sorted(tp_data.keys(), key=lambda x: int(x))
                qps_vals = [tp_data[e] for e in efs]
                ax.plot(efs, qps_vals, "o-", color=colors[i], label=names[i], markersize=6, linewidth=2)

        ax.set_title("Throughput vs ef_search", fontweight="bold")
        ax.set_xlabel("ef_search")
        ax.set_ylabel("Queries/sec")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    # ---- Panel: Latency Distribution Box Plot ----
    if "latency_box" in panels_to_render:
        ax = axes_flat[ax_idx]; ax_idx += 1
        # Pick the baseline or first record to show distributions, or show side-by-side for total round trip?
        # The user said "replace the single latency bar with a small box-and-whisker". Since we show all pipelines,
        # we can show side-by-side boxplots for `total_round_trip` across pipelines, OR boxplots of stages for a single pipeline.
        # "Replace the single latency bar... per stage". Let's show stages for the *first* pipeline as a detailed view,
        # or side-by-side if there's enough space. To keep it simple and match the web UI, let's show the stages of the FIRST selected record.
        r = records[0]
        stages = ["asr", "embed_query", "retrieve", "llm_generate", "tts", "total_round_trip"]
        bxp_stats = []
        for i, s in enumerate(stages):
            d = r.get("latency_dist_ms", {}).get(s)
            if d:
                bxp_stats.append({
                    'label': s.replace("_", "\n"),
                    'med': d['median'], 'q1': d['p25'], 'q3': d['p75'],
                    'whislo': d['min'], 'whishi': d['max']
                })
        
        if bxp_stats:
            ax.bxp(bxp_stats, vert=True, patch_artist=True, showfliers=False, boxprops=dict(facecolor="#6FAFA0", alpha=0.5))
            ax.set_title(f"Latency Dist: {r['pipeline_name']}", fontweight="bold")
            ax.set_ylabel("ms")
            ax.grid(True, axis='y', alpha=0.3)

    # ---- Panel: Delta Comparison ----
    if "delta" in panels_to_render:
        ax = axes_flat[ax_idx]; ax_idx += 1
        ax.axis('off')
        baseline_record = next((r for r in records if r["pipeline_name"] == "baseline"), None)
        if not baseline_record:
            ax.text(0.5, 0.5, "Select 'baseline' pipeline\nto enable delta comparison", 
                    ha='center', va='center', color='red')
        else:
            variants = [r for r in records if r["pipeline_name"] != "baseline"]
            # Just render the first variant for simplicity in PNG to avoid clutter
            if variants:
                var = variants[0]
                metrics = [
                    ('Recall@5', lambda r: r.get("retrieval", {}).get("recall_at_5", 0), True),
                    ('Recall@10', lambda r: r.get("retrieval", {}).get("recall_at_10", 0), True),
                    ('MRR', lambda r: r.get("retrieval", {}).get("mrr", 0), True),
                    ('Quality', lambda r: r.get("generation", {}).get("quality_score", 0), True),
                    ('Grounded', lambda r: r.get("generation", {}).get("grounded_accuracy", 0), True),
                    ('Halluc.', lambda r: r.get("generation", {}).get("hallucination_rate", 0), False),
                    ('Gen P75 ms', lambda r: r.get("latency_dist_ms", {}).get("llm_generate", {}).get("p75", r.get("latency_ms", {}).get("llm_generate", 0)), False),
                ]
                text = f"Delta: {var['pipeline_name']} vs baseline\n\n"
                for label, get_val, higher_better in metrics:
                    b_val = get_val(baseline_record)
                    v_val = get_val(var)
                    diff = v_val - b_val
                    pct = (diff / b_val * 100) if b_val else 0
                    sign = "+" if diff > 0 else ""
                    text += f"{label:<12}: {sign}{pct:>5.1f}%  ({sign}{diff:>6.3f})\n"
                
                ax.text(0.05, 0.95, text, ha='left', va='top', fontfamily='monospace', fontsize=9)
                ax.set_title("Pipeline Delta", fontweight="bold")

    plt.tight_layout()

    # Save
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(output_path), dpi=dpi, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)

    print(f"[dashboard] Saved dashboard to {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Eval metrics dashboard")
    parser.add_argument("--pipelines", nargs="*", default=None,
                        help="Restrict to named pipelines")
    parser.add_argument("--metrics-only", action="store_true",
                        help="Print console table only, no image")
    parser.add_argument("--config", default="config.yaml", help="Config file path")
    args = parser.parse_args()

    config = load_config(args.config)

    # Load records
    from src.eval.run_record import read_all_records
    records = read_all_records(config)

    if not records:
        print("[dashboard] No records found in eval/runs/. Run benchmarks first.")
        return

    # Filter by pipeline names if specified
    if args.pipelines:
        records = [r for r in records if r["pipeline_name"] in args.pipelines]
        if not records:
            print(f"[dashboard] No records matching: {args.pipelines}")
            return

    print(f"[dashboard] Found {len(records)} pipeline record(s)")

    # Console table
    print_console_table(records)

    if args.metrics_only:
        return

    # Generate dashboard image
    eval_cfg = config.get("eval", {})
    exports_dir = Path(eval_cfg.get("exports_dir", "eval/exports"))
    dpi = eval_cfg.get("dashboard_dpi", 200)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = exports_dir / f"comparison_{timestamp}.png"

    render_dashboard(records, output_path, dpi)


if __name__ == "__main__":
    main()
