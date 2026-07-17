import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import HARDWARE, MODELS


PLOTS_DIR = "plots"
RESULTS_DIR = "results"

MODEL_ORDER = list(MODELS.keys())
HW_ORDER = list(HARDWARE.keys())

HW_LABELS = {k: v.name for k, v in HARDWARE.items()}
HW_BW = {k: v.bandwidth_gb_s for k, v in HARDWARE.items()}

MODEL_COLORS = {
    "7B":  "#1f77b4",
    "13B": "#ff7f0e",
    "70B": "#2ca02c",
}

HW_MARKERS = {
    "pcie3": "o",
    "pcie4": "s",
    "nvlink3": "^",
    "nvlink4": "D",
}


def _ensure_dirs():
    os.makedirs(PLOTS_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)


def _metric_df(df: pd.DataFrame, mode: str, metric: str) -> pd.DataFrame:
    out = df[(df["mode"] == mode) & (df["metric"] == metric)].copy()
    return out


def _fmt_x(v: float) -> str:
    if pd.isna(v):
        return ""
    if abs(v) >= 1000:
        return f"{v:.0f}"
    if abs(v) >= 100:
        return f"{v:.1f}"
    if abs(v) >= 10:
        return f"{v:.2f}"
    return f"{v:.2f}"


def _savefig(path: str):
    plt.tight_layout()
    plt.savefig(path, dpi=180, bbox_inches="tight")
    plt.close()


def _workload_label(prompt_len: int, output_len: int) -> str:
    return f"P{int(prompt_len)} / O{int(output_len)}"


def _comparison_table(df: pd.DataFrame) -> pd.DataFrame:
    keys = ["model", "hardware", "arrival_rate", "prompt_len", "output_len"]

    ttft = _metric_df(df, "comparison", "ttft_speedup")[keys + ["value"]].rename(
        columns={"value": "ttft_speedup"}
    )
    tput = _metric_df(df, "comparison", "throughput_gain")[keys + ["value"]].rename(
        columns={"value": "throughput_gain"}
    )

    transfer_pct = _metric_df(df, "disaggregated", "transfer_pct_of_e2e")[keys + ["value"]].rename(
        columns={"value": "transfer_pct_of_e2e"}
    )
    transfer_mean = _metric_df(df, "disaggregated", "transfer_mean_ms")[keys + ["value"]].rename(
        columns={"value": "transfer_mean_ms"}
    )
    queue_wait_c = _metric_df(df, "coupled", "queue_wait_mean_ms")[keys + ["value"]].rename(
        columns={"value": "coupled_queue_wait_mean_ms"}
    )
    queue_wait_d = _metric_df(df, "disaggregated", "queue_wait_mean_ms")[keys + ["value"]].rename(
        columns={"value": "disagg_prefill_queue_wait_mean_ms"}
    )
    decode_q_d = _metric_df(df, "disaggregated", "decode_queue_mean_ms")[keys + ["value"]].rename(
        columns={"value": "disagg_decode_queue_mean_ms"}
    )
    ttft_c = _metric_df(df, "coupled", "ttft_mean_ms")[keys + ["value"]].rename(
        columns={"value": "coupled_ttft_mean_ms"}
    )
    ttft_d = _metric_df(df, "disaggregated", "ttft_mean_ms")[keys + ["value"]].rename(
        columns={"value": "disagg_ttft_mean_ms"}
    )
    tput_c = _metric_df(df, "coupled", "throughput_rps")[keys + ["value"]].rename(
        columns={"value": "coupled_throughput_rps"}
    )
    tput_d = _metric_df(df, "disaggregated", "throughput_rps")[keys + ["value"]].rename(
        columns={"value": "disagg_throughput_rps"}
    )
    comp_rate_c = _metric_df(df, "coupled", "completion_rate")[keys + ["value"]].rename(
        columns={"value": "coupled_completion_rate"}
    )
    comp_rate_d = _metric_df(df, "disaggregated", "completion_rate")[keys + ["value"]].rename(
        columns={"value": "disagg_completion_rate"}
    )

    merged = ttft.merge(tput, on=keys, how="inner")
    for extra in [
        transfer_pct,
        transfer_mean,
        queue_wait_c,
        queue_wait_d,
        decode_q_d,
        ttft_c,
        ttft_d,
        tput_c,
        tput_d,
        comp_rate_c,
        comp_rate_d,
    ]:
        merged = merged.merge(extra, on=keys, how="left")

    merged["bandwidth_gb_s"] = merged["hardware"].map(HW_BW)
    merged["hardware_label"] = merged["hardware"].map(HW_LABELS)
    merged["workload"] = merged.apply(
        lambda r: _workload_label(r["prompt_len"], r["output_len"]), axis=1
    )

    return merged


def plot_heatmaps(df: pd.DataFrame):
    comp = _comparison_table(df)

    for metric, title, fname_prefix, log_scale in [
        ("throughput_gain", "Throughput gain (disaggregated / coupled)", "throughput_gain", False),
        ("ttft_speedup", "TTFT speedup (coupled / disaggregated)", "ttft_speedup", True),
    ]:
        for model in MODEL_ORDER:
            for hw in HW_ORDER:
                sub = comp[(comp["model"] == model) & (comp["hardware"] == hw)].copy()
                if sub.empty:
                    continue

                row_pairs = sorted(
                    sub[["prompt_len", "output_len"]]
                    .drop_duplicates()
                    .itertuples(index=False, name=None)
                )
                row_order = [_workload_label(p, o) for p, o in row_pairs]
                col_order = sorted(sub["arrival_rate"].unique())

                pivot = (
                    sub.pivot(index="workload", columns="arrival_rate", values=metric)
                    .reindex(index=row_order, columns=col_order)
                )

                raw = pivot.values.astype(float)
                plot_vals = np.log10(np.maximum(raw, 1e-6)) if log_scale else raw

                fig, ax = plt.subplots(figsize=(7.6, 4.8))
                im = ax.imshow(plot_vals, aspect="auto", cmap="viridis")

                ax.set_xticks(range(len(col_order)))
                ax.set_xticklabels(col_order)
                ax.set_yticks(range(len(row_order)))
                ax.set_yticklabels(row_order)
                ax.set_xlabel("Arrival rate (req/s)")
                ax.set_ylabel("Workload")
                ax.set_title(f"{title}\n{model} • {HW_LABELS[hw]}")

                cbar = plt.colorbar(im, ax=ax)
                cbar.set_label("log10(x)" if log_scale else "x")

                for i in range(raw.shape[0]):
                    for j in range(raw.shape[1]):
                        val = raw[i, j]
                        txt = _fmt_x(val)
                        ax.text(
                            j, i, txt,
                            ha="center", va="center",
                            color="white" if (plot_vals[i, j] > np.nanmean(plot_vals)) else "black",
                            fontsize=7
                        )

                path = os.path.join(PLOTS_DIR, f"{fname_prefix}_heatmap_{model}_{hw}.png")
                _savefig(path)
                print(f"Saved {path}")


def plot_arrival_curves(df: pd.DataFrame):
    comp = _comparison_table(df)

    for metric, ylabel, filename, logy in [
        ("throughput_gain", "Mean throughput gain (x)", "throughput_gain_vs_arrival.png", False),
        ("ttft_speedup", "Mean TTFT speedup (x)", "ttft_speedup_vs_arrival.png", True),
    ]:
        grouped = (
            comp.groupby(["model", "hardware", "arrival_rate"], as_index=False)[metric]
            .mean()
        )

        fig, axes = plt.subplots(1, len(MODEL_ORDER), figsize=(16, 4.5), sharey=False)
        if len(MODEL_ORDER) == 1:
            axes = [axes]

        for ax, model in zip(axes, MODEL_ORDER):
            subm = grouped[grouped["model"] == model]
            for hw in HW_ORDER:
                sub = subm[subm["hardware"] == hw].sort_values("arrival_rate")
                if sub.empty:
                    continue
                ax.plot(
                    sub["arrival_rate"],
                    sub[metric],
                    marker=HW_MARKERS[hw],
                    linewidth=2,
                    label=HW_LABELS[hw],
                )

            ax.set_title(model)
            ax.set_xlabel("Arrival rate (req/s)")
            ax.set_ylabel(ylabel)
            ax.grid(True, alpha=0.25)
            if logy:
                ax.set_yscale("log")

        axes[-1].legend(loc="best", fontsize=8)
        path = os.path.join(PLOTS_DIR, filename)
        _savefig(path)
        print(f"Saved {path}")


def plot_transfer_overhead(df: pd.DataFrame):
    comp = _comparison_table(df)

    grouped = (
        comp.groupby(["model", "hardware", "bandwidth_gb_s"], as_index=False)[
            ["transfer_mean_ms", "transfer_pct_of_e2e"]
        ]
        .mean()
        .sort_values(["model", "bandwidth_gb_s"])
    )

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

    for model in MODEL_ORDER:
        sub = grouped[grouped["model"] == model].sort_values("bandwidth_gb_s")
        axes[0].plot(
            sub["bandwidth_gb_s"],
            sub["transfer_mean_ms"],
            marker="o",
            linewidth=2,
            color=MODEL_COLORS.get(model, None),
            label=model,
        )
        axes[1].plot(
            sub["bandwidth_gb_s"],
            sub["transfer_pct_of_e2e"],
            marker="o",
            linewidth=2,
            color=MODEL_COLORS.get(model, None),
            label=model,
        )

    axes[0].set_title("Mean KV transfer latency vs bandwidth")
    axes[0].set_xlabel("Interconnect bandwidth (GB/s)")
    axes[0].set_ylabel("Transfer mean (ms)")
    axes[0].grid(True, alpha=0.25)

    axes[1].set_title("Transfer overhead as % of E2E")
    axes[1].set_xlabel("Interconnect bandwidth (GB/s)")
    axes[1].set_ylabel("Transfer % of E2E")
    axes[1].grid(True, alpha=0.25)

    axes[1].legend(loc="best")
    path = os.path.join(PLOTS_DIR, "transfer_overhead_vs_bandwidth.png")
    _savefig(path)
    print(f"Saved {path}")


def plot_scatter_relationships(df: pd.DataFrame):
    comp = _comparison_table(df)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

    for model in MODEL_ORDER:
        subm = comp[comp["model"] == model]
        axes[0].scatter(
            subm["transfer_pct_of_e2e"],
            subm["throughput_gain"],
            s=36,
            alpha=0.7,
            color=MODEL_COLORS.get(model, None),
            label=model,
        )
        axes[1].scatter(
            subm["transfer_pct_of_e2e"],
            subm["ttft_speedup"],
            s=36,
            alpha=0.7,
            color=MODEL_COLORS.get(model, None),
            label=model,
        )

    axes[0].set_title("Transfer overhead vs throughput gain")
    axes[0].set_xlabel("Transfer % of E2E")
    axes[0].set_ylabel("Throughput gain (x)")
    axes[0].grid(True, alpha=0.25)

    axes[1].set_title("Transfer overhead vs TTFT speedup")
    axes[1].set_xlabel("Transfer % of E2E")
    axes[1].set_ylabel("TTFT speedup (x)")
    axes[1].set_yscale("log")
    axes[1].grid(True, alpha=0.25)

    axes[1].legend(loc="best")
    path = os.path.join(PLOTS_DIR, "transfer_relationships_scatter.png")
    _savefig(path)
    print(f"Saved {path}")


def plot_completion_rates(df: pd.DataFrame):
    metrics = _metric_df(df, "coupled", "completion_rate").rename(columns={"value": "completion_rate"})
    metrics["mode_name"] = "coupled"
    metrics2 = _metric_df(df, "disaggregated", "completion_rate").rename(columns={"value": "completion_rate"})
    metrics2["mode_name"] = "disaggregated"
    rates = pd.concat([metrics, metrics2], ignore_index=True)

    grouped = (
        rates.groupby(["model", "hardware", "mode_name", "arrival_rate"], as_index=False)["completion_rate"]
        .mean()
    )

    fig, axes = plt.subplots(1, len(MODEL_ORDER), figsize=(16, 4.5), sharey=True)
    if len(MODEL_ORDER) == 1:
        axes = [axes]

    for ax, model in zip(axes, MODEL_ORDER):
        subm = grouped[grouped["model"] == model]
        for hw in HW_ORDER:
            for mode_name, linestyle in [("coupled", "--"), ("disaggregated", "-")]:
                sub = subm[(subm["hardware"] == hw) & (subm["mode_name"] == mode_name)].sort_values("arrival_rate")
                if sub.empty:
                    continue
                ax.plot(
                    sub["arrival_rate"],
                    sub["completion_rate"],
                    marker=HW_MARKERS[hw],
                    linestyle=linestyle,
                    linewidth=1.8,
                    label=f"{HW_LABELS[hw]} ({mode_name})",
                )

        ax.set_title(model)
        ax.set_xlabel("Arrival rate (req/s)")
        ax.set_ylabel("Completion rate")
        ax.set_ylim(0, 1.05)
        ax.grid(True, alpha=0.25)

    handles, labels = axes[-1].get_legend_handles_labels()
    # deduplicate legend labels
    dedup = dict(zip(labels, handles))
    axes[-1].legend(dedup.values(), dedup.keys(), fontsize=7, loc="best")

    path = os.path.join(PLOTS_DIR, "completion_rate_vs_arrival.png")
    _savefig(path)
    print(f"Saved {path}")


def write_summary(df: pd.DataFrame):
    comp = _comparison_table(df)

    summary_lines = []
    summary_lines.append("=== Disaggregated Prefill/Decode Simulation Summary ===")
    summary_lines.append("")

    summary_lines.append(f"Total configurations: {len(comp)}")
    summary_lines.append(f"Mean throughput gain: {comp['throughput_gain'].mean():.2f}x")
    summary_lines.append(f"Median throughput gain: {comp['throughput_gain'].median():.2f}x")
    summary_lines.append(f"Max throughput gain: {comp['throughput_gain'].max():.2f}x")
    summary_lines.append("")
    summary_lines.append(f"Mean TTFT speedup: {comp['ttft_speedup'].mean():.2f}x")
    summary_lines.append(f"Median TTFT speedup: {comp['ttft_speedup'].median():.2f}x")
    summary_lines.append(f"Max TTFT speedup: {comp['ttft_speedup'].max():.2f}x")
    summary_lines.append("")
    summary_lines.append(f"Mean transfer overhead (% E2E): {comp['transfer_pct_of_e2e'].mean():.2f}%")
    summary_lines.append(f"Mean transfer latency: {comp['transfer_mean_ms'].mean():.2f} ms")
    summary_lines.append("")

    summary_lines.append("=== By model ===")
    by_model = (
        comp.groupby("model", as_index=False)[
            ["throughput_gain", "ttft_speedup", "transfer_pct_of_e2e", "transfer_mean_ms"]
        ]
        .mean()
    )
    for _, r in by_model.iterrows():
        summary_lines.append(
            f"{r['model']:>4} | "
            f"throughput_gain={r['throughput_gain']:.2f}x | "
            f"ttft_speedup={r['ttft_speedup']:.2f}x | "
            f"transfer_pct={r['transfer_pct_of_e2e']:.2f}% | "
            f"transfer_ms={r['transfer_mean_ms']:.2f}"
        )
    summary_lines.append("")

    summary_lines.append("=== By hardware ===")
    by_hw = (
        comp.groupby(["hardware", "hardware_label", "bandwidth_gb_s"], as_index=False)[
            ["throughput_gain", "ttft_speedup", "transfer_pct_of_e2e", "transfer_mean_ms"]
        ]
        .mean()
        .sort_values("bandwidth_gb_s")
    )
    for _, r in by_hw.iterrows():
        summary_lines.append(
            f"{r['hardware_label']:<12} ({int(r['bandwidth_gb_s'])} GB/s) | "
            f"throughput_gain={r['throughput_gain']:.2f}x | "
            f"ttft_speedup={r['ttft_speedup']:.2f}x | "
            f"transfer_pct={r['transfer_pct_of_e2e']:.2f}% | "
            f"transfer_ms={r['transfer_mean_ms']:.2f}"
        )
    summary_lines.append("")

    summary_lines.append("=== Practical thresholds ===")
    for thr in [1.1, 1.25, 2.0, 4.0, 8.0]:
        pct = 100.0 * (comp["throughput_gain"] >= thr).mean()
        summary_lines.append(f"Configs with throughput_gain >= {thr:.2f}x: {pct:.1f}%")
    summary_lines.append("")
    for thr in [1.1, 2.0, 5.0, 10.0, 100.0]:
        pct = 100.0 * (comp["ttft_speedup"] >= thr).mean()
        summary_lines.append(f"Configs with ttft_speedup >= {thr:.1f}x: {pct:.1f}%")
    summary_lines.append("")

    top_tput = comp.nlargest(10, "throughput_gain")[
        ["model", "hardware_label", "arrival_rate", "prompt_len", "output_len", "throughput_gain", "ttft_speedup"]
    ]
    summary_lines.append("=== Top 10 throughput gain configs ===")
    summary_lines.append(top_tput.to_string(index=False))
    summary_lines.append("")

    top_ttft = comp.nlargest(10, "ttft_speedup")[
        ["model", "hardware_label", "arrival_rate", "prompt_len", "output_len", "ttft_speedup", "throughput_gain"]
    ]
    summary_lines.append("=== Top 10 TTFT speedup configs ===")
    summary_lines.append(top_ttft.to_string(index=False))
    summary_lines.append("")

    # Heuristic narrative
    summary_lines.append("=== Findings ===")
    summary_lines.append(
        "- Throughput gain should asymptotically approach decode_parallelism when decode is the bottleneck."
    )
    summary_lines.append(
        "- Gains near 1x happen when the baseline is not yet saturated, especially at low arrival rate and short outputs."
    )
    summary_lines.append(
        "- TTFT speedup grows sharply once the coupled baseline enters heavy queueing, because prefill blocks decode on the same node."
    )
    summary_lines.append(
        "- Faster interconnects mainly reduce transfer cost; they matter most when prompt lengths are large and the model KV cache is bigger."
    )
    summary_lines.append(
        "- Long outputs amplify the value of disaggregation because decode occupies the baseline node for much longer."
    )

    summary_text = "\n".join(summary_lines)

    summary_path = os.path.join(RESULTS_DIR, "analysis_summary.txt")
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write(summary_text)
    print(f"Saved {summary_path}")

    comp_path = os.path.join(RESULTS_DIR, "comparison_table.csv")
    comp.to_csv(comp_path, index=False)
    print(f"Saved {comp_path}")

    top_tput_path = os.path.join(RESULTS_DIR, "top_throughput_gain.csv")
    top_tput.to_csv(top_tput_path, index=False)
    print(f"Saved {top_tput_path}")

    top_ttft_path = os.path.join(RESULTS_DIR, "top_ttft_speedup.csv")
    top_ttft.to_csv(top_ttft_path, index=False)
    print(f"Saved {top_ttft_path}")

    print()
    print(summary_text)


def run_analysis(df: pd.DataFrame):
    _ensure_dirs()

    # normalize dtypes just in case
    for col in ["arrival_rate", "prompt_len", "output_len", "value"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    print("Running analysis...")
    plot_heatmaps(df)
    plot_arrival_curves(df)
    plot_transfer_overhead(df)
    plot_scatter_relationships(df)
    plot_completion_rates(df)
    write_summary(df)
    print("Analysis complete.")
