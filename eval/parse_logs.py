"""
Parse video-ai-service log output and compute summary statistics.

Usage:
    python parse_logs.py <logfile>

The log file should contain lines copied from Rancher or kubectl logs.
Only lines containing pipeline metrics (FPS: ...) are parsed.
Health check and other lines are ignored.

Output: mean and P95 for each metric, printed as a table ready to copy into Excel.
"""

import re
import sys


METRIC_PATTERN = re.compile(
    r"FPS:\s*([\d.]+)"
    r".*?PipeWait:\s*([\d.]+)ms"
    r".*?Queue:\s*([\d.]+)ms"
    r".*?Inference:\s*([\d.]+)ms"
    r".*?Parse:\s*([\d.]+)ms"
    r".*?Encode:\s*([\d.]+)ms"
    r".*?Broadcast:\s*([\d.]+)ms"
    r".*?Total:\s*([\d.]+)ms"
    r".*?Dropped:\s*\d+/\d+\s*\(([\d.]+)%\)"
)


def percentile(values, p):
    if not values:
        return 0.0
    sorted_vals = sorted(values)
    idx = (p / 100) * (len(sorted_vals) - 1)
    lo, hi = int(idx), min(int(idx) + 1, len(sorted_vals) - 1)
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (idx - lo)


def mean(values):
    return sum(values) / len(values) if values else 0.0


def stdev(values):
    if len(values) < 2:
        return 0.0
    m = mean(values)
    return (sum((x - m) ** 2 for x in values) / (len(values) - 1)) ** 0.5


def parse_log(filepath):
    metrics = {
        "fps":        [],
        "pipe_wait":  [],
        "queue":      [],
        "inference":  [],
        "parse":      [],
        "encode":     [],
        "broadcast":  [],
        "total":      [],
        "drop_pct":   [],
    }

    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if "FPS:" not in line:
                continue
            m = METRIC_PATTERN.search(line)
            if not m:
                continue
            fps, pipe_wait, queue, inference, parse, encode, broadcast, total, drop = m.groups()
            metrics["fps"].append(float(fps))
            metrics["pipe_wait"].append(float(pipe_wait))
            metrics["queue"].append(float(queue))
            metrics["inference"].append(float(inference))
            metrics["parse"].append(float(parse))
            metrics["encode"].append(float(encode))
            metrics["broadcast"].append(float(broadcast))
            metrics["total"].append(float(total))
            metrics["drop_pct"].append(float(drop))

    return metrics


def print_summary(metrics):
    n = len(metrics["fps"])
    if n == 0:
        print("No metric lines found. Check that the log file contains FPS: lines.")
        return

    # Compute G2A = PipeWait + Queue per sample
    g2a = [pw + q for pw, q in zip(metrics["pipe_wait"], metrics["queue"])]

    # ----------------------------------------------------------------
    # Human-readable full breakdown
    # ----------------------------------------------------------------
    print(f"\nParsed {n} metric lines\n")
    print(f"{'Metric':<20} {'Mean':>10} {'StdDev':>10} {'P95':>10} {'Min':>10} {'Max':>10}")
    print("-" * 65)

    all_rows = [
        ("FPS",           "fps",        ""),
        ("G2A (ms)",      None,         "ms"),
        ("PipeWait (ms)", "pipe_wait",  "ms"),
        ("Queue (ms)",    "queue",      "ms"),
        ("Inference (ms)","inference",  "ms"),
        ("Parse (ms)",    "parse",      "ms"),
        ("Encode (ms)",   "encode",     "ms"),
        ("Broadcast (ms)","broadcast",  "ms"),
        ("Total (ms)",    "total",      "ms"),
        ("Drop %",        "drop_pct",   "%"),
    ]

    for label, key, unit in all_rows:
        vals = g2a if key is None else metrics[key]
        print(
            f"{label:<20} "
            f"{mean(vals):>9.2f} "
            f"{stdev(vals):>9.2f} "
            f"{percentile(vals, 95):>9.2f} "
            f"{min(vals):>9.2f} "
            f"{max(vals):>9.2f}"
        )

    # ----------------------------------------------------------------
    # Excel paste — main sheet columns (matches thesis table structure)
    # Columns: G2A mean, G2A P95, Total mean, Total P95,
    #          Inference mean, Inference P95, FPS mean, Drop % mean
    # Fill in manually: Exp ID, Run#, Network, Deployment, Model,
    #                   G2G (manual), mAP@0.5 (evaluate_accuracy.py)
    # ----------------------------------------------------------------
    print()
    print("=" * 65)
    print("EXCEL PASTE — main sheet (fill Exp ID / Run / Network / Deployment / Model / G2G / mAP manually)")
    print("=" * 65)
    print("G2A mean\tG2A P95\tTotal mean\tTotal P95\tInference mean\tInference P95\tFPS mean\tDrop % mean")
    print(
        f"{mean(g2a):.2f}\t"
        f"{percentile(g2a, 95):.2f}\t"
        f"{mean(metrics['total']):.2f}\t"
        f"{percentile(metrics['total'], 95):.2f}\t"
        f"{mean(metrics['inference']):.2f}\t"
        f"{percentile(metrics['inference'], 95):.2f}\t"
        f"{mean(metrics['fps']):.2f}\t"
        f"{mean(metrics['drop_pct']):.2f}"
    )

    # ----------------------------------------------------------------
    # Excel paste — detail sheet (full breakdown for appendix)
    # ----------------------------------------------------------------
    print()
    print("=" * 65)
    print("EXCEL PASTE — detail sheet")
    print("=" * 65)
    print("Metric\tMean\tStdDev\tP95\tMin\tMax")
    for label, key, unit in all_rows:
        vals = g2a if key is None else metrics[key]
        print(
            f"{label}\t"
            f"{mean(vals):.2f}\t"
            f"{stdev(vals):.2f}\t"
            f"{percentile(vals, 95):.2f}\t"
            f"{min(vals):.2f}\t"
            f"{max(vals):.2f}"
        )


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python parse_logs.py <logfile>")
        sys.exit(1)

    metrics = parse_log(sys.argv[1])
    print_summary(metrics)
