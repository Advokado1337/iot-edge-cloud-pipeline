"""
Parse video-ai-service log output and compute summary statistics.

Usage:
    python parse_logs.py <logfile>

The log file should contain lines copied from Rancher or kubectl logs,
trimmed to the steady-state window only (remove warmup lines first).
Only lines containing pipeline metrics (FPS: ...) are parsed.

Drop % is computed from deltas between consecutive cumulative counters,
giving true steady-state frame loss over the trimmed window only.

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
    r".*?Dropped:\s*(\d+)/(\d+)\s*\(([\d.]+)%\)"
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
        "fps":            [],
        "pipe_wait":      [],
        "queue":          [],
        "inference":      [],
        "parse":          [],
        "encode":         [],
        "broadcast":      [],
        "total":          [],
        # Raw cumulative counters — used to compute interval-based drop %
        "dropped_cum":    [],
        "frames_read_cum":[],
    }

    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if "FPS:" not in line:
                continue
            m = METRIC_PATTERN.search(line)
            if not m:
                continue
            fps, pipe_wait, queue, inference, parse, encode, broadcast, total, \
                dropped_cum, frames_read_cum, _pct = m.groups()
            metrics["fps"].append(float(fps))
            metrics["pipe_wait"].append(float(pipe_wait))
            metrics["queue"].append(float(queue))
            metrics["inference"].append(float(inference))
            metrics["parse"].append(float(parse))
            metrics["encode"].append(float(encode))
            metrics["broadcast"].append(float(broadcast))
            metrics["total"].append(float(total))
            metrics["dropped_cum"].append(int(dropped_cum))
            metrics["frames_read_cum"].append(int(frames_read_cum))

    return metrics


def compute_interval_drop_pct(dropped_cum, frames_read_cum):
    """
    Compute per-interval drop % from consecutive cumulative counters.
    First line is skipped (no previous line to diff against).
    Overall window drop % = sum(delta_dropped) / sum(delta_read).
    """
    if len(dropped_cum) < 2:
        return [], 0.0

    interval_pcts = []
    total_delta_dropped = 0
    total_delta_read    = 0

    for i in range(1, len(dropped_cum)):
        delta_dropped = dropped_cum[i]    - dropped_cum[i - 1]
        delta_read    = frames_read_cum[i] - frames_read_cum[i - 1]

        if delta_read > 0:
            interval_pcts.append((delta_dropped / delta_read) * 100)
            total_delta_dropped += delta_dropped
            total_delta_read    += delta_read

    window_drop_pct = (total_delta_dropped / total_delta_read * 100) if total_delta_read > 0 else 0.0
    return interval_pcts, window_drop_pct


def print_summary(metrics):
    n = len(metrics["fps"])
    if n == 0:
        print("No metric lines found. Check that the log file contains FPS: lines.")
        return

    # Internal wait = PipeWait + Queue per sample
    # PipeWait in steady state ≈ source frame interval, so the sum is dominated
    # by source pacing. Queue alone is the cleaner local-backlog indicator and
    # is what the main Excel sheet reports.
    internal_wait = [pw + q for pw, q in zip(metrics["pipe_wait"], metrics["queue"])]

    # Interval-based drop % (steady-state only)
    interval_drop_pcts, window_drop_pct = compute_interval_drop_pct(
        metrics["dropped_cum"], metrics["frames_read_cum"]
    )

    queue_vals = metrics["queue"]

    # ----------------------------------------------------------------
    # Human-readable full breakdown
    # ----------------------------------------------------------------
    print(f"\nParsed {n} metric lines\n")
    print(f"{'Metric':<20} {'Mean':>10} {'StdDev':>10} {'P95':>10} {'Min':>10} {'Max':>10}")
    print("-" * 65)

    all_rows = [
        ("FPS",                       "fps",       None,               ""),
        ("Internal wait (ms)",        None,        internal_wait,      "ms"),
        ("PipeWait (ms)",             "pipe_wait", None,               "ms"),
        ("Queue (ms)",                "queue",     None,               "ms"),
        ("Inference (ms)",            "inference", None,               "ms"),
        ("Parse (ms)",                "parse",     None,               "ms"),
        ("Encode (ms)",               "encode",    None,               "ms"),
        ("Broadcast (ms)",            "broadcast", None,               "ms"),
        ("Service processing (ms)",   "total",     None,               "ms"),
        ("Drop % (intv)",             None,        interval_drop_pcts, "%"),
    ]

    def get_vals(label, key, override):
        if override is not None and key is None:
            return override
        if key == "fps":
            return metrics["fps"]
        return metrics[key]

    for label, key, override, unit in all_rows:
        vals = override if (override is not None and key is None) else metrics.get(key, [])
        if not vals:
            continue
        print(
            f"{label:<20} "
            f"{mean(vals):>9.2f} "
            f"{stdev(vals):>9.2f} "
            f"{percentile(vals, 95):>9.2f} "
            f"{min(vals):>9.2f} "
            f"{max(vals):>9.2f}"
        )

    print(f"\nWindow drop % (sum deltas): {window_drop_pct:.2f}%  ← use this for Excel main sheet")

    # ----------------------------------------------------------------
    # Excel paste — main sheet
    # ----------------------------------------------------------------
    print()
    print("=" * 65)
    print("EXCEL PASTE — main sheet (fill Exp ID / Run / Network / Deployment / Model / G2G / mAP manually)")
    print("=" * 65)
    print("Queue mean\tQueue P95\tService processing mean\tService processing P95\tInference mean\tInference P95\tFPS mean\tDrop % mean\tDrop % stdev")
    print(
        f"{mean(queue_vals):.2f}\t"
        f"{percentile(queue_vals, 95):.2f}\t"
        f"{mean(metrics['total']):.2f}\t"
        f"{percentile(metrics['total'], 95):.2f}\t"
        f"{mean(metrics['inference']):.2f}\t"
        f"{percentile(metrics['inference'], 95):.2f}\t"
        f"{mean(metrics['fps']):.2f}\t"
        f"{window_drop_pct:.2f}\t"
        f"{stdev(interval_drop_pcts):.2f}"
    )

    # ----------------------------------------------------------------
    # Excel paste — detail sheet
    # ----------------------------------------------------------------
    print()
    print("=" * 65)
    print("EXCEL PASTE — detail sheet")
    print("=" * 65)
    print("Metric\tMean\tStdDev\tP95\tMin\tMax")

    detail_rows = [
        ("FPS",                       metrics["fps"]),
        ("Internal wait (ms)",        internal_wait),
        ("PipeWait (ms)",             metrics["pipe_wait"]),
        ("Queue (ms)",                metrics["queue"]),
        ("Inference (ms)",            metrics["inference"]),
        ("Parse (ms)",                metrics["parse"]),
        ("Encode (ms)",               metrics["encode"]),
        ("Broadcast (ms)",            metrics["broadcast"]),
        ("Service processing (ms)",   metrics["total"]),
        ("Drop % (intv)",             interval_drop_pcts),
    ]

    for label, vals in detail_rows:
        if not vals:
            continue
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
