#!/usr/bin/env python3
"""Summarize a benchmark result directory with SHORT (<=32k) vs. LONG (>32k) SLO breakdown."""

from __future__ import annotations

import json
import sys
from pathlib import Path

TTFT_SLO_MS = 5000.0
TPOT_SLO_MS = 1000.0 / 30.0
SHORT_TOKEN_LIMIT = 32768
EXCLUDED_FILES = {
    "deployment.json",
    "deployment_snapshot.json",
    "workload_stats.json",
    "summary.json",
    "metrics_before.json",
    "metrics_after.json",
}


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = (pct / 100.0) * (len(ordered) - 1)
    lo = int(rank)
    hi = min(lo + 1, len(ordered) - 1)
    frac = rank - lo
    return ordered[lo] + frac * (ordered[hi] - ordered[lo])


def find_result_json(run_dir: Path) -> Path:
    if run_dir.is_file():
        return run_dir
    direct = run_dir / "benchmark.json"
    if direct.is_file():
        return direct
    candidates = [
        p
        for p in run_dir.glob("*.json")
        if p.name not in EXCLUDED_FILES and not p.name.startswith("pod_")
    ]
    if not candidates:
        raise FileNotFoundError(f"No benchmark result JSON found in {run_dir}")
    return max(candidates, key=lambda p: p.stat().st_size)


def summarize(target: str) -> None:
    path = Path(target)
    res_path = find_result_json(path)
    data = json.loads(res_path.read_text(encoding="utf-8"))

    agg_keys = (
        "completed",
        "failed",
        "duration",
        "request_throughput",
        "output_throughput",
        "total_token_throughput",
        "request_goodput",
        "mean_ttft_ms",
        "median_ttft_ms",
        "p95_ttft_ms",
        "p99_ttft_ms",
        "mean_tpot_ms",
        "median_tpot_ms",
        "p95_tpot_ms",
        "p99_tpot_ms",
        "mean_itl_ms",
        "median_itl_ms",
        "p95_itl_ms",
        "p99_itl_ms",
        "mean_e2el_ms",
        "median_e2el_ms",
        "p95_e2el_ms",
        "p99_e2el_ms",
    )
    print(f"=== {res_path.parent.name} ({res_path.name}) ===")
    for key in agg_keys:
        if key in data:
            val = data[key]
            print(f"  {key}: {val:.2f}" if isinstance(val, float) else f"  {key}: {val}")

    input_lens = data.get("input_lens", [])
    output_lens = data.get("output_lens", [])
    ttfts = data.get("ttfts", [])
    itls = data.get("itls", [])
    errors = data.get("errors", [])
    n = len(input_lens)
    if n == 0:
        return

    buckets: dict[str, dict[str, object]] = {
        "SHORT<=32k": {"n": 0, "ttft_ok": 0, "tpot_ok": 0, "good": 0, "failed": 0, "ttft": [], "tpot": []},
        "LONG>32k": {"n": 0, "ttft_ok": 0, "tpot_ok": 0, "good": 0, "failed": 0, "ttft": [], "tpot": []},
    }
    ttft_pass_all = 0
    tpot_pass_all = 0
    good_all = 0

    for i in range(n):
        il = input_lens[i]
        ol = output_lens[i]
        err = errors[i] if i < len(errors) else ""
        bucket = buckets["SHORT<=32k" if il <= SHORT_TOKEN_LIMIT else "LONG>32k"]
        bucket["n"] = int(bucket["n"]) + 1
        if err:
            bucket["failed"] = int(bucket["failed"]) + 1
            continue
        ttft_ms = ttfts[i] * 1000.0
        itl_list = itls[i] if i < len(itls) else []
        tpot_ms = (sum(itl_list) * 1000.0) / (ol - 1) if ol > 1 and itl_list else 0.0
        t_ok = ttft_ms <= TTFT_SLO_MS
        p_ok = tpot_ms <= TPOT_SLO_MS
        ttft_vals = bucket["ttft"]
        tpot_vals = bucket["tpot"]
        assert isinstance(ttft_vals, list) and isinstance(tpot_vals, list)
        ttft_vals.append(ttft_ms)
        tpot_vals.append(tpot_ms)
        if t_ok:
            bucket["ttft_ok"] = int(bucket["ttft_ok"]) + 1
            ttft_pass_all += 1
        if p_ok:
            bucket["tpot_ok"] = int(bucket["tpot_ok"]) + 1
            tpot_pass_all += 1
        if t_ok and p_ok:
            bucket["good"] = int(bucket["good"]) + 1
            good_all += 1

    print(
        f"  OVERALL (n={n}): goodput={100 * good_all / n:.1f}% ({good_all}/{n}), "
        f"ttft_pass={100 * ttft_pass_all / n:.1f}%, tpot_pass={100 * tpot_pass_all / n:.1f}%"
    )
    for name, b in buckets.items():
        count = int(b["n"])
        if count == 0:
            continue
        ttft_vals = b["ttft"]
        tpot_vals = b["tpot"]
        assert isinstance(ttft_vals, list) and isinstance(tpot_vals, list)
        mean_ttft = sum(ttft_vals) / len(ttft_vals) if ttft_vals else 0.0
        print(
            f"  {name} (n={count}, failed={b['failed']}): "
            f"goodput={100 * int(b['good']) / count:.1f}% ({b['good']}/{count}), "
            f"ttft_pass={100 * int(b['ttft_ok']) / count:.1f}%, "
            f"tpot_pass={100 * int(b['tpot_ok']) / count:.1f}%, "
            f"ttft_med={percentile(ttft_vals, 50):.0f}ms, ttft_mean={mean_ttft:.0f}ms, "
            f"ttft_p95={percentile(ttft_vals, 95):.0f}ms, "
            f"tpot_med={percentile(tpot_vals, 50):.2f}ms, tpot_p95={percentile(tpot_vals, 95):.2f}ms"
        )


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print("Usage: summarize_run.py <result-dir-or-json> [...]", file=sys.stderr)
        return 1
    for arg in argv[1:]:
        summarize(arg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
