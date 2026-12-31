#!/usr/bin/env python3
"""Query MLflow runs, inspect details/metrics, and transfer artifacts.

Run inside the benchmark client container:
    docker run --rm --user "$(id -u):$(id -g)" -v "$PWD:/work" \
      --entrypoint python vllm-benchmark:0.36.0 \
      /work/scripts/mlflow_status.py list --xp-prefix E
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import mlflow
from mlflow.tracking import MlflowClient

DEFAULT_TRACKING_URI = "http://localhost:5000"
DEFAULT_EXPERIMENT = "vllm-benchmark"
KEY_METRICS = (
    "completed",
    "failed",
    "goodput_attainment_pct",
    "request_goodput",
    "request_throughput",
    "mean_ttft_ms",
    "median_ttft_ms",
    "p95_ttft_ms",
    "mean_tpot_ms",
    "median_tpot_ms",
    "p95_tpot_ms",
    "mean_itl_ms",
    "median_itl_ms",
    "p95_itl_ms",
    "p99_itl_ms",
    "output_throughput",
    "total_token_throughput",
)


def _client(tracking_uri: str) -> MlflowClient:
    mlflow.set_tracking_uri(tracking_uri)
    return MlflowClient(tracking_uri=tracking_uri)


def _resolve_run_id(client: MlflowClient, exp_id: str, prefix: str) -> str:
    if len(prefix) == 32:
        return prefix
    runs = client.search_runs(
        experiment_ids=[exp_id],
        max_results=200,
        order_by=["attributes.start_time DESC"],
    )
    matches = [r.info.run_id for r in runs if r.info.run_id.startswith(prefix)]
    if not matches:
        sys.exit(f"No run found matching prefix '{prefix}' in experiment {exp_id}")
    if len(matches) > 1:
        sys.exit(f"Ambiguous prefix '{prefix}': matches {matches}")
    return matches[0]


def cmd_list(args: argparse.Namespace) -> None:
    mlflow.set_tracking_uri(args.tracking_uri)
    exp = mlflow.get_experiment_by_name(args.experiment)
    if exp is None:
        sys.exit(f"Experiment '{args.experiment}' not found")

    clauses = []
    if args.study:
        clauses.append(f"tags.study = '{args.study}'")
    if args.xp:
        clauses.append(f"tags.xp = '{args.xp}'")
    if args.stage:
        clauses.append(f"tags.stage = '{args.stage}'")
    if args.run_type:
        clauses.append(f"tags.run_type = '{args.run_type}'")
    if args.hardware:
        clauses.append(f"tags.hardware = '{args.hardware}'")
    filter_string = " AND ".join(clauses)

    runs = mlflow.search_runs(
        experiment_ids=[exp.experiment_id],
        filter_string=filter_string,
        order_by=["start_time DESC"],
        max_results=args.limit,
    )
    if runs.empty:
        print("No matching runs.")
        return

    for _, r in runs.iterrows():
        xp = str(r.get("tags.xp") or "")
        if args.xp_prefix and not xp.startswith(args.xp_prefix):
            continue
        rid = r["run_id"][:8]
        ts = str(r["start_time"])[:19]
        status = r["status"]
        run_type = r.get("tags.run_type") or "-"
        name = r.get("tags.mlflow.runName") or "-"
        gp = r.get("metrics.goodput_attainment_pct")
        gp_str = f"{gp:.1f}%" if gp == gp and gp is not None else "-"
        print(f"{ts}  {status:8s}  {rid}  type={run_type:9s}  xp={xp or '-':10s}  gp={gp_str:6s}  {name}")


def cmd_show(args: argparse.Namespace) -> None:
    client = _client(args.tracking_uri)
    exp = mlflow.get_experiment_by_name(args.experiment)
    if exp is None:
        sys.exit(f"Experiment '{args.experiment}' not found")
    run_id = _resolve_run_id(client, exp.experiment_id, args.run_id)
    run = client.get_run(run_id)

    print(f"Run:    {run.info.run_id}")
    print(f"Name:   {run.info.run_name}")
    print(f"Status: {run.info.status}")
    tags = {k: v for k, v in sorted(run.data.tags.items()) if not k.startswith("mlflow.") or k == "mlflow.note.content"}
    print("Tags:")
    for k, v in tags.items():
        print(f"  {k}: {v}")

    print("Metrics:")
    keys = [k for k in KEY_METRICS if k in run.data.metrics] if not args.all_metrics else sorted(run.data.metrics)
    for k in keys:
        print(f"  {k}: {run.data.metrics[k]:.4f}")

    if args.params:
        print("Params:")
        for k, v in sorted(run.data.params.items()):
            print(f"  {k}: {v}")

    arts = [a.path for a in client.list_artifacts(run_id)]
    print(f"Artifacts: {arts}")


def cmd_download(args: argparse.Namespace) -> None:
    client = _client(args.tracking_uri)
    exp = mlflow.get_experiment_by_name(args.experiment)
    if exp is None:
        sys.exit(f"Experiment '{args.experiment}' not found")
    run_id = _resolve_run_id(client, exp.experiment_id, args.run_id)
    local_path = client.download_artifacts(run_id, args.artifact, dst_path=args.out)
    print(local_path)
    if args.print_file and Path(local_path).is_file():
        print(Path(local_path).read_text())


def cmd_upload(args: argparse.Namespace) -> None:
    client = _client(args.tracking_uri)
    exp = mlflow.get_experiment_by_name(args.experiment)
    if exp is None:
        sys.exit(f"Experiment '{args.experiment}' not found")
    run_id = _resolve_run_id(client, exp.experiment_id, args.run_id)
    if not Path(args.file).is_file():
        sys.exit(f"File not found: {args.file}")
    client.log_artifact(run_id, args.file, artifact_path=args.artifact_path)
    print(f"Uploaded {args.file} -> {run_id[:8]}:{args.artifact_path or ''}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="MLflow helper for vllm-benchmark")
    p.add_argument(
        "--tracking-uri",
        default=os.environ.get("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI),
        help="MLflow tracking URI",
    )
    p.add_argument(
        "--experiment",
        default=os.environ.get("MLFLOW_EXPERIMENT_NAME", DEFAULT_EXPERIMENT),
        help="MLflow experiment name",
    )
    sub = p.add_subparsers(dest="command", required=True)

    ls = sub.add_parser("list", help="List recent runs with optional filters")
    ls.add_argument("--study", default="qwen3-6-goodput")
    ls.add_argument("--xp", help="Exact tags.xp match")
    ls.add_argument("--xp-prefix", help="Prefix match on tags.xp (e.g. E)")
    ls.add_argument("--stage", help="Exact tags.stage match (micro|prod)")
    ls.add_argument("--run-type", help="Exact tags.run_type match (benchmark|smoke|invalid)")
    ls.add_argument("--hardware", help="Exact tags.hardware match")
    ls.add_argument("--limit", type=int, default=30)
    ls.set_defaults(func=cmd_list)

    sh = sub.add_parser("show", help="Show tags, metrics, artifacts (and optional params) for a run")
    sh.add_argument("run_id", help="Full run ID or unique prefix")
    sh.add_argument("--all-metrics", action="store_true")
    sh.add_argument("--params", action="store_true")
    sh.set_defaults(func=cmd_show)

    dl = sub.add_parser("download", help="Download an artifact from a run")
    dl.add_argument("run_id", help="Full run ID or unique prefix")
    dl.add_argument("artifact", help="Artifact path relative to run root")
    dl.add_argument("--out", default=None, help="Destination directory")
    dl.add_argument("--print", dest="print_file", action="store_true", help="Print file contents")
    dl.set_defaults(func=cmd_download)

    up = sub.add_parser("upload", help="Upload a local file as an artifact to a run")
    up.add_argument("run_id", help="Full run ID or unique prefix")
    up.add_argument("file", help="Local file path")
    up.add_argument("--artifact-path", default="pd-evidence", help="Remote artifact subpath")
    up.set_defaults(func=cmd_upload)

    return p


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
