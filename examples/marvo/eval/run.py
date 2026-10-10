"""Benchmark one model on several datasets from one YAML config.

    PYTHONPATH=/root/slime-rzero python3 -m examples.marvo.eval.run \
        examples/marvo/configs/eval/pyvision_image_7b_sft.yaml \
        [--limit N] [--benchmarks a,b] [--modes pyvision,direct] [--direct-url URL]

Serves the model with ``pipeline.serve.ServedModel`` (fleet mode supported via
``model.fleet``), runs each configured benchmark through
``eval.runner.run_benchmark``, and prints a summary table with the PyVision
paper reference scores where available. ``--direct-url`` skips serving and
hits an already-running OpenAI-compatible server.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from pathlib import Path

from examples.marvo.eval.benchmarks import load_benchmark
from examples.marvo.eval.config import EvalRunConfig, load_eval_config
from examples.marvo.eval.runner import (
    BenchJob, run_benchmarks_async,
)
from examples.marvo.models import detect_model, get_model
from examples.marvo.pipeline.serve import ServedModel, cleanup_stale

logger = logging.getLogger(__name__)


def _print_report(cfg: EvalRunConfig, results: dict[str, dict[str, dict]]) -> None:
    print("\n=== benchmark summary ===")
    print(f"model: {cfg.model.path}  (tag: {cfg.tag or '-'})")
    modes = cfg.sampling.modes
    header = f"{'benchmark':<14}" + "".join(f"{m:>12}" for m in modes) + f"{'paper':>8}"
    print(header)
    print("-" * len(header))
    for spec in cfg.benchmarks:
        per_mode = results.get(spec.name, {})
        cells = []
        ref = None
        for m in modes:
            agg = per_mode.get(m)
            cells.append(f"{agg['overall']['accuracy'] * 100:>11.2f}" if agg else f"{'-':>12}")
        # reference comes from the loaded benchmark; stash via results key
        ref = per_mode.get("__reference__")
        print(f"{spec.name:<14}" + "".join(cells)
              + (f"{ref:>8.2f}" if isinstance(ref, float) else f"{'':>8}"))


def run_all(cfg: EvalRunConfig, api_url: str, plugin) -> dict[str, dict[str, dict]]:
    summary_csv = str(Path(cfg.out_dir) / "summary.csv")
    jobs: list[BenchJob] = []
    for spec in cfg.benchmarks:
        bench = load_benchmark(
            spec.name, limit=spec.limit, shuffle_seed=spec.shuffle_seed, **spec.loader
        )
        sampling = cfg.sampling.merged(spec.sampling)
        jobs.append(BenchJob(
            solver_model=plugin,
            api_url=api_url,
            benchmark=bench,
            out_dir=cfg.out_dir,
            modes=sampling.modes,
            n_samples=sampling.n_samples,
            temperature=sampling.temperature,
            top_p=sampling.top_p,
            top_k=sampling.top_k,
            min_p=sampling.min_p,
            repetition_penalty=sampling.repetition_penalty,
            max_tokens=sampling.max_tokens,
            max_tool_turns=sampling.max_tool_turns,
            max_workers=sampling.max_workers,
            pyvision_strict=sampling.strict_reference,
            official_reference=sampling.official_reference,
            max_episode_retries=sampling.max_episode_retries,
            max_images=sampling.max_images,
            sandbox_timeout=sampling.sandbox_timeout,
            summary_csv=summary_csv,
            tag=cfg.tag,
        ))
    # Flattened: all benches share one worker pool so a bench's long-tail
    # stragglers overlap the next bench's bulk (no per-bench server idle).
    aggregates_by_bench = asyncio.run(run_benchmarks_async(jobs))
    results: dict[str, dict[str, dict]] = {}
    for spec, job in zip(cfg.benchmarks, jobs):
        aggregates = aggregates_by_bench[job.benchmark.name]
        aggregates["__reference__"] = job.benchmark.reference
        results[spec.name] = aggregates
    return results


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", help="Path to the eval-run YAML config.")
    parser.add_argument("--limit", type=int, default=None,
                        help="Override every benchmark's limit (smoke runs).")
    parser.add_argument("--benchmarks", default=None,
                        help="Comma-separated subset of the configured benchmarks.")
    parser.add_argument("--modes", default=None,
                        help="Comma-separated override of sampling.modes.")
    parser.add_argument("--direct-url", default=None,
                        help="Skip serving; use this OpenAI-compatible base URL.")
    parser.add_argument("--log-level", default="INFO",
                        choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(name)s: %(message)s",
        stream=sys.stdout,
    )
    # httpx logs every served request at INFO — thousands of lines per bench.
    for noisy in ("httpx", "httpcore"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    cfg = load_eval_config(args.config)
    if args.limit is not None:
        for spec in cfg.benchmarks:
            spec.limit = args.limit
    if args.benchmarks:
        keep = set(args.benchmarks.split(","))
        cfg.benchmarks = [s for s in cfg.benchmarks if s.name in keep]
    if args.modes:
        cfg.sampling.modes = args.modes.split(",")
    plugin = get_model(cfg.model.plugin) if cfg.model.plugin else detect_model(cfg.model.path)

    if args.direct_url:
        results = run_all(cfg, args.direct_url, plugin)
        _print_report(cfg, results)
        return

    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cleanup_stale(ports=(cfg.model.port,))
    serve_flags = {**plugin.default_serve, **cfg.model.serve, "fleet": cfg.model.fleet}
    server = ServedModel(
        gpu_list=cfg.model.gpus,
        model_path=cfg.model.path,
        port=cfg.model.port,
        serve_flags=serve_flags,
        pid_file="/tmp/rz2_bench_eval.pid",
        log_file=out / "serve.log",
    )
    with server:
        results = run_all(cfg, server.api_url, plugin)
    _print_report(cfg, results)


if __name__ == "__main__":
    main()
