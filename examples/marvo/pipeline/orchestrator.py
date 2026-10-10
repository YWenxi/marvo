"""The R-Zero orchestrator: the full co-training round loop, driven by one config.

Python port of v1's ``train_rzero.sh``. Each round r in 1..R:

    1. Challenger phase : train Challenger m steps; served Solver = prev Solver HF.
    2. Export Challenger: FSDP -> HF (vision-tower preserving).
    3. Collect MCQs     : serve Challenger HF + Solver HF; generate + difficulty-filter.
    4. Solver phase     : train Solver n steps on the round parquet (self-served rollout).
    5. Export Solver    : FSDP -> HF; seeds the next round's Challenger phase + filter.
    6. Eval             : score the new Solver on every configured benchmark.

Resume / checkpoint contract (same as v1): every step writes a sentinel under
``$CKPT_ROOT/state/`` when it finishes; re-running fast-forwards past finished
steps. Training phases keep no intermediate FSDP checkpoints, so resume is
per-step: an unfinished phase re-runs whole. ``run.prune_fsdp`` drops a phase's
FSDP dir once its HF export finishes; ``run.max_hf_keep`` caps retained
per-round HF checkpoints.
"""

from __future__ import annotations

import asyncio
import json
import logging
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from examples.marvo.config import (
    Config,
    PluginSpec,
    WorkerConfig,
    dump_resolved,
)
from examples.marvo.data.challenger_prep import PrepJob, run_prep
from examples.marvo.data.collect import CollectJob, collect
from examples.marvo.data.images import pick_image_path, read_jsonl
from examples.marvo.eval.benchmarks import load_benchmark
from examples.marvo.eval.runner import BenchJob, run_benchmark_async
from examples.marvo.models import detect_model, get_model
from examples.marvo.models.base import ModelPlugin
from examples.marvo.pipeline.eval_phase import EvalJob, run_eval
from examples.marvo.pipeline.phases import run_export_hf, run_training_phase
from examples.marvo.pipeline.serve import REPO_ROOT, ServedModel, cleanup_stale

logger = logging.getLogger("rz2.orchestrator")

SOLVER_PORT = 30001
CHALLENGER_PORT = 30002


def _num_gpus() -> int:
    out = subprocess.run(
        ["nvidia-smi", "-L"], capture_output=True, text=True, check=True,
    ).stdout
    return len([l for l in out.splitlines() if l.strip()])


def _gpu_seq(lo: int, hi: int) -> str:
    """Comma-separated GPU list [lo, hi] inclusive (hi may wrap downwards)."""
    if lo <= hi:
        return ",".join(str(i) for i in range(lo, hi + 1))
    return ",".join(str(i) for i in range(lo, hi - 1, -1))


class Orchestrator:
    def __init__(self, cfg: Config, config_path: str | Path):
        self.cfg = cfg
        self.config_path = Path(config_path)
        if not cfg.models.challenger.base_hf or not cfg.models.solver.base_hf:
            raise ValueError("models.challenger.base_hf and models.solver.base_hf are required")

        self.ckpt_root = Path(cfg.run.ckpt_root)
        self.hf_dir = self.ckpt_root / "hf"
        self.data_dir = self.ckpt_root / "data"
        self.state_dir = self.ckpt_root / "state"
        for d in (
            self.hf_dir / "challenger", self.hf_dir / "solver",
            self.data_dir / "solver", self.data_dir / "eval",
            self.data_dir / "metrics", self.data_dir / "probe",
            self.state_dir,
        ):
            d.mkdir(parents=True, exist_ok=True)

        if cfg.run.fresh:
            logger.info("run.fresh=1 -> clearing resume state %s", self.state_dir)
            shutil.rmtree(self.state_dir)
            self.state_dir.mkdir(parents=True, exist_ok=True)

        # Per-side model plugins: explicit config ref (name or dotted path)
        # wins; else auto-detect from the side's base HF config.json.
        self.challenger_plugin, self.challenger_ref = self._resolve_plugin(cfg.models.challenger)
        self.solver_plugin, self.solver_ref = self._resolve_plugin(cfg.models.solver)
        logger.info("challenger: %s (plugin=%s)", cfg.models.challenger.base_hf, self.challenger_plugin.name)
        logger.info("solver:     %s (plugin=%s)", cfg.models.solver.base_hf, self.solver_plugin.name)

        self.total_gpus = _num_gpus()
        self._check_resources()

    # --- plugin / config resolution -------------------------------------------
    @staticmethod
    def _resolve_plugin(side) -> tuple[ModelPlugin, str]:
        if side.plugin:
            return get_model(side.plugin), side.plugin
        plugin = detect_model(side.base_hf)
        return plugin, plugin.name

    def _serve_flags(self, side) -> dict:
        plugin = get_model(side.plugin) if side.plugin else detect_model(side.base_hf)
        return {**plugin.default_serve, **side.serve}

    def _check_resources(self) -> None:
        r = self.cfg.resources
        if r.solver_serve_gpus >= self.total_gpus:
            raise ValueError(
                f"resources.solver_serve_gpus={r.solver_serve_gpus} leaves no GPUs "
                f"for the Challenger (total={self.total_gpus})"
            )
        if r.collect_solver_gpus + r.collect_challenger_gpus > self.total_gpus:
            raise ValueError(
                f"collect GPU split {r.collect_solver_gpus}+{r.collect_challenger_gpus} "
                f"exceeds total={self.total_gpus}"
            )

    # --- resume sentinels --------------------------------------------------------
    def step_done(self, name: str) -> bool:
        return self.cfg.run.resume and (self.state_dir / f"{name}.done").is_file()

    def mark_done(self, name: str) -> None:
        (self.state_dir / f"{name}.done").touch()

    # --- checkpoint retention -----------------------------------------------------
    def prune_fsdp(self, save_dir: Path) -> None:
        if not self.cfg.run.prune_fsdp:
            return
        # Round dirs may be symlinks to a staging disk; rmtree() on a symlink
        # crashes, so resolve first and remove the link afterwards.
        target = save_dir.resolve() if save_dir.is_symlink() else save_dir
        if target.is_dir():
            logger.info("pruning FSDP ckpt %s", target)
            shutil.rmtree(target)
        if save_dir.is_symlink():
            save_dir.unlink()

    def _carryover_load(self, side: str, r: int, steps: int) -> tuple[str | None, int]:
        """Optimizer carryover across rounds (the frequent-alternation fix):
        if the previous round's FSDP dir survived (tracker present), resume
        from it — slime restores Adam/RNG state and start_rollout_id — and
        return the ABSOLUTE --num-rollout (loaded iter + this phase's steps).
        Otherwise cold-start from --hf-checkpoint as before."""
        prev = self.ckpt_root / side / f"round_{r - 1}"
        tracker = prev / "latest_checkpointed_iteration.txt"
        if r > 1 and tracker.is_file():
            done = int(tracker.read_text().strip())
            logger.info("[r%d] %s optimizer carryover: resume %s at rollout_id %d -> %d",
                        r, side, prev, done, done + steps)
            return str(prev), done + steps
        return None, steps

    def prune_hf_keep(self, side_hf_dir: Path) -> None:
        keep = self.cfg.run.max_hf_keep
        if not keep or not side_hf_dir.is_dir():
            return
        rounds = sorted(
            (d for d in side_hf_dir.glob("round_*") if d.is_dir()),
            key=lambda d: int(d.name.split("_", 1)[1]),
        )
        for d in rounds[:-keep]:
            logger.info("pruning HF ckpt %s (keep last %d)", d, keep)
            shutil.rmtree(d)

    # --- run snapshot -----------------------------------------------------------
    def write_run_snapshot(self) -> None:
        """Record an immutable snapshot (config copy + resolved dump + git state)."""
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        snap = self.ckpt_root / "snapshots" / ts
        snap.mkdir(parents=True, exist_ok=True)
        shutil.copy(self.config_path, snap / "config.yaml")
        (snap / "resolved_config.json").write_text(
            json.dumps(dump_resolved(self.cfg), indent=2)
        )

        def _git(*git_args) -> str:
            return subprocess.run(
                ["git", "-C", str(REPO_ROOT), *git_args],
                capture_output=True, text=True, check=False,
            ).stdout

        sha = (_git("rev-parse", "HEAD").strip() or "unknown")
        branch = (_git("rev-parse", "--abbrev-ref", "HEAD").strip() or "unknown")
        dirty = bool(_git("status", "--porcelain").strip())
        if dirty:
            (snap / "working_tree.diff").write_text(_git("diff", "HEAD"))
        (snap / "git_status.txt").write_text(_git("status", "--short"))

        manifest = {
            "timestamp_utc": ts,
            "config_yaml": str(self.config_path),
            "git_commit": sha,
            "git_branch": branch,
            "git_state": "dirty" if dirty else "clean",
            "gpus": self.total_gpus,
            "rounds": self.cfg.run.rounds,
            "challenger_plugin": self.challenger_plugin.name,
            "solver_plugin": self.solver_plugin.name,
            "challenger_agent": self.cfg.challenger.agent.name,
            "solver_agent": self.cfg.solver.agent.name,
            "challenger_reward": self.cfg.challenger.reward.name,
            "solver_reward": self.cfg.solver.reward.name,
        }
        (snap / "manifest.txt").write_text(
            "\n".join(f"{k}={v}" for k, v in manifest.items()) + "\n"
        )
        (self.ckpt_root / "snapshots" / "latest").unlink(missing_ok=True)
        (self.ckpt_root / "snapshots" / "latest").symlink_to(ts)
        logger.info("run snapshot -> %s (commit=%s %s)", snap, sha[:12], manifest["git_state"])

    # --- image pool / per-round slices -------------------------------------------
    def pool_size(self) -> int:
        seen = set()
        for rec in read_jsonl(self.cfg.data.images_jsonl):
            p = pick_image_path(rec, self.cfg.data.image_key or None)
            if p:
                seen.add(p)
        return len(seen)

    # --- worker configs -----------------------------------------------------------
    def _write_worker_config(self, side: str, round_tag: int) -> Path:
        if side == "challenger":
            c = self.cfg.challenger
            worker = WorkerConfig(
                model=self.challenger_ref,
                agent=c.agent,
                reward=c.reward,
                served_solver_api_url=f"http://127.0.0.1:{SOLVER_PORT}/v1",
                served_solver_model=self.solver_ref,
                served_solver_sampling=c.solver_sampling,
                reward_solver_mode=c.reward_solver_mode,
                reward_solver_primary_mode=c.reward_solver_primary_mode,
            )
        else:
            s = self.cfg.solver
            worker = WorkerConfig(
                model=self.solver_ref,
                agent=s.agent,
                reward=s.reward,
            )
        return worker.save(self.state_dir / f"worker_{side}_round_{round_tag}.json")

    # --- eval ---------------------------------------------------------------------
    def maybe_eval(self, round_tag: str, solver_hf: str) -> None:
        ev = self.cfg.eval
        if not ev.benchmarks:
            return
        if ev.backend == "harness":
            return self._maybe_eval_harness(round_tag, solver_hf)
        gpus = ev.serve_gpus or self.total_gpus
        for bench in ev.benchmarks:
            if not bench.questions:
                continue
            sentinel = f"eval_{bench.name}_round_{round_tag}"
            if self.step_done(sentinel):
                logger.info("[resume] eval %s (round=%s) already done -> skipping", bench.name, round_tag)
                continue
            logger.info("eval Solver %s (round=%s)", bench.name, round_tag)
            cleanup_stale()
            server = ServedModel(
                gpu_list=_gpu_seq(0, gpus - 1),
                model_path=solver_hf,
                port=SOLVER_PORT,
                serve_flags=self._serve_flags(self.cfg.models.solver),
                pid_file=f"/tmp/rz2_eval_solver.pid",
                log_file=self.ckpt_root / "logs" / f"eval_solver_{bench.name}_round_{round_tag}.log",
            )
            prev_scores = self._previous_scores(bench.name, round_tag)
            with server:
                agg = run_eval(EvalJob(
                    solver_model=self.solver_plugin,
                    api_url=server.api_url,
                    benchmark=bench,
                    out_dir=str(self.data_dir / "eval" / bench.name / f"round_{round_tag}"),
                    round_tag=round_tag,
                    n_samples=ev.n_samples,
                    temperature=ev.temperature,
                    repetition_penalty=ev.repetition_penalty,
                    max_tokens=ev.max_tokens,
                    max_tool_turns=ev.max_tool_turns,
                    modes=ev.modes,
                    num_workers=ev.num_workers,
                    summary_csv=str(self.data_dir / "eval" / f"summary_{bench.name}.csv"),
                    save_trace=ev.save_trace,
                    pyvision_strict=ev.strict_reference,
                ))
            self.mark_done(sentinel)
            self._report_eval_delta(bench.name, round_tag, agg["overall"], prev_scores)

    def _maybe_eval_harness(self, round_tag: str, solver_hf: str) -> None:
        """backend=harness: per-round evals through the standalone benchmark
        harness (eval/ BenchJob) so in-training numbers are byte-comparable
        with offline sweeps — same loaders, scorers, extraction, and protocol
        (incl. official_reference retry/denominator semantics). One server
        serves every pending benchmark."""
        ev = self.cfg.eval
        pending = [
            b for b in ev.benchmarks
            if not self.step_done(f"eval_{b.name}_round_{round_tag}")
        ]
        if not pending:
            return
        gpus = ev.serve_gpus or self.total_gpus
        modes = [m.strip() for m in ev.modes.split(",")]
        logger.info(
            "eval Solver %s (round=%s, harness backend, benches=%s)",
            solver_hf, round_tag, [b.name for b in pending],
        )
        cleanup_stale()
        server = ServedModel(
            gpu_list=_gpu_seq(0, gpus - 1),
            model_path=solver_hf,
            port=SOLVER_PORT,
            serve_flags=self._serve_flags(self.cfg.models.solver),
            pid_file="/tmp/rz2_eval_solver.pid",
            log_file=self.ckpt_root / "logs" / f"eval_solver_harness_round_{round_tag}.log",
        )
        with server:
            for bench in pending:
                benchmark = load_benchmark(bench.name)
                summary_csv = str(self.data_dir / "eval" / f"summary_{bench.name}.csv")
                aggregates = asyncio.run(run_benchmark_async(BenchJob(
                    solver_model=self.solver_plugin,
                    api_url=server.api_url,
                    benchmark=benchmark,
                    out_dir=str(self.data_dir / "eval" / f"round_{round_tag}"),
                    modes=modes,
                    n_samples=ev.n_samples,
                    temperature=ev.temperature,
                    top_p=ev.top_p,
                    top_k=ev.top_k,
                    min_p=ev.min_p,
                    repetition_penalty=ev.repetition_penalty,
                    max_tokens=ev.max_tokens,
                    max_tool_turns=ev.max_tool_turns,
                    max_workers=ev.num_workers,
                    pyvision_strict=ev.strict_reference or ev.official_reference,
                    official_reference=ev.official_reference,
                    max_episode_retries=ev.max_episode_retries,
                    max_images=ev.max_images,
                    summary_csv=summary_csv,
                    tag=f"round_{round_tag}",
                )))
                self.mark_done(f"eval_{bench.name}_round_{round_tag}")
                for mode, agg in aggregates.items():
                    o = agg["overall"]
                    excluded = agg.get("n_excluded_samples")
                    prev = self._previous_harness_score(summary_csv, bench.name, mode, round_tag)
                    delta = f" (Δ{o['accuracy'] - prev:+.4f})" if prev is not None else ""
                    print(
                        f"[eval:{bench.name}:{mode}] round={round_tag} "
                        f"acc={o['accuracy']:.4f}{delta} n={o['num_questions']} "
                        f"no_format={o['n_no_format']} err={o['n_error']}"
                        + (f" excluded={excluded}" if excluded else "")
                    )

    @staticmethod
    def _previous_harness_score(csv_path: str, bench: str, mode: str,
                                round_tag: str) -> float | None:
        """Most recent prior-round accuracy for (bench, mode) in the harness
        summary CSV (tag column carries round_<r>)."""
        path = Path(csv_path)
        if not path.is_file():
            return None
        try:
            df = pd.read_csv(path, dtype={"tag": str})
            prev = df[
                (df["benchmark"] == bench) & (df["mode"] == mode)
                & (df["tag"] != f"round_{round_tag}")
            ]
            if prev.empty:
                return None
            return float(prev.iloc[-1]["accuracy"])
        except Exception:  # noqa: BLE001 - a malformed CSV must not kill eval
            return None

    @staticmethod
    def _report_eval_delta(name: str, round_tag: str, overall: dict, prev: dict | None) -> None:
        def _fmt(key: str) -> str:
            cur = overall.get(key, 0.0)
            if prev and key in prev:
                return f"{cur:.4f} (Δ{cur - prev[key]:+.4f})"
            return f"{cur:.4f}"

        print(
            f"[eval:{name}] round={round_tag} "
            f"acc_tool={_fmt('acc_tool_at_n')} acc_direct={_fmt('acc_direct_at_n')} "
            f"acc_margin={_fmt('acc_margin_at_n')} "
            f"unc_tool={_fmt('uncertainty_tool_at_n')} unc_direct={_fmt('uncertainty_direct_at_n')}"
        )

    def _previous_scores(self, bench_name: str, round_tag: str) -> dict | None:
        csv_path = self.data_dir / "eval" / f"summary_{bench_name}.csv"
        if not csv_path.is_file():
            return None
        try:
            df = pd.read_csv(csv_path, dtype={"round": str})
            prev = df[df["round"] != str(round_tag)]
            if prev.empty:
                return None
            return prev.iloc[-1].to_dict()
        except Exception:
            return None

    # --- collect metrics summary -----------------------------------------------------
    def append_metrics_summary(self, round_tag: int, metrics_json: Path) -> None:
        if not metrics_json.is_file():
            return
        m = json.loads(metrics_json.read_text())
        agg = m.get("all_generated", {})
        header = ["round", "n_generated", "n_kept", "yield", "mean_pass_rate",
                  "mean_uncertainty", "mean_margin", "no_commit_rate"]
        row = [str(round_tag), str(m.get("n_generated", "")), str(m.get("n_kept", "")),
               f"{m.get('yield', 0.0):.4f}", f"{agg.get('mean_pass_rate', 0.0):.4f}",
               f"{agg.get('mean_uncertainty', 0.0):.4f}", f"{agg.get('mean_margin', 0.0):.4f}",
               f"{agg.get('no_commit_rate', 0.0):.4f}"]
        csv_path = self.data_dir / "metrics" / "summary.csv"
        kept = []
        if csv_path.exists():
            lines = [l for l in csv_path.read_text().splitlines() if l.strip()]
            if lines and lines[0].split(",") == header:
                lines = lines[1:]
            kept = [l for l in lines if l.split(",", 1)[0] != str(round_tag)]
        kept.append(",".join(row))
        csv_path.write_text(",".join(header) + "\n" + "\n".join(kept) + "\n")

    # --- the round loop ------------------------------------------------------------
    def run(self) -> None:
        cfg = self.cfg
        pool = self.pool_size()
        needed = cfg.challenger.training.rollout_batch_size * cfg.challenger.training.steps
        per_round = cfg.data.images_per_round or needed
        distinct = min(per_round, pool)
        logger.info(
            "challenger pool=%d; round needs %d prompts; slice=%d distinct=%d "
            "(seed=%d, cyclic across rounds)",
            pool, needed, per_round, distinct, cfg.data.shuffle_seed,
        )

        self.write_run_snapshot()

        solver_hf_prev = cfg.models.solver.base_hf
        challenger_hf_prev = cfg.models.challenger.base_hf

        # Baseline: eval the untrained Solver before round 1 (GPUs are free here).
        self.maybe_eval("0", solver_hf_prev)

        for r in range(1, cfg.run.rounds + 1):
            logger.info("==================== ROUND %d / %d ====================", r, cfg.run.rounds)
            chal_save = self.ckpt_root / "challenger" / f"round_{r}"
            solv_save = self.ckpt_root / "solver" / f"round_{r}"
            chal_hf_out = self.hf_dir / "challenger" / f"round_{r}"
            solv_hf_out = self.hf_dir / "solver" / f"round_{r}"
            round_parquet = self.data_dir / "solver" / f"round_{r}.parquet"
            chal_save.mkdir(parents=True, exist_ok=True)
            solv_save.mkdir(parents=True, exist_ok=True)

            # --- 0. This round's Challenger parquet (cyclic disjoint slice) ------
            variant = cfg.challenger.agent.params.get("variant", "tool_zoom_in_free")
            chal_parquet = self.data_dir / f"challenger_{variant}_round_{r}.parquet"
            offset = ((r - 1) * distinct) % pool
            if self.step_done(f"r{r}_chal_parquet"):
                logger.info("[r%d] [resume] reusing Challenger slice %s", r, chal_parquet)
            else:
                logger.info("[r%d] building Challenger slice (offset=%d, %d imgs, cyclic)", r, offset, distinct)
                run_prep(PrepJob(
                    input=cfg.data.images_jsonl,
                    output=str(chal_parquet),
                    model=self.challenger_ref,
                    agent=cfg.challenger.agent.name,
                    agent_params=cfg.challenger.agent.params,
                    image_root=cfg.data.image_root,
                    image_key=cfg.data.image_key,
                    max_image_edge=cfg.data.max_image_edge,
                    proposer=self._build_proposer(),
                    filt=self._build_filter(),
                    sample_k=cfg.data.sample_k,
                    sample_seed=cfg.data.sample_seed,
                    keep_duplicates=cfg.data.keep_duplicates,
                    limit=distinct,
                    offset=offset,
                    cycle=True,
                    shuffle_seed=cfg.data.shuffle_seed,
                    num_workers=cfg.data.prep_workers,
                ))
                self.mark_done(f"r{r}_chal_parquet")

            # The collection pass proposes/filters MCQs on exactly the images this
            # round's Challenger trained on.
            round_images = self.data_dir / "solver" / f"round_{r}_images.jsonl"
            if not round_images.is_file():
                n = 0
                df = pd.read_parquet(chal_parquet)
                with round_images.open("w") as f:
                    for md in df["metadata"]:
                        ip = (md or {}).get("image_path")
                        if ip:
                            f.write(json.dumps({"image_path": ip}) + "\n")
                            n += 1
                logger.info("[r%d] round image list -> %s (%d images)", r, round_images, n)

            # --- 1. Challenger phase ------------------------------------------------
            if self.step_done(f"r{r}_chal_train"):
                logger.info("[r%d] [resume] Challenger phase already done -> %s", r, chal_save)
            else:
                logger.info("[r%d] Challenger phase (m=%d), served Solver=%s",
                            r, cfg.challenger.training.steps, solver_hf_prev)
                worker_cfg = self._write_worker_config("challenger", r)
                solver_gpus = _gpu_seq(self.total_gpus - 1, self.total_gpus - cfg.resources.solver_serve_gpus)
                challenger_gpus = _gpu_seq(0, self.total_gpus - cfg.resources.solver_serve_gpus - 1)
                cleanup_stale()
                server = ServedModel(
                    gpu_list=solver_gpus,
                    model_path=solver_hf_prev,
                    port=SOLVER_PORT,
                    serve_flags=self._serve_flags(cfg.models.solver),
                    pid_file="/tmp/rz2_solver.pid",
                    log_file=self.ckpt_root / "logs" / f"solver_serve_round_{r}.log",
                )
                server.launch()
                try:
                    server.wait_ready()
                    chal_load, chal_num_rollout = self._carryover_load(
                        "challenger", r, cfg.challenger.training.steps)
                    run_training_phase(
                        name=f"r{r}-challenger",
                        hf_checkpoint=challenger_hf_prev,
                        save_dir=str(chal_save),
                        steps=cfg.challenger.training.steps,
                        prompt_data=str(chal_parquet),
                        training=cfg.challenger.training,
                        gpu_list=challenger_gpus,
                        rz2_config=str(worker_cfg),
                        wandb_project=cfg.run.wandb_project,
                        wandb_group=f"{self._wandb_prefix()}-challenger",
                        clean=False,
                        load_dir=chal_load,
                        num_rollout=chal_num_rollout,
                    )
                finally:
                    server.stop()
                self.mark_done(f"r{r}_chal_train")

            # --- 2. Export Challenger HF ---------------------------------------------
            if self.step_done(f"r{r}_chal_hf"):
                logger.info("[r%d] [resume] Challenger HF already exported -> %s", r, chal_hf_out)
            else:
                logger.info("[r%d] exporting Challenger HF -> %s", r, chal_hf_out)
                run_export_hf(str(chal_save), str(chal_hf_out), cfg.models.challenger.base_hf)
                self.mark_done(f"r{r}_chal_hf")
            challenger_hf_prev = str(chal_hf_out)
            # Deferred prune: keep this round's FSDP dir for next round's
            # optimizer carryover; drop the PREVIOUS round's (already consumed).
            self.prune_fsdp(self.ckpt_root / "challenger" / f"round_{r - 1}")
            self.prune_hf_keep(self.hf_dir / "challenger")

            # --- 3. Collect + difficulty-filter MCQs ----------------------------------
            round_metrics = self.data_dir / "metrics" / f"round_{r}.json"
            round_probe = self.data_dir / "probe" / f"round_{r}.jsonl"
            if self.step_done(f"r{r}_collect"):
                logger.info("[r%d] [resume] MCQ collection already done -> %s", r, round_parquet)
            else:
                logger.info("[r%d] collecting MCQs -> %s", r, round_parquet)
                cleanup_stale()
                solv_server = ServedModel(
                    gpu_list=_gpu_seq(0, cfg.resources.collect_solver_gpus - 1),
                    model_path=solver_hf_prev,
                    port=SOLVER_PORT,
                    serve_flags={**self._serve_flags(cfg.models.solver),
                                 "fleet": cfg.resources.collect_solver_fleet,
                                 "tp-size": cfg.resources.collect_solver_tp},
                    pid_file="/tmp/rz2_collect_solver.pid",
                    log_file=self.ckpt_root / "logs" / f"collect_solver_round_{r}.log",
                )
                chal_server = ServedModel(
                    gpu_list=_gpu_seq(self.total_gpus - 1, self.total_gpus - cfg.resources.collect_challenger_gpus),
                    model_path=challenger_hf_prev,
                    port=CHALLENGER_PORT,
                    serve_flags={**self._serve_flags(cfg.models.challenger),
                                 "fleet": cfg.resources.collect_challenger_fleet,
                                 "tp-size": cfg.resources.collect_challenger_tp},
                    pid_file="/tmp/rz2_collect_challenger.pid",
                    log_file=self.ckpt_root / "logs" / f"collect_challenger_round_{r}.log",
                )
                solv_server.launch()
                chal_server.launch()
                try:
                    solv_server.wait_ready()
                    chal_server.wait_ready()
                    collect(CollectJob(
                        images_jsonl=str(round_images),
                        output=str(round_parquet),
                        challenger_model=self.challenger_plugin,
                        solver_model=self.solver_plugin,
                        agent=cfg.challenger.agent.name,
                        agent_params=cfg.challenger.agent.params,
                        challenger_api_url=f"http://127.0.0.1:{CHALLENGER_PORT}/v1",
                        solver_api_url=f"http://127.0.0.1:{SOLVER_PORT}/v1",
                        image_root=cfg.data.image_root,
                        image_key=cfg.data.image_key,
                        max_image_edge=cfg.data.max_image_edge,
                        proposer_spec=cfg.data.proposer,
                        filter_spec=cfg.data.filter,
                        sample_k=cfg.data.sample_k,
                        sample_seed=cfg.data.sample_seed,
                        challenger_max_turns=cfg.challenger.agent.params.get("max_turns", 5),
                        challenger_temperature=cfg.collection.challenger_sampling.temperature,
                        challenger_max_tokens=cfg.collection.challenger_sampling.max_tokens,
                        challenger_repetition_penalty=cfg.collection.challenger_sampling.repetition_penalty,
                        filter_k=cfg.collection.filter_k,
                        difficulty_low=cfg.collection.difficulty_low,
                        difficulty_high=cfg.collection.difficulty_high,
                        filter_kind=cfg.collection.filter_kind,
                        margin_delta=cfg.collection.margin_delta,
                        margin_min_tool_pass=cfg.collection.margin_min_tool_pass,
                        label_source=cfg.collection.label_source,
                        solver_temperature=cfg.collection.solver_sampling.temperature,
                        solver_repetition_penalty=cfg.collection.solver_sampling.repetition_penalty,
                        solver_max_tokens=cfg.collection.solver_sampling.max_tokens,
                        solver_max_tool_turns=cfg.collection.solver_sampling.max_tool_turns,
                        solver_concurrency=cfg.collection.solver_sampling.concurrency,
                        mcqs_per_image=cfg.collection.mcqs_per_image,
                        concurrency=cfg.collection.concurrency,
                        max_mcqs=cfg.collection.max_mcqs,
                        min_output_rows=cfg.collection.min_output_rows,
                        solver_train_mode=cfg.solver.train_mode,
                        solver_train_direct_ratio=cfg.solver.direct_ratio,
                        # The challenger agent's strict_reference is the
                        # canonical knob for the whole collection wire format
                        # (challenger loop + filter solves + baked row prompts).
                        pyvision_strict=cfg.challenger.agent.params.get(
                            "strict_reference", False,
                        ),
                        # Official tier: filter solves follow the solver agent's
                        # flag (the SOLVER is the policy whose protocol must
                        # match); challenger authoring follows its own agent's
                        # flag (the official hybrid: official wire, code budget
                        # kept, 30s sandbox).
                        pyvision_official=cfg.solver.agent.params.get(
                            "official_reference", False,
                        ),
                        solver_max_images=cfg.collection.solver_sampling.max_images,
                        challenger_official=cfg.challenger.agent.params.get(
                            "official_reference", False,
                        ),
                        # Filter in the mode the reward treats as primary, so
                        # the kept-MCQ curriculum signal matches the reward.
                        solver_filter_mode=cfg.challenger.reward_solver_primary_mode,
                        metrics_output=str(round_metrics),
                        probe_output=str(round_probe) if cfg.collection.probe_count > 0 else "",
                        probe_images_jsonl=cfg.data.images_jsonl,
                        probe_limit=cfg.collection.probe_count,
                    ))
                finally:
                    chal_server.stop()
                    solv_server.stop()
                self.append_metrics_summary(r, round_metrics)
                self.mark_done(f"r{r}_collect")

            # --- 4. Solver phase ------------------------------------------------------
            if self.step_done(f"r{r}_solv_train"):
                logger.info("[r%d] [resume] Solver phase already done -> %s", r, solv_save)
            else:
                logger.info("[r%d] Solver phase (n=%d) on %s", r, cfg.solver.training.steps, round_parquet)
                worker_cfg = self._write_worker_config("solver", r)
                solv_load, solv_num_rollout = self._carryover_load(
                    "solver", r, cfg.solver.training.steps)
                run_training_phase(
                    name=f"r{r}-solver",
                    hf_checkpoint=solver_hf_prev,
                    save_dir=str(solv_save),
                    steps=cfg.solver.training.steps,
                    prompt_data=str(round_parquet),
                    training=cfg.solver.training,
                    gpu_list=_gpu_seq(0, self.total_gpus - 1),
                    rz2_config=str(worker_cfg),
                    wandb_project=cfg.run.wandb_project,
                    wandb_group=f"{self._wandb_prefix()}-solver",
                    clean=True,
                    load_dir=solv_load,
                    num_rollout=solv_num_rollout,
                )
                self.mark_done(f"r{r}_solv_train")

            # --- 5. Export Solver HF ---------------------------------------------------
            if self.step_done(f"r{r}_solv_hf"):
                logger.info("[r%d] [resume] Solver HF already exported -> %s", r, solv_hf_out)
            else:
                logger.info("[r%d] exporting Solver HF -> %s", r, solv_hf_out)
                run_export_hf(str(solv_save), str(solv_hf_out), cfg.models.solver.base_hf)
                self.mark_done(f"r{r}_solv_hf")
            solver_hf_prev = str(solv_hf_out)
            # Deferred prune: keep this round's FSDP dir for next round's
            # optimizer carryover; drop the PREVIOUS round's (already consumed).
            self.prune_fsdp(self.ckpt_root / "solver" / f"round_{r - 1}")
            self.prune_hf_keep(self.hf_dir / "solver")

            # --- 6. Eval the new Solver (GPUs free after the blocking phase) -----------
            # eval.interval gates per-round evals; the final round always evals.
            if r % cfg.eval.interval == 0 or r == cfg.run.rounds:
                self.maybe_eval(str(r), solver_hf_prev)

            logger.info("[r%d] done. Challenger=%s  Solver=%s", r, challenger_hf_prev, solver_hf_prev)

        logger.info("complete. Final Challenger=%s  Final Solver=%s", challenger_hf_prev, solver_hf_prev)

    # --- small builders ------------------------------------------------------------
    def _build_proposer(self):
        from examples.marvo.data.images import get_proposer

        spec = dict(self.cfg.data.proposer)
        return get_proposer(spec.pop("name"), **spec)

    def _build_filter(self):
        from examples.marvo.data.images import get_filter

        spec = dict(self.cfg.data.filter)
        return get_filter(spec.pop("name"), **spec)

    def _wandb_prefix(self) -> str:
        return (self.cfg.run.wandb_group_prefix or f"rzero-{self.cfg.run.name}").lower()


__all__ = ["Orchestrator"]
