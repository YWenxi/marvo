"""Phase runners: slime training jobs (via ray) and HF export.

Python port of v1's ``train_challenger_phase.sh`` / ``train_solver.sh`` /
``export_hf.sh``. Every slime flag is built from ``TrainingConfig`` — nothing
is hardcoded here anymore. Each phase is a blocking ``ray job submit``, so
GPUs free before conversion / the next server launch.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
from pathlib import Path

from examples.marvo.config import TrainingConfig
from examples.marvo.pipeline.serve import REPO_ROOT, cleanup_stale

logger = logging.getLogger(__name__)

_TRAIN_AGENT = REPO_ROOT / "examples" / "marvo" / "entrypoints" / "train_agent.py"
_TRAIN_AGENT_ASYNC = REPO_ROOT / "examples" / "marvo" / "entrypoints" / "train_agent_async.py"
_DISPATCH = "examples.marvo.agents.dispatch"


def build_slime_args(
    *,
    hf_checkpoint: str,
    save_dir: str,
    steps: int,
    prompt_data: str,
    t: TrainingConfig,
    num_gpus: int,
    rz2_config: str,
    load_dir: str | None = None,
    num_rollout: int | None = None,
    rollout_gpus: int | None = None,
) -> list[str]:
    """The full slime CLI for one training phase, from the config alone.

    ``load_dir``/``num_rollout`` implement optimizer carryover across rounds:
    when ``load_dir`` points at the previous round's FSDP checkpoint (tracker
    present), slime resumes Adam/RNG state and its start_rollout_id, so
    ``num_rollout`` must be the ABSOLUTE end (loaded iteration + this phase's
    steps). Default ``None``/``None`` = legacy behavior: fresh optimizer,
    ``--load`` == ``--save`` == save_dir, ids 0..steps-1.

    ``rollout_gpus`` (async_train phases): drop --colocate and give the
    rollout engines their own GPU count (train_async.py asserts colocate off;
    the engines stay resident and generate rollout N+1 during train N).
    """
    args = [
        # Checkpoint: fresh --save dir => start_rollout_id=0; one save at the end.
        "--hf-checkpoint", hf_checkpoint,
        "--load", load_dir or save_dir,
        "--save", save_dir,
        "--save-interval", str(steps),
        # Rollout / data.
        "--prompt-data", prompt_data,
        "--input-key", "messages",
        "--metadata-key", "metadata",
        "--multimodal-keys", '{"image": "images"}',
        "--apply-chat-template",
        "--rollout-shuffle",
        "--num-rollout", str(num_rollout if num_rollout is not None else steps),
        "--rollout-batch-size", str(t.rollout_batch_size),
        "--n-samples-per-prompt", str(t.n_samples_per_prompt),
        "--rollout-max-response-len", str(t.max_response_len),
        "--rollout-temperature", str(t.temperature),
        "--global-batch-size", str(t.resolved_global_batch()),
        # GRPO / PPO.
        "--advantage-estimator", t.advantage_estimator,
        "--kl-loss-coef", str(t.kl_loss_coef),
        "--kl-loss-type", t.kl_loss_type,
        "--kl-coef", str(t.kl_coef),
        "--entropy-coef", str(t.entropy_coef),
        "--eps-clip", str(t.eps_clip),
        "--eps-clip-high", str(t.eps_clip_high),
        # Optimizer.
        "--optimizer", t.optimizer,
        "--lr", str(t.lr),
        "--lr-decay-style", t.lr_decay_style,
        "--weight-decay", str(t.weight_decay),
        "--adam-beta1", str(t.adam_beta1),
        "--adam-beta2", str(t.adam_beta2),
        # Rollout engine / sglang.
        "--rollout-num-gpus-per-engine", str(t.rollout_num_gpus_per_engine),
        "--sglang-mem-fraction-static", str(t.sglang_mem_fraction),
        "--router-balance-abs-threshold", str(t.router_balance_abs_threshold),
        # FSDP.
        "--train-backend", "fsdp",
        "--update-weight-buffer-size", str(t.update_weight_buffer_size),
        "--sglang-attention-backend", t.sglang_attention_backend,
        "--attn-implementation", t.attn_implementation,
        # Misc.
        "--actor-num-nodes", "1",
        "--actor-num-gpus-per-node", str(num_gpus),
        # --colocate appended conditionally below (train_async asserts it off)
        # v2 wiring: one entrypoint, dispatch constructs the configured plugins.
        "--rz2-config", rz2_config,
        "--custom-generate-function-path", f"{_DISPATCH}.generate",
        "--custom-rm-path", f"{_DISPATCH}.custom_rm",
        "--custom-rollout-log-function-path", f"{_DISPATCH}.log_rollout_metrics",
    ]
    if rollout_gpus is None:
        args.append("--colocate")
    else:
        # Async: engines on their own GPUs, resident during training.
        args += ["--rollout-num-gpus", str(rollout_gpus)]
    if t.max_tokens_per_gpu:
        args += ["--use-dynamic-batch-size", "--max-tokens-per-gpu",
                 str(t.max_tokens_per_gpu)]
    if t.gradient_checkpointing:
        args.append("--gradient-checkpointing")
    if t.logprob_chunk_size:
        args += ["--logprob-chunk-size", str(t.logprob_chunk_size)]
    if t.sample_token_cap:
        # Whale-row guard; the cap value travels via RZ2_SAMPLE_TOKEN_CAP in
        # the ray runtime env (see run_training_phase).
        args += ["--rollout-sample-filter-path",
                 "examples.marvo.agents.whale_filter.filter_oversize_samples"]
    return args


def run_training_phase(
    *,
    name: str,
    hf_checkpoint: str,
    save_dir: str,
    steps: int,
    prompt_data: str,
    training: TrainingConfig,
    gpu_list: str,
    rz2_config: str,
    wandb_project: str = "",
    wandb_group: str = "",
    clean: bool = True,
    load_dir: str | None = None,
    num_rollout: int | None = None,
) -> None:
    """Run one slime training phase (blocking) on ``gpu_list``.

    Starts a ray head restricted to the phase's GPUs, submits the job, and
    always stops ray afterwards so the GPUs free for conversion / the next
    server. ``clean=True`` first kills stale ray/sglang state; pass
    ``clean=False`` when the caller has already cleaned and launched a server
    this phase depends on (e.g. the Challenger phase's served Solver).
    ``load_dir``/``num_rollout``: optimizer carryover — resume the previous
    round's FSDP checkpoint; see build_slime_args.
    """
    num_gpus = len(gpu_list.split(","))
    # Async phases split the GPUs: half FSDP training ranks, half resident
    # rollout engines (measured 2026-09-02: 4+4 runs 7.96 min/step at 512
    # seqs vs ~15 min projected sync-colocate on 8).
    actor_gpus = num_gpus // 2 if training.async_train else num_gpus
    rollout_gpus = num_gpus - actor_gpus if training.async_train else None
    entrypoint = _TRAIN_AGENT_ASYNC if training.async_train else _TRAIN_AGENT
    logger.info(
        "%s: training %d steps on GPUs [%s]%s; ckpt=%s data=%s%s",
        name, steps, gpu_list,
        f" async(4+4-style split: {actor_gpus} train + {rollout_gpus} rollout)"
        if training.async_train else "",
        hf_checkpoint, prompt_data,
        f" carryover={load_dir} num_rollout={num_rollout}" if load_dir else "",
    )
    if clean:
        cleanup_stale()

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = gpu_list
    env["PYTHONBUFFERED"] = "16"
    env.setdefault("MASTER_ADDR", "127.0.0.1")

    subprocess.run(
        [
            "ray", "start", "--head",
            "--node-ip-address", env["MASTER_ADDR"],
            "--port", "6380",
            "--num-gpus", str(num_gpus),
            "--disable-usage-stats",
        ],
        env=env, check=True,
    )

    env_vars = {
        "PYTHONPATH": str(REPO_ROOT),
        "CUDA_DEVICE_MAX_CONNECTIONS": "1",
        "SGLANG_VLM_CACHE_SIZE_MB": str(training.vlm_cache_size_mb),
    }
    if training.sample_token_cap:
        env_vars["RZ2_SAMPLE_TOKEN_CAP"] = str(training.sample_token_cap)
    if training.async_train:
        # Async phases have NO colocate memory saver (engines are
        # disaggregated), so expandable_segments is safe — and needed: the
        # r4-solver OOM (2026-09-11) died on a 446 MiB all-gather with
        # 8.74 GiB reserved-but-fragmented. COLOCATE phases must NOT set this
        # (torch_memory_saver hard-refuses it — r2-challenger crash).
        env_vars["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    runtime_env = json.dumps({"env_vars": env_vars})

    slime_args = build_slime_args(
        hf_checkpoint=hf_checkpoint,
        save_dir=save_dir,
        steps=steps,
        prompt_data=prompt_data,
        t=training,
        num_gpus=actor_gpus,
        rz2_config=rz2_config,
        load_dir=load_dir,
        num_rollout=num_rollout,
        rollout_gpus=rollout_gpus,
    )
    if os.environ.get("WANDB_API_KEY") and wandb_project:
        slime_args += [
            "--use-wandb",
            "--wandb-project", wandb_project,
            "--wandb-group", wandb_group or name,
            "--wandb-key", os.environ["WANDB_API_KEY"],
        ]

    try:
        subprocess.run(
            [
                "ray", "job", "submit", "--address=http://127.0.0.1:8265",
                f"--runtime-env-json={runtime_env}",
                "--", "python3", str(entrypoint), *slime_args,
            ],
            env=env, check=True,
        )
        # `ray job submit` can exit 0 WITHOUT the job finishing when the
        # raylet/GCS flaps mid-job (observed 2026-08-13: raylet died at step
        # 4/20, CLI exited 0, orchestrator stamped the phase-done sentinel and
        # crashed on export). A completed training always leaves a checkpoint
        # tracker; if it's absent the job died silently — raise so the caller
        # crashes instead of marking the phase done, and the retry wrapper
        # redoes the training.
        tracker = Path(save_dir) / "latest_checkpointed_iteration.txt"
        if not tracker.is_file():
            raise RuntimeError(
                f"{name}: ray job exited but no checkpoint tracker at {tracker}"
                " — job died silently; NOT marking phase done"
            )
    finally:
        logger.info("%s: training done; stopping ray", name)
        subprocess.run(
            ["ray", "stop", "--force"],
            env=env, check=False,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )


def run_export_hf(save_dir: str, output_dir: str, origin_hf: str) -> None:
    """Convert the latest FSDP checkpoint under ``save_dir`` to a servable HF dir.

    Runs the converter in a subprocess so its torch/CUDA memory is fully
    released before the next phase.
    """
    tracker = Path(save_dir) / "latest_checkpointed_iteration.txt"
    if not tracker.is_file():
        raise FileNotFoundError(f"export: no checkpoint tracker at {tracker}")
    iteration = int(tracker.read_text().strip())
    iter_dir = Path(save_dir) / f"iter_{iteration:07d}"
    if not iter_dir.is_dir():
        raise FileNotFoundError(f"export: missing checkpoint dir {iter_dir}")

    logger.info("export: converting %s -> %s (origin=%s)", iter_dir, output_dir, origin_hf)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT)
    subprocess.run(
        [
            sys.executable, "-m", "examples.marvo.pipeline.convert",
            "--input-dir", str(iter_dir),
            "--output-dir", output_dir,
            "--origin-hf-dir", origin_hf,
            "-f",
        ],
        env=env, check=True,
    )
    logger.info("export: done -> %s", output_dir)


__all__ = ["build_slime_args", "run_training_phase", "run_export_hf"]
