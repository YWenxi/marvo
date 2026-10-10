"""Custom CLI arguments for the Challenger-RL backbone.

Wired into slime via ``parse_args(add_custom_arguments=add_custom_arguments)``
in ``train_challenger.py``. See ``slime/utils/arguments.py:35`` for the
extension mechanism.
"""

from __future__ import annotations

import argparse


def add_custom_arguments(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    grp = parser.add_argument_group("challenger_rl")

    # Model families. The policy's (Challenger's) family is auto-detected from
    # --hf-checkpoint's config.json when unset; the served Solver may be a
    # DIFFERENT family, so it gets its own flag.
    grp.add_argument(
        "--model-family",
        type=str,
        default=None,
        choices=["qwen3_vl", "qwen2_5_vl"],
        help="VLM family of the trained policy (Challenger). Default: auto-detect "
        "from --hf-checkpoint config.json model_type.",
    )
    grp.add_argument(
        "--solver-model-family",
        type=str,
        default="qwen3_vl",
        choices=["qwen3_vl", "qwen2_5_vl"],
        help="VLM family of the model served at --solver-api-url (bbox convention, "
        "crop resize, tool system prompt of the reward Solver).",
    )

    # Solver server connection
    grp.add_argument(
        "--solver-api-url",
        type=str,
        default="http://127.0.0.1:30001/v1",
        help="OpenAI-compatible base URL for the standalone Solver sglang server.",
    )
    grp.add_argument("--solver-api-key", type=str, default="EMPTY")
    grp.add_argument(
        "--solver-model-name",
        type=str,
        default=None,
        help="Model id served by --solver-api-url; auto-detected via /v1/models when omitted.",
    )

    # Solver sampling
    grp.add_argument(
        "--solver-mode",
        choices=["tool", "direct", "both"],
        default=None,
        help=(
            "Which Solver(s) to run. 'both' runs the tool and direct solvers. "
            "When unset, falls back to --solver-primary-mode. The *_margin reward "
            "types always run both regardless of this flag."
        ),
    )
    grp.add_argument(
        "--solver-primary-mode",
        choices=["tool", "direct"],
        default="tool",
        help=(
            "Fallback single mode when --solver-mode is unset, and the mode whose "
            "value is used as the reward for `acc`/`uncertainty` when both solvers "
            "run. *_margin always uses both."
        ),
    )
    grp.add_argument("--solver-n-samples", type=int, default=8)
    grp.add_argument(
        "--solver-n-tool",
        type=int,
        default=None,
        help="Tool-mode solves per MCQ. Falls back to --solver-n-samples when unset.",
    )
    grp.add_argument(
        "--solver-n-direct",
        type=int,
        default=None,
        help="Direct-mode solves per MCQ. Falls back to --solver-n-samples when unset.",
    )
    grp.add_argument("--solver-temperature", type=float, default=1.0)
    grp.add_argument("--solver-repetition-penalty", type=float, default=1.05)
    grp.add_argument("--solver-max-tokens", type=int, default=10240)
    grp.add_argument("--solver-max-tool-turns", type=int, default=10)
    grp.add_argument(
        "--solver-concurrency",
        type=int,
        default=32,
        help="Max in-flight solver requests per (mode, sample) — bounded asyncio semaphore.",
    )

    # Reward shaping
    grp.add_argument(
        "--reward-type",
        choices=[
            "acc", "acc_margin", "uncertainty", "uncertainty_margin",
            "log_acc_margin", "sigmoid_acc_margin", "log_acc_margin_plus_0125",
            "acc_sq_margin", "acc_sqrt_margin",
        ],
        default="uncertainty",
    )
    grp.add_argument(
        "--reward-on-parse-fail",
        type=float,
        default=-1.0,
        help="Reward returned when the Challenger response contains no parseable "
        "MCQ problem. Negative by default to penalize the Challenger.",
    )

    # Challenger variant
    grp.add_argument(
        "--challenger-type",
        choices=["naive", "tool_zoom_in", "tool_zoom_in_sample", "tool_zoom_in_free"],
        default="naive",
        help=(
            "Challenger interface used to build the prompt and parse the policy "
            "response. 'naive' is one-shot (default single-turn rollout); the "
            "tool_zoom_in* variants are multi-turn and require "
            "--custom-generate-function-path "
            "examples.visual_rzero.exps.challenger_rl.rollout.generate."
        ),
    )
    grp.add_argument(
        "--challenger-max-turns",
        type=int,
        default=8,
        help=(
            "Max image_zoom_in_tool turns for the multi-turn challenger rollout "
            "(rollout.py). Ignored by the naive single-turn path."
        ),
    )

    return parser


__all__ = ["add_custom_arguments"]
