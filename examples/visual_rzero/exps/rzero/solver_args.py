"""Custom CLI arguments for the R-Zero Solver phase.

Wired into slime via ``parse_args(add_custom_arguments=add_custom_arguments)`` in
``train_solver.py`` (mirrors ``challenger_rl/custom_args.py``). The Solver phase
has no external server: the policy *is* the Solver, and slime's own sglang
rollout serves the multi-turn ``image_zoom_in_tool`` loop
(``solver_rollout.generate``). The reward (``solver_reward.custom_rm``) scores the
final ``<answer>`` against the gold letter the collector stashed in metadata.
"""

from __future__ import annotations

import argparse


def add_custom_arguments(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    grp = parser.add_argument_group("rzero_solver")

    grp.add_argument(
        "--model-family",
        type=str,
        default=None,
        choices=["qwen3_vl", "qwen2_5_vl"],
        help="VLM family of the trained policy (Solver). Default: auto-detect "
        "from --hf-checkpoint config.json model_type. Drives the bbox "
        "convention + crop resize of the on-policy image_zoom_in_tool loop.",
    )
    grp.add_argument(
        "--solver-max-turns",
        type=int,
        default=10,
        help="Max image_zoom_in_tool turns for the on-policy Solver rollout "
        "(solver_rollout.py). The loop also ends as soon as the model emits "
        "<answer>...</answer>.",
    )
    grp.add_argument(
        "--gold-key",
        type=str,
        default="gold_label",
        help="sample.metadata key holding the gold MCQ letter (written by "
        "collect_mcqs.py / solver_data_prep.build_solver_row).",
    )
    grp.add_argument(
        "--solver-format-penalty",
        type=float,
        default=-0.5,
        help="Reward returned when the Solver never commits a parseable "
        "<answer> (no committed letter). Negative to discourage non-answers.",
    )

    return parser


__all__ = ["add_custom_arguments"]
