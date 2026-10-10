"""Custom reward function for slime: Solver-evaluated Challenger MCQ.

Wired via ``--custom-rm-path examples.visual_rzero.exps.challenger_rl.reward.custom_rm``.

Flow:
    1. Parse the policy's response (Challenger generation) into an MCQ via
       ``challenger.parse_response``. On parse failure (no problem extracted)
       return ``args.reward_on_parse_fail`` (default -1.0, a penalty).
    2. Fetch the image data URL the data loader stashed in ``sample.metadata``.
    3. Hit the standalone Solver sglang server ``n_samples`` times in the
       mode(s) the reward type requires:
          - ``acc`` / ``uncertainty``           -> primary mode only
          - ``acc_margin`` / ``uncertainty_margin`` / ``log_acc_margin`` /
            ``sigmoid_acc_margin``              -> both modes in parallel
    4. Compute the reward via the formulas in
       ``exps/challenger_explore/compute_metrics.py:111-174``.

Solver clients are module-level singletons keyed by (mode, args fingerprint),
so we do not re-open HTTP pools per sample.
"""

from __future__ import annotations

import asyncio
import logging
import math
from collections import Counter
from typing import Any

from slime.utils.types import Sample

from examples.visual_rzero.exps.challenger_rl.challenger import get_challenger
from examples.visual_rzero.exps.challenger_rl.solver_client import SolverClient, SolveResult

logger = logging.getLogger(__name__)

REWARD_TYPES = (
    "acc", "acc_margin", "uncertainty", "uncertainty_margin",
    "log_acc_margin", "sigmoid_acc_margin",
    # add more reward types here
    "log_acc_margin_plus_0125",
    "acc_sq_margin",      # acc_tool^2 - acc_direct^2
    "acc_sqrt_margin",    # sqrt(acc_tool) - sqrt(acc_direct)
)
SOLVER_MODES = ("tool", "direct")

# Floor for the per-mode pass rate in `log_acc_margin` so a 0 pass-rate in either
# mode keeps the log ratio finite (bounds the reward to +-log(1/eps) ~= +-6.9).
_LOG_ACC_EPS = 1e-3


# --- solver-client cache ------------------------------------------------------
_clients: dict[str, SolverClient] = {}
_clients_lock = asyncio.Lock()


def _n_samples_for(args, mode: str) -> int:
    """Per-mode solve count, falling back to the shared --solver-n-samples."""
    explicit = args.solver_n_tool if mode == "tool" else args.solver_n_direct
    return explicit if explicit is not None else args.solver_n_samples


def _client_key(args, mode: str) -> str:
    # Bind to the bits of `args` that determine the client's behavior so
    # re-runs with different sampling configs do not share state.
    return (
        f"{mode}|{args.solver_api_url}|{args.solver_model_name or '<auto>'}"
        f"|fam={getattr(args, 'solver_model_family', 'qwen3_vl')}"
        f"|n={_n_samples_for(args, mode)}|T={args.solver_temperature}"
        f"|rep={args.solver_repetition_penalty}|max={args.solver_max_tokens}"
        f"|turns={args.solver_max_tool_turns}|cc={args.solver_concurrency}"
    )


async def _get_client(args, mode: str) -> SolverClient:
    key = _client_key(args, mode)
    if key in _clients:
        return _clients[key]
    async with _clients_lock:
        if key in _clients:
            return _clients[key]
        client = SolverClient(
            api_url=args.solver_api_url,
            api_key=args.solver_api_key,
            model_name=args.solver_model_name,
            mode=mode,
            n_samples=_n_samples_for(args, mode),
            temperature=args.solver_temperature,
            repetition_penalty=args.solver_repetition_penalty,
            max_tokens=args.solver_max_tokens,
            max_tool_turns=args.solver_max_tool_turns,
            concurrency=args.solver_concurrency,
            family=getattr(args, "solver_model_family", "qwen3_vl"),
        )
        _clients[key] = client
        return client


def _modes_to_run(args) -> list[str]:
    """Which Solver modes to run for this (reward_type, solver_mode) combo.

    - ``*_margin`` rewards need both modes by definition, regardless of
      ``--solver-mode``.
    - Otherwise ``--solver-mode`` decides: ``both`` runs both, ``tool``/``direct``
      run one. When unset, fall back to ``--solver-primary-mode``.
    """
    reward_type = args.reward_type
    if reward_type in (
        "acc_margin", "uncertainty_margin", "log_acc_margin", "sigmoid_acc_margin",
        "log_acc_margin_plus_0125",
        "acc_sq_margin", "acc_sqrt_margin",
    ):
        return ["tool", "direct"]
    if reward_type not in ("acc", "uncertainty"):
        raise ValueError(f"unknown reward_type={reward_type!r}; valid: {REWARD_TYPES}")
    mode = args.solver_mode or args.solver_primary_mode
    if mode == "both":
        return ["tool", "direct"]
    return [mode]


# --- metric formulas (mirror compute_metrics.py:111-174) ----------------------
def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def _accuracy(results: list[SolveResult], gold: str) -> float:
    if not results:
        return 0.0
    correct = sum(
        1.0 for r in results if r.pred_letter is not None and r.pred_letter == gold
    )
    return correct / len(results)


def _mean_num_turns(results: list[SolveResult]) -> float:
    if not results:
        return 0.0
    return sum(r.num_turns for r in results) / len(results)


def _uncertainty(results: list[SolveResult], pseudo: str | None = None) -> float:
    """1 - 2*|p_hat - 0.5| over committed letters. 0 when all samples bailed.

    pseudo=None -> per-mode majority over committed letters (single-mode
    ``uncertainty`` reward). pseudo set (e.g. the gold letter) -> p_hat is the
    share of committed letters matching that shared label, so tool/direct
    uncertainties are comparable for ``uncertainty_margin``.
    """
    letters = [r.pred_letter for r in results if r.pred_letter is not None]
    if not letters:
        return 0.0
    if pseudo is None:
        pseudo = Counter(letters).most_common(1)[0][0]
    p_hat = sum(1 for l in letters if l == pseudo) / len(letters)
    return 1.0 - 2.0 * abs(p_hat - 0.5)


def _reward_from_summaries(
    reward_type: str, summaries: dict[str, dict[str, float]], primary_mode: str,
) -> float:
    # For single-value rewards both modes may have run (--solver-mode both); pick
    # the primary mode explicitly, falling back to whatever single mode ran.
    if reward_type == "acc":
        mode = primary_mode if primary_mode in summaries else next(iter(summaries))
        return summaries[mode]["acc"]
    if reward_type == "uncertainty":
        mode = primary_mode if primary_mode in summaries else next(iter(summaries))
        return summaries[mode]["unc"]
    if reward_type == "acc_margin":
        return summaries["tool"]["acc"] - summaries["direct"]["acc"]
    if reward_type == "uncertainty_margin":
        # Both modes anchored to the same gold pseudo-label so the difference is
        # comparable (see _uncertainty / custom_rm).
        return summaries["tool"]["unc_gold"] - summaries["direct"]["unc_gold"]
    if reward_type == "log_acc_margin":
        # log p_hat^(t)(y*) - log p_hat^(d)(y*): how much the tool raises the
        # Solver's probability of the gold answer. acc IS that probability
        # (correct/n). Clamp to eps so a 0 pass-rate in either mode stays finite,
        # bounding the reward to +-log(1/eps).
        # p_tool = max(summaries["tool"]["acc"], _LOG_ACC_EPS)
        # p_direct = max(summaries["direct"]["acc"], _LOG_ACC_EPS)
        
        p_tool = summaries["tool"]["acc"] + 1
        p_direct = summaries["direct"]["acc"] + 1
    
    if reward_type == "log_acc_margin_plus_0125":
        p_tool = summaries["tool"]["acc"] + 0.125
        p_direct = summaries["direct"]["acc"] + 0.125
        
        
        return math.log(p_tool / p_direct)
    if reward_type == "sigmoid_acc_margin":
        # sigmoid(p_hat^(t)(y*)) - sigmoid(p_hat^(d)(y*)): a bounded, smooth
        # variant of acc_margin. acc IS the gold-answer probability (correct/n).
        # No clamping needed -- sigmoid is finite everywhere. Since p in [0, 1],
        # the reward lies in ~[-0.23, 0.23].
        return _sigmoid(summaries["tool"]["acc"]) - _sigmoid(summaries["direct"]["acc"])
    if reward_type == "acc_sq_margin":
        # acc_tool^2 - acc_direct^2: amplifies differences when accuracies are high.
        a_t = summaries["tool"]["acc"]
        a_d = summaries["direct"]["acc"]
        return a_t * a_t - a_d * a_d
    if reward_type == "acc_sqrt_margin":
        # sqrt(acc_tool) - sqrt(acc_direct): amplifies differences when accuracies are low.
        a_t = summaries["tool"]["acc"]
        a_d = summaries["direct"]["acc"]
        return math.sqrt(a_t) - math.sqrt(a_d)
    raise ValueError(f"unknown reward_type={reward_type!r}")


# --- entry point --------------------------------------------------------------
async def custom_rm(args, sample: Sample) -> float:
    challenger = get_challenger(args.challenger_type)
    # Multi-turn (tool) challengers stash the final committing turn in
    # metadata; parsing the full transcript would let an intermediate turn's
    # JSON shadow the final MCQ. Single-turn (naive) leaves it unset.
    # Per-sample diagnostics aggregated into wandb by ``log_rollout_metrics``
    # (metrics.py). Keep this namespaced so it never collides with the
    # rollout/reward bookkeeping the rest of the pipeline stashes in metadata.
    sample.metadata = sample.metadata or {}
    # The multi-turn rollout (rollout.py) may already have stashed
    # challenger_num_turns here; merge into that dict rather than replacing it.
    metrics: dict[str, float] = sample.metadata.setdefault("rl_metrics", {})
    metrics["parse_failed"] = 0.0

    raw = sample.metadata.get("final_mcq_raw") or sample.response
    mcq = challenger.parse_response(raw)
    if mcq is None:
        metrics["parse_failed"] = 1.0
        return float(args.reward_on_parse_fail)

    image_data_url = sample.metadata.get("image_data_url")
    if not image_data_url:
        logger.warning(
            "challenger_rl: sample.metadata.image_data_url missing; "
            "did data_prep.py write the column?"
        )
        # Infra/data-prep bug, not the Challenger's fault: stay neutral rather
        # than applying the no-problem penalty (--reward-on-parse-fail).
        return 0.0

    gold = mcq["label"]
    needs = _modes_to_run(args)
    clients = await asyncio.gather(*[_get_client(args, m) for m in needs])
    solve_results: list[list[SolveResult]] = await asyncio.gather(*[
        c.solve_many(image_data_url, mcq["text"]) for c in clients
    ])
    summaries: dict[str, dict[str, float]] = {}
    for mode, results in zip(needs, solve_results):
        summaries[mode] = {
            "acc": _accuracy(results, gold),
            "unc": _uncertainty(results),                    # per-mode majority (single `uncertainty`)
            "unc_gold": _uncertainty(results, pseudo=gold),  # shared anchor (margin)
        }
        # Per-mode diagnostics: <mode>-prefixed so the logger can emit
        # solver_tool_acc / solver_direct_acc / solver_<mode>_num_turns only for
        # the mode(s) this reward type actually ran.
        metrics[f"solver_{mode}_acc"] = summaries[mode]["acc"]
        metrics[f"solver_{mode}_num_turns"] = _mean_num_turns(results)

    # `solver_acc` is the accuracy of the mode whose value drives the reward.
    primary = args.solver_primary_mode if args.solver_primary_mode in summaries else needs[0]
    metrics["solver_acc"] = summaries[primary]["acc"]

    reward = _reward_from_summaries(
        args.reward_type, summaries, args.solver_primary_mode
    )
    return float(reward)


__all__ = ["custom_rm", "REWARD_TYPES", "SOLVER_MODES"]
