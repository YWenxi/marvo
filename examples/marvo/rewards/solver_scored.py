"""``solver_scored``: the Challenger reward — served-Solver-evaluated MCQ.

Ported from ``examples/visual_rzero/exps/challenger_rl/reward.py``. Flow:

    1. Parse the policy's response into an MCQ. On parse failure return
       ``on_parse_fail`` (default -1.0).
    2. Hit the served Solver ``n_samples`` times in the mode(s) the reward
       type requires (``*_margin`` types always run the primary tool-loop
       mode — tool or code — plus direct).
    3. Combine pass-rates via the configured formula.

Solver clients are module-level singletons keyed by their behavior fingerprint,
so HTTP pools are not re-opened per sample. The served Solver's connection +
sampling + model plugin come from ``ctx.worker`` (written by the orchestrator).
"""

from __future__ import annotations

import asyncio
import logging
import math
from collections import Counter

from slime.utils.types import Sample

from examples.marvo.client import SolveResult, SolverClient
from examples.marvo.mcq import parse_mcq_response
from examples.marvo.rewards import Reward, RewardContext, register_reward

logger = logging.getLogger(__name__)

REWARD_TYPES = (
    "acc", "acc_margin", "uncertainty", "uncertainty_margin",
    "log_acc_margin", "sigmoid_acc_margin",
    "log_acc_margin_plus_0125",
    "acc_sq_margin",      # acc_tool^2 - acc_direct^2
    "acc_sqrt_margin",    # sqrt(acc_tool) - sqrt(acc_direct)
)
_MARGIN_TYPES = (
    "acc_margin", "uncertainty_margin", "log_acc_margin", "sigmoid_acc_margin",
    "log_acc_margin_plus_0125", "acc_sq_margin", "acc_sqrt_margin",
)
SOLVER_MODES = ("tool", "direct", "code", "trunc")

# Floor for the per-mode pass rate in `log_acc_margin` so a 0 pass-rate in either
# mode keeps the log ratio finite (bounds the reward to +-log(1/eps) ~= +-6.9).
_LOG_ACC_EPS = 1e-3


# --- solver-client cache ------------------------------------------------------
_clients: dict[str, SolverClient] = {}
_clients_lock = asyncio.Lock()


async def _get_client(ctx: RewardContext, mode: str) -> SolverClient:
    w = ctx.worker
    sampling = w.served_solver_sampling
    strict = getattr(sampling, "strict_reference", False)
    official = getattr(sampling, "official_reference", False)
    max_images = getattr(sampling, "max_images", 50)
    # "trunc" = the truncated-pyvision margin arm: same strict/official wire
    # as the primary mode, code-turn budget clamped to trunc_max_tool_turns,
    # force-commit on budget exhaustion (client.py pyvision_trunc_turns).
    trunc_turns = getattr(sampling, "trunc_max_tool_turns", None) if mode == "trunc" else None
    key = (
        f"{mode}|{w.served_solver_api_url}|fam={w.served_solver_model}"
        f"|n={sampling.n_samples}|T={sampling.temperature}"
        f"|rep={sampling.repetition_penalty}|max={sampling.max_tokens}"
        f"|turns={sampling.max_tool_turns}|cc={sampling.concurrency}|fi=0"
        f"|strict={int(strict)}|official={int(official)}|imgs={max_images}"
        f"|trunc={trunc_turns}"
    )
    if key in _clients:
        return _clients[key]
    async with _clients_lock:
        if key in _clients:
            return _clients[key]
        client = SolverClient(
            api_url=w.served_solver_api_url,
            model=w.served_solver_model,
            mode="pyvision" if mode == "trunc" else mode,
            n_samples=sampling.n_samples,
            temperature=sampling.temperature,
            repetition_penalty=sampling.repetition_penalty,
            max_tokens=sampling.max_tokens,
            max_tool_turns=sampling.max_tool_turns,
            concurrency=sampling.concurrency,
            # The reward only needs pass rates: skip the first-impression
            # prior call (an eval-time anti-over-skepticism device) — one
            # fewer generation per pyvision solve.
            first_impression=False,
            pyvision_strict=strict,
            pyvision_official=official,
            pyvision_max_images=max_images,
            pyvision_trunc_turns=trunc_turns,
        )
        _clients[key] = client
        return client


# --- metric formulas (mirror v1's reward.py / compute_metrics.py) --------------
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
    """1 - 2*|p_hat - 0.5| over committed letters. 0 when all samples bailed."""
    letters = [r.pred_letter for r in results if r.pred_letter is not None]
    if not letters:
        return 0.0
    if pseudo is None:
        pseudo = Counter(letters).most_common(1)[0][0]
    p_hat = sum(1 for l in letters if l == pseudo) / len(letters)
    return 1.0 - 2.0 * abs(p_hat - 0.5)


def reward_from_summaries(
    reward_type: str, summaries: dict[str, dict[str, float]], primary_mode: str,
) -> float:
    # For single-value rewards both modes may have run; pick the primary mode
    # explicitly, falling back to whatever single mode ran.
    if reward_type == "acc":
        mode = primary_mode if primary_mode in summaries else next(iter(summaries))
        return summaries[mode]["acc"]
    if reward_type == "uncertainty":
        mode = primary_mode if primary_mode in summaries else next(iter(summaries))
        return summaries[mode]["unc"]
    # Margin rewards contrast the tool-loop mode against the negative arm:
    # "direct" by default (tool vs direct; code vs direct for the
    # code_interpreter regime), or "trunc" (truncated pyvision) when the run
    # configures solver_sampling.trunc_max_tool_turns. v1 ignores primary_mode
    # for margin types and always computes tool_loop - direct, so the
    # non-contrast mode is picked here the same way; _modes_to_run guarantees
    # both entries exist.
    if primary_mode in summaries and primary_mode not in ("direct", "trunc"):
        p_mode = primary_mode
    else:
        p_mode = next(m for m in summaries if m not in ("direct", "trunc"))
    o_mode = "trunc" if "trunc" in summaries else "direct"
    if reward_type == "acc_margin":
        return summaries[p_mode]["acc"] - summaries[o_mode]["acc"]
    if reward_type == "uncertainty_margin":
        # Both modes anchored to the same gold pseudo-label so the difference is
        # comparable.
        return summaries[p_mode]["unc_gold"] - summaries[o_mode]["unc_gold"]
    if reward_type == "log_acc_margin":
        # log p_hat^(t)(y*) - log p_hat^(d)(y*): how much the tool raises the
        # Solver's probability of the gold answer. NOTE: v1 set p_tool/p_direct
        # here but never returned (falling through to a ValueError) — a latent
        # bug for this type; v2 returns the intended log ratio.
        p_tool = summaries[p_mode]["acc"] + 1
        p_direct = summaries[o_mode]["acc"] + 1
        return math.log(p_tool / p_direct)
    if reward_type == "log_acc_margin_plus_0125":
        p_tool = summaries[p_mode]["acc"] + 0.125
        p_direct = summaries[o_mode]["acc"] + 0.125
        return math.log(p_tool / p_direct)
    if reward_type == "sigmoid_acc_margin":
        return _sigmoid(summaries[p_mode]["acc"]) - _sigmoid(summaries[o_mode]["acc"])
    if reward_type == "acc_sq_margin":
        a_t = summaries[p_mode]["acc"]
        a_d = summaries[o_mode]["acc"]
        return a_t * a_t - a_d * a_d
    if reward_type == "acc_sqrt_margin":
        a_t = summaries[p_mode]["acc"]
        a_d = summaries[o_mode]["acc"]
        return math.sqrt(a_t) - math.sqrt(a_d)
    raise ValueError(f"unknown reward_type={reward_type!r}")


@register_reward
class SolverScoredReward(Reward):
    name = "solver_scored"

    def __init__(self, reward_type: str = "uncertainty", on_parse_fail: float = -1.0):
        super().__init__(reward_type=reward_type, on_parse_fail=on_parse_fail)
        if reward_type not in REWARD_TYPES:
            raise ValueError(f"unknown reward_type={reward_type!r}; valid: {REWARD_TYPES}")
        self.reward_type = reward_type
        self.on_parse_fail = float(on_parse_fail)

    def _modes_to_run(self, ctx: RewardContext) -> list[str]:
        """*_margin rewards need the primary tool-loop mode AND the contrast
        arm by definition; otherwise the configured reward_solver_mode
        (falling back to primary) decides. The contrast arm is "direct" by
        default, or "trunc" (truncated pyvision, code budget
        solver_sampling.trunc_max_tool_turns) when configured — pyvision vs
        truncated pyvision instead of pyvision vs direct. ``both`` means
        tool+direct (unchanged v1 semantics); the code_interpreter regime
        sets primary=code and gets code+direct margins."""
        primary = ctx.worker.reward_solver_primary_mode
        if self.reward_type in _MARGIN_TYPES:
            if getattr(ctx.worker.served_solver_sampling, "trunc_max_tool_turns", None):
                return [primary, "trunc"]
            other = "direct" if primary != "direct" else "tool"
            return [primary, other]
        mode = ctx.worker.reward_solver_mode or primary
        if mode == "both":
            return ["tool", "direct"]
        return [mode]

    async def __call__(self, ctx: RewardContext, sample: Sample) -> float:
        # Per-sample diagnostics aggregated into wandb by the rollout-metrics
        # logger. Keep this namespaced so it never collides with the
        # rollout/reward bookkeeping the rest of the pipeline stashes.
        sample.metadata = sample.metadata or {}
        metrics: dict[str, float] = sample.metadata.setdefault("rl_metrics", {})
        metrics["parse_failed"] = 0.0

        raw = sample.metadata.get("final_mcq_raw") or sample.response
        mcq = parse_mcq_response(raw)
        if mcq is None:
            metrics["parse_failed"] = 1.0
            return self.on_parse_fail

        image_data_url = sample.metadata.get("image_data_url")
        if not image_data_url:
            logger.warning(
                "solver_scored: sample.metadata.image_data_url missing; "
                "did data prep write the column?"
            )
            # Infra/data-prep bug, not the Challenger's fault: stay neutral.
            return 0.0

        gold = mcq["label"]
        needs = self._modes_to_run(ctx)
        clients = await asyncio.gather(*[_get_client(ctx, m) for m in needs])
        solve_results: list[list[SolveResult]] = await asyncio.gather(*[
            c.solve_many(image_data_url, mcq["text"]) for c in clients
        ])
        summaries: dict[str, dict[str, float]] = {}
        for mode, results in zip(needs, solve_results):
            summaries[mode] = {
                "acc": _accuracy(results, gold),
                "unc": _uncertainty(results),                    # per-mode majority
                "unc_gold": _uncertainty(results, pseudo=gold),  # shared anchor (margin)
            }
            metrics[f"solver_{mode}_acc"] = summaries[mode]["acc"]
            metrics[f"solver_{mode}_num_turns"] = _mean_num_turns(results)

        primary = ctx.worker.reward_solver_primary_mode
        if primary not in summaries:
            primary = needs[0]
        metrics["solver_acc"] = summaries[primary]["acc"]

        return float(reward_from_summaries(self.reward_type, summaries, primary))


__all__ = ["SolverScoredReward", "REWARD_TYPES", "SOLVER_MODES", "reward_from_summaries"]
