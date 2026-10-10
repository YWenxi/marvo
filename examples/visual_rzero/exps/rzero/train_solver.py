"""Solver training entry point for the R-Zero co-training loop.

Mirrors ``challenger_rl/train_challenger.py`` but wires in the Solver-specific
custom arguments. The reward (``--custom-rm-path
examples.visual_rzero.exps.rzero.solver_reward.custom_rm``) and the multi-turn
zoom rollout (``--custom-generate-function-path
examples.visual_rzero.exps.rzero.solver_rollout.generate``) are selected on the
command line by ``scripts/train_solver.sh``.
"""

from slime.utils.arguments import parse_args

from examples.visual_rzero.exps.rzero.solver_args import add_custom_arguments
from train import train

if __name__ == "__main__":
    args = parse_args(add_custom_arguments=add_custom_arguments)
    train(args)
