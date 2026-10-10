"""Entrypoint for slime training of the Challenger.

Same as ``slime-rzero/train.py`` but registers the Challenger-RL custom args
through ``parse_args(add_custom_arguments=...)``. Launch via Ray, e.g.::

    ray job submit ... -- python3 examples/visual_rzero/exps/challenger_rl/train_challenger.py \
        --custom-rm-path examples.visual_rzero.exps.challenger_rl.reward.custom_rm \
        --reward-type uncertainty \
        ... (all the regular slime flags) ...
"""

from slime.utils.arguments import parse_args

from examples.visual_rzero.exps.challenger_rl.custom_args import add_custom_arguments
from train import train

if __name__ == "__main__":
    args = parse_args(add_custom_arguments=add_custom_arguments)
    train(args)
