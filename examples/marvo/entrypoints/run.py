"""The v2 pipeline entrypoint: run the whole R-Zero loop from one config.

    PYTHONPATH=/root/slime-rzero python3 -m examples.marvo.entrypoints.run \
        examples/marvo/configs/base/rzero_qwen2_5_3b.yaml

Everything — models, agents, rewards, training hyperparameters, collection,
eval, resources — comes from that single YAML (see ``config.py``).
"""

from __future__ import annotations

import argparse
import logging
import sys

from examples.marvo.config import load_config
from examples.marvo.pipeline.orchestrator import Orchestrator


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", help="Path to the unified training config YAML.")
    parser.add_argument(
        "--log-level", default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(name)s: %(message)s",
        stream=sys.stdout,
    )
    # httpx logs every HTTP request at INFO — with served-model fleets that's
    # thousands of lines per phase drowning the pipeline's own messages.
    for noisy in ("httpx", "httpcore"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    cfg = load_config(args.config)
    Orchestrator(cfg, args.config).run()


if __name__ == "__main__":
    main()
