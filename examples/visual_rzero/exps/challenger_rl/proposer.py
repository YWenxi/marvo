"""Proposer interface stub.

The naive Challenger does not use proposals, but the RL backbone keeps this
interface so the regional / tool variants can drop in without changing the
reward stack.

The richer implementation already lives at
``examples/visual_rzero/exps/challenger_explore/regional_propose.py`` —
when we wire selective_search into training we will import its
``SelectiveSearchProposer`` and ``InfoIntensityFilter`` directly rather than
duplicating them here.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from PIL import Image

from examples.visual_rzero.exps.challenger_rl.challenger import BBox


class BaseProposer(ABC):
    name: str = ""

    @abstractmethod
    def propose(self, image: Image.Image) -> list[BBox]:
        """Return zero or more (x1, y1, x2, y2) bboxes on the original image."""


class NoopProposer(BaseProposer):
    """Returns no proposals — pairs with the naive Challenger."""

    name = "noop"

    def propose(self, image: Image.Image) -> list[BBox]:
        del image
        return []


PROPOSERS: dict[str, type[BaseProposer]] = {
    "noop": NoopProposer,
}


def get_proposer(name: str) -> BaseProposer:
    if name not in PROPOSERS:
        raise KeyError(f"Unknown proposer {name!r}; registered: {sorted(PROPOSERS)}")
    return PROPOSERS[name]()


__all__ = ["BaseProposer", "NoopProposer", "PROPOSERS", "get_proposer"]
