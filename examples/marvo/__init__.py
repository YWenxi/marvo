"""Marvo: a plugin-oriented rewrite of the R-Zero co-training pipeline.

Design goals (vs. ``examples/visual_rzero``):

  * **Decoupled plugins.** Model behavior (``models``), tools (``tools``),
    rollout behaviors / agents (``agents``), and rewards (``rewards``) are
    independent registries. Supporting a new model means writing one
    ``ModelPlugin`` and registering it; supporting a new tool means writing one
    ``Tool``; a new rollout behavior means writing one ``Agent``. None of them
    require editing the pipeline.
  * **Name-or-path wiring.** Every plugin slot in the training config accepts
    either a registered name (``qwen2_5_vl``, ``mcq_solver``) or a dotted path
    (``my_pkg.my_module:MyAgent``), so user-defined plugins live outside this
    package (see ``registry.resolve``).
  * **One config.** ``config.py`` loads a single YAML covering models, agents,
    rewards, training hyperparameters, collection, eval, and resources. The
    Python orchestrator (``pipeline.orchestrator``) drives the whole round
    loop from it.

The package is self-contained: prompt literals and geometry are ported from
v1 and pinned byte-for-byte / numerically against v1 by ``tests/`` (v1 is the
reference, imported by tests only -- never at runtime).
"""

from __future__ import annotations

__all__ = ["__version__"]

__version__ = "0.1.0"
