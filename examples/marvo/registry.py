"""Plugin registries and name-or-dotted-path resolution.

Every plugin axis in v2 (models, tools, agents, rewards, proposers, filters)
has a registry mapping a short name to a class/factory. Config files reference
a plugin either by that registered name or by a dotted import path, so
user-defined plugins never need to edit this package:

    agent: mcq_solver                          # registered name
    agent: my_pkg.my_module:MyAgent            # dotted path (class/function)
    agent: my_pkg.my_module.MyAgent            # dotted path (attribute style)

``register`` / ``get`` are generic; each axis keeps its own registry dict.
"""

from __future__ import annotations

import importlib
from typing import Any, Callable, TypeVar

T = TypeVar("T")


def register(registry: dict[str, T], name: str, obj: T | None = None) -> Callable[[T], T] | T:
    """Register ``obj`` under ``name``; usable bare or as a decorator.

        register(MODELS, "my_model", MyModel)
        @register(AGENTS, "my_agent")
        class MyAgent: ...
    """
    def _do(o: T) -> T:
        if name in registry:
            raise ValueError(f"{name!r} is already registered")
        registry[name] = o
        return o

    if obj is not None:
        return _do(obj)
    return _do


def import_dotted(ref: str) -> Any:
    """Import ``"pkg.mod:attr"`` or ``"pkg.mod.attr"`` and return the attribute."""
    if ":" in ref:
        module_name, _, attr = ref.partition(":")
    else:
        module_name, _, attr = ref.rpartition(".")
    if not module_name or not attr:
        raise ImportError(
            f"{ref!r} is not a dotted path (expected 'pkg.mod:attr' or 'pkg.mod.attr')"
        )
    module = importlib.import_module(module_name)
    obj: Any = module
    for part in attr.split("."):
        obj = getattr(obj, part)
    return obj


def resolve(ref: str | T, registry: dict[str, T], kind: str) -> T:
    """Resolve a config reference to a plugin object.

    ``ref`` may already be the object (pass-through), a registered name in
    ``registry``, or a dotted import path. ``kind`` is only for error messages.
    """
    if not isinstance(ref, str):
        return ref
    key = ref.strip()
    if key in registry:
        return registry[key]
    try:
        return import_dotted(key)
    except (ImportError, AttributeError) as e:
        raise KeyError(
            f"Unknown {kind} {ref!r}: not in the registry "
            f"({sorted(registry)}) and not an importable dotted path ({e})"
        ) from e


__all__ = ["register", "resolve", "import_dotted"]
