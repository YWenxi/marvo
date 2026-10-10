"""Tests for the challenger-rollout efficiency plumbing (2026-08-22).

Covers: sandbox pool sizing follows client concurrency (max(64, cc) default,
explicit override), max_workers forwarding through PyvisionSession /
PyvisionCodeTool / CodeInterpreterTool, and the reward path's
first_impression=False (pass-rate estimation doesn't need the prior call).
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest
from PIL import Image

from examples.marvo import client as client_mod
from examples.marvo.client import SolverClient
from examples.marvo.tools.code_interpreter import CodeInterpreterTool
from examples.marvo.tools.pyvision_code import (
    PyvisionCodeTool,
    PyvisionSession,
)

_IMG = Image.new("RGB", (32, 32), (1, 1, 1))


def _client(**kw) -> SolverClient:
    return SolverClient(
        api_url="http://unused/v1", mode="pyvision", model="qwen3_vl",
        model_name="fake", **kw,
    )


def test_pool_size_follows_concurrency():
    assert _client(concurrency=16).sandbox_max_workers == 64    # floor
    assert _client(concurrency=64).sandbox_max_workers == 64    # historical
    assert _client(concurrency=128).sandbox_max_workers == 128  # raised cap
    assert _client(concurrency=128, sandbox_max_workers=96).sandbox_max_workers == 96


def test_session_forwards_max_workers():
    s = PyvisionSession(_IMG, max_workers=128)
    assert s._sandbox.max_workers == 128
    s.close()


def test_tools_forward_max_workers():
    assert PyvisionCodeTool(max_workers=96).max_workers == 96
    assert CodeInterpreterTool(max_workers=96).max_workers == 96


def test_reward_client_skips_first_impression(monkeypatch):
    monkeypatch.setattr(client_mod, "autodetect_served_model", lambda url: "fake")
    from examples.marvo.rewards import solver_scored

    worker = SimpleNamespace(
        served_solver_api_url="http://unused/v1",
        served_solver_model="qwen3_vl",
        served_solver_sampling=SimpleNamespace(
            n_samples=4, temperature=1.0, repetition_penalty=1.05,
            max_tokens=4096, max_tool_turns=4, concurrency=128,
        ),
    )
    ctx = SimpleNamespace(worker=worker)
    client = asyncio.run(solver_scored._get_client(ctx, "pyvision"))
    assert client.first_impression is False
    assert client.sandbox_max_workers == 128
    solver_scored._clients.clear()
