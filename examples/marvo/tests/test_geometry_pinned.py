"""Pin v2 geometry numerically against v1's ``vlm_family`` for both models."""

from __future__ import annotations

import pytest
from PIL import Image

from examples.visual_rzero.exps import vlm_family as v1

from examples.marvo.models import QWEN2_5_VL, QWEN3_VL
from examples.marvo.models import geometry as v2

PAIRS = [(QWEN3_VL, v1.QWEN3_VL), (QWEN2_5_VL, v1.QWEN2_5_VL)]
SIZES = [(56, 56), (100, 200), (1024, 768), (2250, 1500), (28, 4000), (4000, 28)]
BBOXES = [
    (0, 0, 100, 100),
    (10.5, 20.5, 500.5, 400.5),
    (0, 0, 1, 1),              # degenerate tiny
    (-50, -50, 2000, 2000),    # out of bounds
    (250, 250, 251, 800),      # extreme aspect
]


@pytest.mark.parametrize("v2m, v1f", PAIRS, ids=["qwen3_vl", "qwen2_5_vl"])
def test_smart_resize(v2m, v1f):
    for h, w in SIZES:
        assert v2.smart_resize(h, w, v2m) == v1.smart_resize(h, w, v1f)
        assert v2.smart_resize(h, w, v2m, min_pixels=v2m.crop_min_pixels) == \
               v1.smart_resize(h, w, v1f, min_pixels=v1f.crop_min_pixels)


@pytest.mark.parametrize("v2m, v1f", PAIRS, ids=["qwen3_vl", "qwen2_5_vl"])
def test_maybe_resize_bbox(v2m, v1f):
    for bbox in BBOXES:
        for w, h in [(1024, 768), (2250, 1500)]:
            assert v2.maybe_resize_bbox(*bbox, w, h, v2m) == v1.maybe_resize_bbox(*bbox, w, h, v1f)


@pytest.mark.parametrize("v2m, v1f", PAIRS, ids=["qwen3_vl", "qwen2_5_vl"])
def test_tool_bbox_to_abs(v2m, v1f):
    for bbox in BBOXES:
        assert v2.tool_bbox_to_abs(bbox, 1000, 800, v2m) == v1.tool_bbox_to_abs(bbox, 1000, 800, v1f)


@pytest.mark.parametrize("v2m, v1f", PAIRS, ids=["qwen3_vl", "qwen2_5_vl"])
def test_crop_for_zoom_in_tool(v2m, v1f):
    img = Image.new("RGB", (800, 600), color=(123, 50, 200))
    bboxes = [(10, 10, 400, 300), (0, 0, 800, 600), (100, 100, 160, 160)]
    if v2m.bbox_is_relative:
        bboxes.append((125, 250, 625, 750))  # relative coords
    for bbox in bboxes:
        c2, a2 = v2.crop_for_zoom_in_tool(img, bbox, v2m)
        c1, a1 = v1.crop_for_zoom_in_tool(img, bbox, v1f)
        assert c2.size == c1.size and a2 == a1
        assert list(c2.getdata()) == list(c1.getdata())


@pytest.mark.parametrize("v2m, v1f", PAIRS, ids=["qwen3_vl", "qwen2_5_vl"])
def test_make_crop_b64(v2m, v1f):
    img = Image.new("RGB", (800, 600), color=(10, 200, 90))
    for bbox in [(10.0, 10.0, 400.0, 300.0), (0.0, 0.0, 800.0, 600.0)]:
        assert v2.make_crop_b64(img, bbox, 800, 600, v2m) == v1.make_crop_b64(img, bbox, 800, 600, v1f)


@pytest.mark.parametrize("v2m, v1f", PAIRS, ids=["qwen3_vl", "qwen2_5_vl"])
def test_format_proposals(v2m, v1f):
    bboxes = [(0, 0, 100, 100), (500, 500, 1000, 1000)]
    assert v2.format_proposals_for_prompt(bboxes, 2000, 1000, v2m) == \
           v1.format_proposals_for_prompt(bboxes, 2000, 1000, v1f)


@pytest.mark.parametrize("v2m, v1f", PAIRS, ids=["qwen3_vl", "qwen2_5_vl"])
def test_degenerate_crop_raises(v2m, v1f):
    img = Image.new("RGB", (800, 600))
    with pytest.raises(ValueError):
        v2.crop_for_zoom_in_tool(img, (100, 100, 100, 100), v2m)
    # Extreme aspect ratio (>200 after resize): qwen3 clamps to the 800px
    # width (800x1), qwen2.5 takes the raw 6000x1 — both exceed the guard.
    with pytest.raises(ValueError):
        v2.crop_for_zoom_in_tool(img, (0, 0, 6000, 1), v2m)


def test_zoom_tool_parse_calls_parity():
    """v2 ZoomInTool.parse_calls == v1 rollout._extract_tool_bboxes."""
    from examples.visual_rzero.exps.challenger_rl.rollout import _extract_tool_bboxes

    from examples.marvo.tools import get_tool

    zoom = get_tool("image_zoom_in_tool")
    texts = [
        'no call here',
        '<tool_call>{"name": "image_zoom_in_tool", "arguments": {"bbox_2d": [1, 2, 3, 4], "label": "x"}}</tool_call>',
        '<tool_call>{"arguments": {"bbox_2d": [1, 2, 3, 4]}}</tool_call><tool_call>{"arguments": {"bbox_2d": [5, 6, 7, 8]}}</tool_call>',
        '<tool_call>{bad json}</tool_call>',
        '<tool_call>{"arguments": {"bbox_2d": [1, 2]}}</tool_call>',
    ]
    for text in texts:
        v1_boxes = _extract_tool_bboxes(text)
        v2_calls = zoom.parse_calls(text)
        assert [c["bbox_2d"] for c in v2_calls] == v1_boxes
