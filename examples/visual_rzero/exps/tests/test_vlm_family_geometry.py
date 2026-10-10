"""Pin vlm_family geometry: qwen3 branch identical to the legacy
implementations; qwen2.5 branch identical to a straight-line port of the
qwen2.5 vstar eval's crop code.

Run: PYTHONPATH=. pytest examples/visual_rzero/exps/tests/test_vlm_family_geometry.py
"""

import base64
import random
from io import BytesIO

from PIL import Image

from examples.visual_rzero.exps import vlm_family as vf
from examples.visual_rzero.exps.challenger_explore import challenger as ce
from examples.visual_rzero.exps.challenger_rl import solver_client as sc

SIZES = [(640, 480), (1024, 768), (37, 53), (2000, 1500), (4032, 3024), (100, 3000)]


def _noise_img(w, h, seed=0):
    img = Image.effect_noise((w, h), 64)
    return img.convert("RGB")


def _random_bboxes(rng, lo, hi, n=200):
    """Bboxes over [lo, hi) including tiny, degenerate, inverted, out-of-range."""
    out = []
    for _ in range(n):
        x1 = rng.uniform(lo - 50, hi + 50)
        y1 = rng.uniform(lo - 50, hi + 50)
        x2 = x1 + rng.choice([rng.uniform(-20, 5), rng.uniform(0.1, 3), rng.uniform(5, hi)])
        y2 = y1 + rng.choice([rng.uniform(-20, 5), rng.uniform(0.1, 3), rng.uniform(5, hi)])
        out.append([x1, y1, x2, y2])
    return out


def test_smart_resize_qwen3_parity():
    for w, h in SIZES:
        assert vf.smart_resize(h, w, vf.QWEN3_VL) == ce.qwen3_vl_smart_resize(h, w)
        assert vf.smart_resize(h, w, vf.QWEN3_VL) == sc.smart_resize(h, w)
        assert vf.smart_resize(
            h, w, vf.QWEN3_VL, min_pixels=vf.QWEN3_VL.crop_min_pixels
        ) == ce.qwen3_vl_smart_resize(h, w, min_pixels=ce.QWEN3_VL_CROP_MIN_PIXELS)


def test_smart_resize_qwen2_5_matches_eval_constants():
    """Straight-line port of the qwen2.5 eval's smart_resize (factor 28,
    min 4*28*28, max 16384*28*28)."""
    import math

    def eval_smart_resize(height, width, factor=28, min_pixels=4 * 28 * 28,
                          max_pixels=16384 * 28 * 28):
        h_bar = max(factor, round(height / factor) * factor)
        w_bar = max(factor, round(width / factor) * factor)
        if h_bar * w_bar > max_pixels:
            beta = math.sqrt((height * width) / max_pixels)
            h_bar = math.floor(height / beta / factor) * factor
            w_bar = math.floor(width / beta / factor) * factor
        elif h_bar * w_bar < min_pixels:
            beta = math.sqrt(min_pixels / (height * width))
            h_bar = math.ceil(height * beta / factor) * factor
            w_bar = math.ceil(width * beta / factor) * factor
        return h_bar, w_bar

    for w, h in SIZES + [(5, 7), (29, 27)]:
        assert vf.smart_resize(h, w, vf.QWEN2_5_VL) == eval_smart_resize(h, w)


def test_crop_for_zoom_in_tool_qwen3_parity():
    """New qwen3 branch == legacy crop_for_zoom_in_tool, crops byte-identical,
    exceptions message-identical."""
    rng = random.Random(0)
    n_ok = n_exc = 0
    for w, h in SIZES:
        img = _noise_img(w, h)
        for bbox in _random_bboxes(rng, 0, 1000):
            old = new = old_exc = new_exc = None
            try:
                old = ce.crop_for_zoom_in_tool(img, bbox)
            except Exception as e:
                old_exc = str(e)
            try:
                new = vf.crop_for_zoom_in_tool(img, bbox, vf.QWEN3_VL)
            except Exception as e:
                new_exc = str(e)
            assert old_exc == new_exc, (bbox, old_exc, new_exc)
            if old is None:
                n_exc += 1
                continue
            assert old[1] == new[1], (bbox, old[1], new[1])
            assert old[0].size == new[0].size
            assert old[0].tobytes() == new[0].tobytes()
            n_ok += 1
    assert n_ok > 100 and n_exc > 100  # the battery covers both regimes


def test_crop_for_zoom_in_tool_qwen2_5_matches_eval_port():
    """qwen2.5 branch == straight-line port of the eval's crop path
    (absolute coords, no clamp, factor 28, default pixel floor), modulo the
    shared degenerate/aspect guards which raise instead of crashing."""
    rng = random.Random(1)
    n_ok = 0
    for w, h in SIZES:
        img = _noise_img(w, h)
        for bbox in _random_bboxes(rng, 0, min(w, h)):
            try:
                new_crop, new_abs = vf.crop_for_zoom_in_tool(img, bbox, vf.QWEN2_5_VL)
            except ValueError:
                continue  # guarded degenerate region; eval would crash here
            left, top, right, bottom = (int(v) for v in bbox)
            cropped = img.crop((left, top, right, bottom))
            new_w, new_h = vf.smart_resize(
                (right - left), (bottom - top), vf.QWEN2_5_VL
            )
            expected = cropped.resize((new_w, new_h), resample=Image.BICUBIC)
            assert new_abs == [left, top, right, bottom]
            assert new_crop.size == expected.size
            assert new_crop.tobytes() == expected.tobytes()
            n_ok += 1
    assert n_ok > 100


def test_make_crop_b64_qwen3_parity():
    rng = random.Random(2)
    n_ok = 0
    for w, h in SIZES:
        img = _noise_img(w, h)
        for _ in range(100):
            x1 = rng.uniform(-50, w + 50)
            y1 = rng.uniform(-50, h + 50)
            ba = (x1, y1, x1 + rng.uniform(1, w), y1 + rng.uniform(1, h))
            old = new = old_exc = new_exc = None
            try:
                old = sc._make_crop_b64(img, ba, w, h)
            except Exception as e:
                old_exc = type(e).__name__
            try:
                new = vf.make_crop_b64(img, ba, w, h, vf.QWEN3_VL)
            except Exception as e:
                new_exc = type(e).__name__
            assert old_exc == new_exc, (ba, old_exc, new_exc)
            if old is not None:
                assert old == new, ba
                n_ok += 1
    assert n_ok > 100


def test_make_crop_b64_qwen2_5_matches_eval_port():
    """qwen2.5 client crop == eval's crop math (no clamp, factor 28,
    default floor), JPEG-encoded like the training clients."""
    rng = random.Random(3)
    n_ok = 0
    for w, h in SIZES:
        img = _noise_img(w, h)
        for _ in range(50):
            x1 = rng.uniform(0, w - 2)
            y1 = rng.uniform(0, h - 2)
            ba = (x1, y1, x1 + rng.uniform(2, w), y1 + rng.uniform(2, h))
            new = vf.make_crop_b64(img, ba, w, h, vf.QWEN2_5_VL)
            left, top, right, bottom = (int(v) for v in ba)
            cropped = img.crop((left, top, right, bottom))
            new_w, new_h = vf.smart_resize(
                (right - left), (bottom - top), vf.QWEN2_5_VL
            )
            cropped = cropped.resize((new_w, new_h), resample=Image.BICUBIC)
            buf = BytesIO()
            cropped.convert("RGB").save(buf, format="JPEG", quality=95)
            assert new == base64.b64encode(buf.getvalue()).decode("utf-8")
            n_ok += 1
    assert n_ok > 100


def test_maybe_resize_bbox_family_behavior():
    # qwen3: parity with both legacy copies
    rng = random.Random(4)
    for _ in range(500):
        w, h = rng.choice(SIZES)
        l, t = rng.uniform(-40, w), rng.uniform(-40, h)
        r, b = l + rng.uniform(-10, 200), t + rng.uniform(-10, 200)
        assert (
            vf.maybe_resize_bbox(l, t, r, b, w, h, vf.QWEN3_VL)
            == sc.maybe_resize_bbox(l, t, r, b, w, h)
            == ce._maybe_resize_zoom_bbox(l, t, r, b, w, h)
        )
    # qwen2.5: strict int passthrough, no clamping (eval crops raw coords)
    assert vf.maybe_resize_bbox(-5.7, 2.3, 9000.9, 8.1, 640, 480, vf.QWEN2_5_VL) == [
        -5, 2, 9000, 8,
    ]


def test_tool_bbox_to_abs():
    assert vf.tool_bbox_to_abs([100, 200, 300, 400], 640, 480, vf.QWEN3_VL) == (
        64.0, 96.0, 192.0, 192.0,
    )
    assert vf.tool_bbox_to_abs([100, 200, 300, 400], 640, 480, vf.QWEN2_5_VL) == (
        100, 200, 300, 400,
    )


def test_format_proposals_qwen3_parity_and_qwen2_5_identity():
    rng = random.Random(5)
    for w, h in SIZES:
        bxs = [
            (rng.randint(0, w), rng.randint(0, h), rng.randint(0, w), rng.randint(0, h))
            for _ in range(50)
        ]
        old = ce.bboxes_to_qwen3_vl_relative(bxs, w, h)
        new = vf.format_proposals_for_prompt(bxs, w, h, vf.QWEN3_VL)
        assert [tuple(x) for x in old] == [tuple(x) for x in new]
        assert vf.format_proposals_for_prompt(bxs, w, h, vf.QWEN2_5_VL) == bxs
