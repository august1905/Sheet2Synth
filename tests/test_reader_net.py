"""ReaderNet, the neural detector of the homemade sheet reader: checkpoint
round trip, output shapes / coordinates, seamless tiling, and (with the
shipped model) a quick sanity + timing check on a rendered chunk."""
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from sheet2synth.reader import net  # noqa: E402

MODEL = Path(net.__file__).resolve().parent / "models" / "reader.pt"


def _chunk(width=1400, il=20):
    """A small two-staff system in the app's chunk layout (8.5 interlines above
    the first staff, 6.5 below the last), with a few black noteheads + stems."""
    top, gap = int(8.5 * il), 7 * il
    h = top + 4 * il + gap + 4 * il + int(6.5 * il)
    img = np.full((h, width), 255, np.uint8)
    heads = []
    for y0 in (top, top + 4 * il + gap):
        for k in range(5):
            cv2.line(img, (30, y0 + k * il), (width - 30, y0 + k * il), 0, 2)
        for i, x in enumerate(range(150, width - 100, 90)):
            y = y0 + (i % 9) * il // 2
            cv2.ellipse(img, (x, y), (11, 8), -20, 0, 360, 0, -1)
            cv2.line(img, (x + 10, y), (x + 10, y - 70), 0, 2)
            heads.append((x + 0.5, y + 0.5))
        for bx in (30, width // 2, width - 30):
            cv2.line(img, (bx, y0), (bx, y0 + 4 * il), 0, 2)
    return img, heads


def _random_model(tmp_path):
    names = [f"c{i}" for i in range(5)]
    masks = ["staff_line", "stem", "beam"]
    m = net.ReaderNet(len(names), len(masks))
    p = tmp_path / "rand.pt"
    torch.save(net.make_checkpoint(m, names, masks, thresholds=[0.01] * len(names)), p)
    return net.load(str(p), threads=2), names, masks


def _check_result(res, img, names, masks):
    H, W = img.shape
    assert set(res["masks"]) == set(masks)
    for m in res["masks"].values():
        assert m.shape == (H, W) and m.dtype == np.uint8 and m.flags["C_CONTIGUOUS"]
    for o in res["objects"]:
        c, n, cx, cy, w, h, s = o
        assert names[c] == n and 0 <= cx <= W + 2 and 0 <= cy <= H + 2 and w >= 0 and h >= 0
        assert 0 < s <= 1
    assert res["timing"]["total"] > 0


def test_checkpoint_roundtrip_and_shapes(tmp_path):
    model, names, masks = _random_model(tmp_path)
    assert model.meta["net_interline"] == 16.0 and model.meta["src_interline"] == 20.0
    img, _ = _chunk(700)
    res = net.infer(model, img)
    _check_result(res, img, names, masks)
    # BGR input and a different measured interline are accepted
    res2 = net.infer(model, cv2.cvtColor(img, cv2.COLOR_GRAY2BGR), interline=19.0)
    _check_result(res2, img, names, masks)


def test_tiling_is_seamless(tmp_path):
    model, names, masks = _random_model(tmp_path)
    img, _ = _chunk(2600)
    whole = net.infer(model, img, max_pixels=10**9)
    tiled = net.infer(model, img, max_pixels=1, tile_w=768, overlap=192)
    for k in masks:
        d = np.abs(whole["masks"][k].astype(int) - tiled["masks"][k].astype(int))
        assert np.percentile(d, 99.9) <= 3, k
    a = {(o[0], round(o[2]), round(o[3])) for o in whole["objects"] if o[6] > 0.05}
    b = {(o[0], round(o[2]), round(o[3])) for o in tiled["objects"] if o[6] > 0.05}
    assert len(a ^ b) <= max(2, 0.02 * len(a))


def test_decode_peaks():
    K, h, w = 3, 20, 30
    heat = torch.full((h, w, K), -10.0)
    heat[5, 7, 1] = 3.0
    heat[5, 8, 1] = 2.0           # neighbour of a stronger peak: suppressed
    heat[12, 20, 2] = 1.0
    heat[0, 0, 0] = 2.0           # border peak survives
    reg = torch.zeros(h, w, 4)
    reg[5, 7] = torch.tensor([0.25, 0.75, 1.5, 1.0])
    det = net.decode_heat(heat, reg, [0.5] * K)
    got = sorted((int(d[0]), d[1], d[2]) for d in det)
    assert got == [(0, 0.0, 0.0), (1, (7 + 0.25) * 2, (5 + 0.75) * 2), (2, 40.0, 24.0)]
    one = [d for d in det if d[0] == 1][0]
    assert one[3] == pytest.approx(1.5) and one[4] == pytest.approx(1.0)


@pytest.mark.skipif(not MODEL.exists(), reason="shipped model sheet2synth/reader/models/reader.pt missing")
def test_shipped_model_on_rendered_chunk():
    model = net.load(str(MODEL))
    meta = model.meta
    for k in ("class_names", "mask_names", "thresholds", "src_interline", "net_interline", "config"):
        assert k in meta
    assert len(meta["thresholds"]) == len(meta["class_names"])
    assert MODEL.stat().st_size < 40e6
    img, heads = _chunk(2200)
    net.infer(model, img)                                   # warm-up
    t = time.perf_counter()
    res = net.infer(model, img)
    dt = time.perf_counter() - t
    _check_result(res, img, meta["class_names"], meta["mask_names"])
    assert dt < 5.0                                         # ~0.6 s on the dev laptop; lenient for slow CPUs
    # the staff lines are found
    st = res["masks"]["staff_line"]
    top = int(8.5 * 20)                                     # the first staff line (see _chunk)
    on_line = st[top, 200:2000].mean()
    between = st[top + 10, 200:2000].mean()
    assert on_line > 128 > between
    # most drawn noteheads are detected as noteheads near their centres
    nh = [o for o in res["objects"] if o[1].startswith("notehead_")]
    found = sum(any(abs(o[2] - x) < 6 and abs(o[3] - y) < 6 for o in nh) for x, y in heads)
    assert found >= 0.8 * len(heads)
