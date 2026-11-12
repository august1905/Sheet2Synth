"""Draw clef / key signature / time signature with the Bravura (SMuFL) font,
and detect whether a staff already starts with a clef."""
import os
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont

FONT_PATH = os.path.join(os.path.dirname(__file__), "assets", "Bravura.otf")

G_CLEF, F_CLEF = "\uE050", "\uE062"
FLAT, SHARP = "\uE260", "\uE262"
TIME_DIGITS = [chr(0xE080 + i) for i in range(10)]

# key-signature steps (0 = bottom line, 1 step = half a space) for treble clef
SHARP_STEPS_T = [8, 5, 9, 6, 3, 7, 4]
FLAT_STEPS_T = [4, 7, 3, 6, 2, 5, 1]

KEY_NAMES = {
    "C": 0, "G": 1, "D": 2, "A": 3, "E": 4, "B": 5, "F#": 6, "C#": 7,
    "F": -1, "BB": -2, "EB": -3, "AB": -4, "DB": -5, "GB": -6, "CB": -7,
}


def parse_key(key):
    """'Eb', 'eb major', 'Cm', '-3', '3' -> number of sharps (neg = flats)."""
    if key is None:
        return None
    k = str(key).strip()
    try:
        return int(k)
    except ValueError:
        pass
    k = k.replace("major", "").replace("maj", "").strip()
    minor = k.endswith("m") or "minor" in k
    k = k.replace("minor", "").rstrip("m").strip()
    k = k[0].upper() + k[1:].replace("b", "B").replace("♭", "B").replace("♯", "#") if k else "C"
    n = KEY_NAMES.get(k.upper())
    if n is None:
        raise ValueError(f"Unknown key: {key}")
    return n - 3 if minor else n  # relative major


def _font(px):
    return ImageFont.truetype(FONT_PATH, size=int(round(px)))


def _glyph(draw, font, ch, x, y_origin):
    """Draw SMuFL glyph with its origin (baseline, left) at (x, y_origin)."""
    asc, _ = font.getmetrics()
    draw.text((x, y_origin - asc), ch, font=font, fill=0)
    return font.getlength(ch)


def render_staff_prefix(S, clef="treble", fifths=0, time=None, lw=None):
    """Return a grayscale image of one staff (lines + clef + key + time).
    Top staff line is at row `top` (returned); spacing S px."""
    S = float(S)
    lw = lw or max(1, int(round(S / 10)))
    top = int(round(4 * S))
    h = int(round(top + 4 * S + 4 * S))
    w = int(round(14 * S))
    img = Image.new("L", (w, h), 255)
    d = ImageDraw.Draw(img)
    f = _font(4 * S)  # SMuFL: em = 4 staff spaces

    def y_of(step):  # step 0 = bottom line
        return top + 4 * S - step * S / 2

    x = 0.6 * S
    if clef == "bass":
        x += _glyph(d, f, F_CLEF, x, y_of(6))
        off = -2
    else:
        x += _glyph(d, f, G_CLEF, x, y_of(2))
        off = 0
    x += 0.6 * S
    if fifths:
        steps = SHARP_STEPS_T if fifths > 0 else FLAT_STEPS_T
        ch = SHARP if fifths > 0 else FLAT
        for st in steps[: abs(fifths)]:
            x += _glyph(d, f, ch, x, y_of(st + off)) + 0.15 * S
        x += 0.5 * S
    if time:
        num, den = time
        wnum = sum(f.getlength(TIME_DIGITS[int(c)]) for c in str(num))
        wden = sum(f.getlength(TIME_DIGITS[int(c)]) for c in str(den))
        wt = max(wnum, wden)
        xx = x + (wt - wnum) / 2
        for c in str(num):
            xx += _glyph(d, f, TIME_DIGITS[int(c)], xx, y_of(6))
        xx = x + (wt - wden) / 2
        for c in str(den):
            xx += _glyph(d, f, TIME_DIGITS[int(c)], xx, y_of(2))
        x += wt + 0.6 * S
    x += 0.8 * S
    w = int(np.ceil(x))
    for i in range(5):
        y = int(round(top + i * S))
        d.rectangle([0, y - lw // 2, w, y - lw // 2 + lw - 1], fill=0)
    return np.array(img)[:, :w], top


def build_prefix(canon_h, staff_tops, S, clefs, fifths, time):
    """Prefix block for a canonical system image (all staves), with a system
    start line on the left."""
    blocks = [render_staff_prefix(S, c, fifths, time) for c in clefs]
    w = max(b.shape[1] for b, _ in blocks)
    out = np.full((canon_h, w), 255, np.uint8)
    for (b, btop), ytop in zip(blocks, staff_tops):
        y0 = int(round(ytop - btop))
        sy0, dy0 = max(0, -y0), max(0, y0)
        hh = min(b.shape[0] - sy0, canon_h - dy0)
        sub = b[sy0:sy0 + hh]
        # extend staff lines across full prefix width
        region = out[dy0:dy0 + hh, : sub.shape[1]]
        np.minimum(region, sub, out=region)
        for i in range(5):
            y = int(round(ytop + i * S))
            lw = max(1, int(round(S / 10)))
            out[y - lw // 2: y - lw // 2 + lw, :] = 0
    lw = max(2, int(round(S / 8)))
    out[int(staff_tops[0]): int(staff_tops[-1] + 4 * S) + 1, 0:lw] = 0
    return out


_TEMPLATES = {}


def _no_lines(img, S):
    """Ink mask with long horizontal lines (staff lines) removed."""
    ink = (img < 128).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (max(3, int(2.5 * S)), 1))
    lines = cv2.morphologyEx(ink, cv2.MORPH_OPEN, k)
    rest = ink & (1 - lines)
    rest = cv2.morphologyEx(rest, cv2.MORPH_CLOSE, np.ones((3, 1), np.uint8))
    return rest.astype(np.float32)


def _clef_templates(S):
    key = int(round(S))
    if key not in _TEMPLATES:
        ts = []
        for clef in ("treble", "bass"):
            img, top = render_staff_prefix(S, clef, 0, None)
            x1 = int(3.6 * S) if clef == "treble" else int(4.2 * S)
            g = _no_lines(img, S)[int(top - 2 * S): int(top + 6.5 * S), int(0.3 * S): x1]
            ts.append((clef, cv2.GaussianBlur(g, (0, 0), S / 8)))
        _TEMPLATES[key] = ts
    return _TEMPLATES[key]


def detect_clef(canon, staff_top, S, x_span=None):
    """('treble'|'bass'|None, score) for the start of a staff in a canonical
    image (0 = ink, 255 = paper)."""
    x_span = x_span or int(9 * S)
    y0 = int(max(0, staff_top - 3 * S))
    y1 = int(min(canon.shape[0], staff_top + 7.5 * S))
    region = cv2.GaussianBlur(_no_lines(canon[y0:y1, :x_span], S), (0, 0), S / 8)
    best = (None, 0.0)
    for clef, tpl in _clef_templates(S):
        for sc in (0.85, 1.0, 1.15):
            t = cv2.resize(tpl, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
            if t.shape[0] > region.shape[0] or t.shape[1] > region.shape[1]:
                continue
            r = cv2.matchTemplate(region, t, cv2.TM_CCOEFF_NORMED)
            # ignore windows with too little ink (flat paper gives bogus scores)
            ink = cv2.boxFilter(region, -1, (t.shape[1], t.shape[0]), normalize=False)
            hy, hx = t.shape[0] // 2, t.shape[1] // 2
            ink = ink[hy:hy + r.shape[0], hx:hx + r.shape[1]]
            r = np.where(np.isfinite(r) & (ink >= 0.5 * float(t.sum())), r, 0)
            m = float(r.max())
            if m > best[1]:
                best = (clef, m)
    return best
