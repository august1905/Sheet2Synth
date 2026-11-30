"""Sheet-music files as input.

- PDF / image pages -> system images for Audiveris: rendered or scaled so the
  staff interline is ~20 px (Audiveris' sweet spot, = video.CANON_S), uneven
  lighting flattened, skew and page curl straightened, cut into systems.
- MusicXML and MIDI -> the same score notes / measures score.stitch() makes from
  OMR chunks (quarter-note beats), with no OMR at all.
- MIDI: the input re-written with Right Hand / Left Hand tracks, exact timing.
"""
import os
import re
import shutil
import zipfile

import cv2
import numpy as np

from . import video

PDF_EXTS = (".pdf",)
IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp")
MUSICXML_EXTS = (".musicxml", ".xml", ".mxl")
MIDI_EXTS = (".mid", ".midi")
AUDIO_EXTS = (".mp3", ".wav", ".m4a", ".flac", ".ogg", ".opus", ".aac")

PROBE_DPI = 150      # first render of a PDF page, to measure its staff size
FALLBACK_DPI = 300   # no staff found at the probe: a usual engraving at 300 dpi is ~20 px
MAX_PAGE_PX = 7000   # never render / scale a page beyond this (long side)
GRID = 24            # MIDI input: note times snap to 1/24 beat (32nds and triplets)


# ================================================================ pages
class PageSource:
    """One page of the input: `gray` at its native (image) or probe (PDF)
    resolution; `render(dpi)` re-renders a PDF page (None for images)."""

    def __init__(self, label, gray, render=None, dpi=None):
        self.label, self.gray, self.render, self.dpi = label, gray, render, dpi


class Page:
    def __init__(self, img, systems, boxes, staves, interline, angle, scale):
        self.img = img            # normalized grayscale page (ink 0, paper 255)
        self.systems = systems    # video.group_systems() groups on img
        self.boxes = boxes        # (y0, y1, x0, x1) crop of each system
        self.staves = staves
        self.interline = interline  # staff spacing found before scaling (px), or None
        self.angle = angle        # skew corrected (degrees)
        self.scale = scale

    def crops(self):
        return [self.img[y0:y1, x0:x1] for y0, y1, x0, x1 in self.boxes]


def _pdf_document(path):
    import pypdfium2 as pdfium
    with open(path, "rb") as f:   # bytes: pdfium can't open every non-ASCII path itself
        data = f.read()
    try:
        return pdfium.PdfDocument(data)
    except Exception as e:  # noqa: BLE001  (PdfiumError: encrypted, damaged, not a PDF)
        raise ValueError(f"cannot read the PDF {os.path.basename(path)} ({e})") from None


def _image_frames(path):
    """Grayscale pages of an image file (a multi-page TIFF gives several),
    EXIF-rotated, transparency on white."""
    from PIL import Image, ImageOps, ImageSequence
    try:
        im = Image.open(path)
    except Exception as e:  # noqa: BLE001
        raise ValueError(f"cannot read the image {os.path.basename(path)} ({e})") from None
    out = []
    with im:
        for k, fr in enumerate(ImageSequence.Iterator(im)):
            fr = fr.copy()
            if k == 0:
                fr = ImageOps.exif_transpose(fr)
            out.append(_to_gray(fr))
    return out


def _to_gray(fr):
    from PIL import Image
    if fr.mode in ("I;16", "I;16B", "I;16L", "I", "F"):
        a = np.asarray(fr, np.float32)
        lo, hi = float(a.min()), float(a.max())
        return np.clip(np.round((a - lo) * (255.0 / max(1e-6, hi - lo))), 0, 255).astype(np.uint8)
    if fr.mode in ("RGBA", "LA", "PA") or (fr.mode == "P" and "transparency" in fr.info):
        fr = fr.convert("RGBA")
        bg = Image.new("RGBA", fr.size, (255, 255, 255, 255))
        fr = Image.alpha_composite(bg, fr)
    return np.asarray(fr.convert("L"), np.uint8).copy()


def count_pages(paths):
    n = 0
    for p in paths:
        if p.lower().endswith(PDF_EXTS):
            doc = _pdf_document(p)
            n += len(doc)
            doc.close()
        else:
            n += max(1, _frame_count(p))
    return n


def _frame_count(path):
    from PIL import Image
    try:
        with Image.open(path) as im:
            return int(getattr(im, "n_frames", 1) or 1)
    except Exception:  # noqa: BLE001
        return 1


def iter_pages(paths, check=None):
    """PageSource per page, in order (PDF pages, then each image / TIFF frame)."""
    for path in paths:
        name = os.path.basename(path)
        if path.lower().endswith(PDF_EXTS):
            doc = _pdf_document(path)
            try:
                n = len(doc)
                for i in range(n):
                    if check:
                        check()
                    page = doc[i]
                    w_pt, h_pt = page.get_size()

                    def render(dpi, page=page, w_pt=w_pt, h_pt=h_pt):
                        dpi = min(dpi, MAX_PAGE_PX * 72.0 / max(1.0, w_pt, h_pt))
                        bm = page.render(scale=dpi / 72.0, grayscale=True)
                        a = np.asarray(bm.to_numpy())
                        a = a.reshape(a.shape[0], a.shape[1], -1)[..., 0]
                        return np.ascontiguousarray(a, np.uint8)
                    label = f"{name} p.{i + 1}" if n > 1 else name
                    yield PageSource(label, render(PROBE_DPI), render, PROBE_DPI)
                    page.close()
            finally:
                doc.close()
        else:
            frames = _image_frames(path)
            for i, g in enumerate(frames):
                if check:
                    check()
                yield PageSource(f"{name} p.{i + 1}" if len(frames) > 1 else name, g)


def flatten_light(gray, min_spread=25):
    """Divide out uneven lighting (photos: shadows, a lamp's falloff, a dark
    table around the page). A page lit evenly is returned unchanged."""
    h, w = gray.shape
    f = 0.25
    small = cv2.resize(gray, (max(1, int(w * f)), max(1, int(h * f))), interpolation=cv2.INTER_AREA)
    k = max(5, (min(small.shape) // 30) | 1)
    bg = cv2.dilate(small, np.ones((k, k), np.uint8))    # paper wins over ink strokes
    bg = cv2.blur(bg, (k, k))
    lo, hi = np.percentile(bg, (2, 98))
    if hi - lo < min_spread:
        return gray
    bg = cv2.resize(bg, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    out = gray.astype(np.float32) * (255.0 / np.maximum(bg, 1.0))
    return np.clip(out, 0, 255).astype(np.uint8)


def whiten(g):
    """Ink to black, paper to white. The paper level is the paper's median less
    2.5x its grain, so a photo's grey, grainy paper turns white too (Audiveris
    found no staff lines in such a system: "No regularly spaced lines found");
    a clean page is only contrast-stretched."""
    s = g[::2, ::2].astype(np.float32)
    ink, mid = float(np.percentile(s, 0.5)), float(np.median(s))
    if mid - ink < 60:   # hardly any contrast (blank page): as the video path does
        return video.normalize(g, video.levels(g))
    pap = s[s > (ink + mid) / 2]
    paper = float(np.median(pap))
    grain = 1.4826 * float(np.median(np.abs(pap - paper)))
    hi = max(ink + 60.0, paper - 2.5 * grain)
    return np.clip((g.astype(np.float32) - ink) * (255.0 / (hi - ink)), 0, 255).astype(np.uint8)


def skew_angle(dark, max_deg=6.0):
    """Rotation (degrees, cv2 sign) that makes the staff lines horizontal: the
    angle whose horizontal ink profile is sharpest. 0.0 if under 0.05 deg."""
    h, w = dark.shape
    f = min(1.0, 1200.0 / max(h, w))
    small = cv2.resize(dark.astype(np.float32), (max(8, int(w * f)), max(8, int(h * f))),
                       interpolation=cv2.INTER_AREA)
    if small.mean() < 1e-4:
        return 0.0
    hh, ww = small.shape

    def sharp(a):
        M = cv2.getRotationMatrix2D((ww / 2.0, hh / 2.0), float(a), 1.0)
        r = cv2.warpAffine(small, M, (ww, hh), flags=cv2.INTER_LINEAR, borderValue=0)
        p = r.sum(1)
        return float(np.sum(np.diff(p) ** 2))

    best = max(np.arange(-max_deg, max_deg + 1e-9, 0.5), key=sharp)
    for step in (0.1, 0.02):
        best = max(np.arange(best - 5 * step, best + 5 * step + 1e-9, step), key=sharp)
    best = float(round(best, 2))
    return best if abs(best) >= 0.05 else 0.0


def rotate(gray, angle):
    """Rotate by `angle` degrees (cv2 sign), canvas enlarged, new area white."""
    h, w = gray.shape
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
    c, s = abs(M[0, 0]), abs(M[0, 1])
    nw, nh = int(round(h * s + w * c)), int(round(h * c + w * s))
    M[0, 2] += nw / 2.0 - w / 2.0
    M[1, 2] += nh / 2.0 - h / 2.0
    return cv2.warpAffine(gray, M, (nw, nh), flags=cv2.INTER_CUBIC, borderValue=255)


def _interline(staves):
    return float(np.median([s["S"] for s in staves])) if staves else None


DETECT_PX = 3500   # skew / curl / staves are found on the page at most this big


def _resize(g, f):
    if abs(f - 1.0) < 1e-3:
        return g
    return cv2.resize(g, (max(1, int(round(g.shape[1] * f))), max(1, int(round(g.shape[0] * f)))),
                      interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_CUBIC)


def _warp_like(img, warp, small_shape):
    """Apply a Dewarp found on a smaller copy of the page to `img`."""
    hs, ws = small_shape
    dy = warp.maps[1] - np.arange(hs, dtype=np.float32)[:, None]
    H, W = img.shape
    dyb = cv2.resize(dy, (W, H), interpolation=cv2.INTER_LINEAR) * (H / hs)
    X, Y = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    return cv2.remap(img, X, Y + dyb, cv2.INTER_LINEAR, borderValue=255)


def _scale_staff(s, fx, fy):
    return dict(s, ys=[y * fy for y in s["ys"]], top=s["top"] * fy, bot=s["bot"] * fy,
                S=s["S"] * fy, x0=int(round(s["x0"] * fx)), x1=int(round(s["x1"] * fx)),
                lw=max(1, int(round(s["lw"] * fy))))


def find_staves(g, n_staves=2):
    """video.find_staves on a page, made robust for photos: its line-spacing
    tolerance is tight, and noise or a beam touching a line can shift one line
    out of it at one scale but not another. Tries the page as is, at 0.8x and
    lightly blurred; keeps the reading with the most staves in systems.
    Returns (staves in g's coordinates, systems)."""
    best = None
    for k, v in enumerate((g, _resize(g, 0.8), cv2.GaussianBlur(g, (3, 3), 0))):
        st = video.find_staves(video.binarize(v))
        if v.shape != g.shape:
            st = [_scale_staff(s, g.shape[1] / v.shape[1], g.shape[0] / v.shape[0]) for s in st]
        sy = video.group_systems(st, n_staves) if st else []
        key = (sum(len(s) for s in sy), len(st), -k)
        if best is None or key > best[0]:
            best = (key, st, sy)
    return best[1], best[2]


def prepare_page(src, n_staves=2):
    """A PageSource -> Page at ~CANON_S px interline, straightened, with its
    systems found. Skew, curl and staves are found at the page's own (or the
    PDF probe's) resolution, where a noisy low-res photo still shows clean
    lines, and carried over to the final raster. No systems: none found."""
    native = src.gray
    d0 = min(1.0, DETECT_PX / max(native.shape))
    g = flatten_light(_resize(native, d0))
    dark = video.binarize(g)
    angle = skew_angle(dark)
    if angle:
        g = rotate(g, angle)
        dark = video.binarize(g)
    staves, systems = find_staves(g, n_staves)
    warp = video.Dewarp(dark)        # page curl / wavy lines (photos of a book)
    if warp.maps is not None:
        st2, sy2 = find_staves(warp.apply(g), n_staves)
        if sum(len(s) for s in sy2) >= sum(len(s) for s in systems):
            staves = st2
        else:
            warp = None
    else:
        warp = None
    S = _interline(staves)            # at detection resolution
    if src.render is not None:        # PDF: render again at the resolution that gives 20 px
        dpi = src.dpi * video.CANON_S / S if S else FALLBACK_DPI
        big = src.render(dpi)
        interline, scale = (S / d0 if S else None), dpi / src.dpi
        big = flatten_light(big)
    else:
        interline = S / d0 if S else None
        f = video.CANON_S / interline if interline else 1.0
        f = min(f, MAX_PAGE_PX / max(native.shape))
        big = flatten_light(native) if abs(f - 1.0) < 0.03 else flatten_light(_resize(native, f))
        scale = f if abs(f - 1.0) >= 0.03 else 1.0
    if angle:
        big = rotate(big, angle)
    if warp is not None:
        big = _warp_like(big, warp, g.shape)
    fx, fy = big.shape[1] / g.shape[1], big.shape[0] / g.shape[0]
    staves = [_scale_staff(s, fx, fy) for s in staves]
    norm = whiten(big)
    systems = video.group_systems(staves, n_staves) if staves else []
    boxes = system_boxes(systems, norm.shape)
    return Page(norm, systems, boxes, staves, interline, angle, scale)


def system_boxes(systems, shape):
    """Crop rectangle of each system: the margins the video chunks have (8.5
    spaces above, 6.5 below), never past half way to the next system."""
    h, w = shape
    out = []
    for j, sy in enumerate(systems):
        S = float(np.mean([s["S"] for s in sy]))
        top, bot = sy[0]["top"], sy[-1]["bot"]
        up = top - video.MARGIN_TOP * S
        if j:
            up = max(up, (systems[j - 1][-1]["bot"] + top) / 2)
        lo = bot + video.MARGIN_BOT * S
        if j + 1 < len(systems):
            lo = min(lo, (bot + systems[j + 1][0]["top"]) / 2)
        x0 = min(s["x0"] for s in sy) - 3.0 * S   # the brace / bracket left of the staves
        x1 = max(s["x1"] for s in sy) + 1.0 * S
        y0, y1 = int(max(0, np.floor(up))), int(min(h, np.ceil(lo)))
        x0, x1 = int(max(0, np.floor(x0))), int(min(w, np.ceil(x1)))
        if y1 - y0 > 4 * S and x1 - x0 > 10 * S:
            out.append((y0, y1, x0, x1))
    return out


def page_thumbnail(img, width=640, aspect=0.625):
    """The top of a page (title and first systems), `width` px wide."""
    ink = (img < 128).mean(1) > 0.002
    rows = np.where(ink)[0]
    y0 = max(0, int(rows[0]) - 20) if len(rows) else 0
    cols = np.where((img < 128).mean(0) > 0.002)[0]
    x0, x1 = (max(0, int(cols[0]) - 20), min(img.shape[1], int(cols[-1]) + 21)) if len(cols) else (0, img.shape[1])
    crop = img[y0:y0 + int((x1 - x0) * aspect), x0:x1]
    h, w = crop.shape[:2]
    return cv2.resize(crop, (width, max(1, int(round(h * width / w)))), interpolation=cv2.INTER_AREA)


# ================================================================ MusicXML
R_NAME = re.compile(r"(?i)\b(right|rh|r\.\s*h\.?|treble|upper|droite|rechts|destra|mano destra|m\.d\.)\b")
L_NAME = re.compile(r"(?i)\b(left|lh|l\.\s*h\.?|bass|lower|gauche|links|sinistra|mano sinistra|m\.s\.)\b")
GENERIC_TITLES = {"", "untitled", "untitled score", "title", "music21 fragment", "score"}


def _name_hand(*names):
    for n in names:
        n = str(n or "")
        r, l_ = bool(R_NAME.search(n)), bool(L_NAME.search(n))
        if r != l_:
            return "R" if r else "L"
    return None


def read_musicxml(path, split=60, expand_repeats=False, log=print):
    """Score notes straight from a MusicXML file (no OMR). Returns a dict:
    notes [{start, dur, pitch, hand, measure}] and measures [{start, len,
    chords, chunk, nominal}] in quarter-note beats, key_fifths, time,
    tempos [(beat, quarter bpm)] from the score's metronome / <sound tempo>
    marks, title (or None), parts (names) and hands (how they were assigned)."""
    from music21 import converter, harmony, key, meter, stream, tempo
    try:
        sc = converter.parse(path)
    except Exception as e:  # noqa: BLE001
        raise ValueError(f"cannot read the MusicXML file {os.path.basename(path)} ({e})") from None
    if not hasattr(sc, "parts"):
        raise ValueError(f"{os.path.basename(path)} holds no score")
    if expand_repeats:
        try:
            sc = sc.expandRepeats()
        except Exception as e:  # noqa: BLE001
            log(f"repeats not expanded ({type(e).__name__}: {e})")
    parts = list(sc.parts)
    if not parts:
        raise ValueError(f"{os.path.basename(path)} has no parts")

    # staves -> hands: the staves of a multi-staff part (piano) are upper = R,
    # lower = L; separate one-staff parts go by name, else two of them are a
    # grand staff, else every note is split at `split`
    groups = {}
    for i, p in enumerate(parts):
        m = re.match(r"(.+)-Staff(\d+)$", str(p.id))
        groups.setdefault(m.group(1) if (isinstance(p, stream.PartStaff) and m) else f"#{i}", []).append(i)
    hand_of = {}
    singles = [g for g in groups.values() if len(g) == 1]
    for g in groups.values():
        if len(g) > 1:
            for k, i in enumerate(g):
                hand_of[i] = "R" if k == 0 else "L"
        else:
            hand_of[g[0]] = _name_hand(parts[g[0]].partName, parts[g[0]].partAbbreviation,
                                       parts[g[0]].id)
    if len(groups) == 2 and len(singles) == 2 and not any(hand_of[g[0]] for g in singles):
        hand_of[singles[0][0]], hand_of[singles[1][0]] = "R", "L"

    # bars: per index, the longest any part fills (a part short of rests
    # doesn't shift the others), the time signature in effect
    per_part = [list(p.getElementsByClass(stream.Measure)) for p in parts]
    n_meas = max(len(x) for x in per_part)
    if not n_meas:
        raise ValueError(f"{os.path.basename(path)} has no measures")
    first_ts = first_key = None
    for el in sc.recurse().getElementsByClass(meter.TimeSignature):
        first_ts = (el.numerator, el.denominator)
        break
    for el in sc.recurse().getElementsByClass(key.KeySignature):
        first_key = el.sharps
        break
    lens, nominal, cur = [], [], first_ts
    for i in range(n_meas):
        ms = [pm[i] for pm in per_part if i < len(pm)]
        for m in ms:
            for t in m.getElementsByClass(meter.TimeSignature):
                cur = (t.numerator, t.denominator)
                break
        L = max(float(m.duration.quarterLength) for m in ms)
        nom = 4.0 * cur[0] / cur[1] if cur else None
        lens.append(L if L > 1e-6 else (nom or 4.0))
        nominal.append(nom)
    # a pickup bar is right-aligned in a whole bar (as the OMR path does), so
    # the MIDI's bar lines fall where the sheet's do
    shift = 0.0
    if n_meas > 1 and nominal[0] and lens[0] < nominal[0] - 1e-6:
        shift = nominal[0] - lens[0]
        lens[0] = nominal[0]
    starts = np.concatenate([[0.0], np.cumsum(lens)[:-1]]).tolist()

    raw, chords, tempos = [], {}, {}
    for pi, (p, pm) in enumerate(zip(parts, per_part)):
        for i, m in enumerate(pm):
            base = starts[i] + (shift if i == 0 else 0.0)
            for el in m.recurse().notes:
                off = float(el.getOffsetInHierarchy(m))
                if isinstance(el, harmony.ChordSymbol):
                    if not isinstance(el, harmony.NoChord) and el.figure:
                        chords.setdefault(i, {}).setdefault(round(off + (shift if i == 0 else 0.0), 4), el.figure)
                    continue
                ps = list(el.pitches) if hasattr(el, "pitches") else []
                if not ps:
                    continue
                dur = float(el.quarterLength)
                grace = el.duration.isGrace or dur <= 0
                for pch in ps:
                    tie = el.getTie(pch) if hasattr(el, "getTie") else el.tie
                    raw.append({"part": pi, "start": base + off, "dur": dur, "pitch": int(pch.midi),
                                "grace": grace, "tie": tie.type if tie is not None else None})
            for t in m.recurse().getElementsByClass(tempo.MetronomeMark):
                try:
                    q = t.getQuarterBPM()
                except Exception:  # noqa: BLE001
                    q = None
                if q and q > 0 and not getattr(t, "numberImplicit", False):
                    tempos.setdefault(round(base + float(t.getOffsetInHierarchy(m)), 4), float(q))

    notes = _merge_ties(raw)
    measures = [{"start": s, "len": L, "chords": sorted(chords.get(i, {}).items()),
                 "chunk": 0, "nominal": nom} for i, (s, L, nom) in enumerate(zip(starts, lens, nominal))]
    st = np.array(starts)
    for n in notes:
        n["hand"] = hand_of.get(n.pop("part")) or ("R" if n["pitch"] >= split else "L")
        n["measure"] = int(np.clip(np.searchsorted(st, n["start"] + 1e-6) - 1, 0, len(st) - 1))
    notes.sort(key=lambda n: (n["start"], n["pitch"]))
    title = None
    md = sc.metadata
    if md is not None:
        for t in (md.title, md.movementName):
            if t and str(t).strip().lower() not in GENERIC_TITLES \
                    and not str(t).lower().endswith(MUSICXML_EXTS):
                title = str(t).strip()
                break
    names = [str(p.partName or p.id) for p in parts]
    how = ", ".join(f"{nm}: {hand_of.get(i) or 'split at ' + str(split)}" for i, nm in enumerate(names))
    return {"notes": notes, "measures": measures, "key_fifths": first_key,
            "time": first_ts, "tempos": sorted(tempos.items()), "title": title,
            "parts": names, "hands": how, "pickup_shift": shift}


def _merge_ties(raw):
    """Tied notes -> one held note (per part and pitch); grace notes get a short
    slot just before their main note, as score.stitch does."""
    raw = sorted(raw, key=lambda x: (x["start"], 0 if x["grace"] else 1))
    out, open_ = [], {}
    for x in raw:
        k = (x["part"], x["pitch"])
        if x["grace"]:
            out.append({"part": x["part"], "start": max(0.0, x["start"] - 0.125), "dur": 0.125,
                        "pitch": x["pitch"]})
            continue
        held = open_.get(k)
        if held is not None and x["tie"] in ("stop", "continue") \
                and abs(held["start"] + held["dur"] - x["start"]) < 1e-3:
            held["dur"] += x["dur"]
            if x["tie"] == "stop":
                open_.pop(k)
            continue
        n = {"part": x["part"], "start": x["start"], "dur": max(0.05, x["dur"]), "pitch": x["pitch"]}
        out.append(n)
        if x["tie"] in ("start", "continue"):
            open_[k] = n
        else:
            open_.pop(k, None)
    return out


def copy_musicxml(src, dst):
    """score.musicxml = the input itself (uncompressed if it was .mxl)."""
    if not src.lower().endswith(".mxl"):
        shutil.copyfile(src, dst)
        return
    with zipfile.ZipFile(src) as z:
        root = None
        try:
            import xml.etree.ElementTree as ET
            c = ET.fromstring(z.read("META-INF/container.xml"))
            for el in c.iter():
                if el.tag.endswith("rootfile") and el.get("full-path"):
                    root = el.get("full-path")
                    break
        except (KeyError, Exception):  # noqa: BLE001
            root = None
        if root is None:
            root = next(n for n in z.namelist() if n.lower().endswith((".xml", ".musicxml"))
                        and not n.startswith("META-INF"))
        with open(dst, "wb") as f:
            f.write(z.read(root))


# ================================================================ MIDI
def read_midi(path, split=60, time_sig=None):
    """Score notes from a MIDI file: beats = ticks / ticks_per_beat, snapped to
    1/24 beat; hands by track (or channel) names, else two note tracks = upper
    (higher) / lower, else split at `split`. Keeps the raw events for
    write_hands_midi(). time_sig: used when the file has none."""
    import mido
    try:
        mf = mido.MidiFile(path, clip=True)
    except Exception as e:  # noqa: BLE001
        raise ValueError(f"cannot read the MIDI file {os.path.basename(path)} ({e})") from None
    tpb = mf.ticks_per_beat
    tempos, sigs, keys, ccs, raw = [], [], [], [], []
    names = {}
    for ti, tr in enumerate(mf.tracks):
        tick, opened = 0, {}
        for msg in tr:
            tick += msg.time
            t = msg.type
            if t == "set_tempo":
                tempos.append((tick, msg.tempo))
            elif t == "time_signature":
                sigs.append((tick, msg.numerator, msg.denominator))
            elif t == "key_signature":
                keys.append((tick, msg.key))
            elif t in ("track_name", "instrument_name") and msg.name.strip():
                names.setdefault(ti, msg.name.strip())
            elif t == "control_change" and msg.control in (64, 66, 67):
                ccs.append((tick, msg.control, msg.value))
            elif t == "note_on" and msg.velocity > 0:
                opened.setdefault((msg.channel, msg.note), []).append((tick, msg.velocity))
            elif t in ("note_off", "note_on"):
                q = opened.get((msg.channel, msg.note))
                if q:
                    on, vel = q.pop(0)
                    raw.append({"track": ti, "ch": msg.channel, "pitch": msg.note,
                                "on": on, "off": max(tick, on), "vel": vel})
        end = tick
        for (ch, p), q in opened.items():   # never released: hold to the track end
            for on, vel in q:
                raw.append({"track": ti, "ch": ch, "pitch": p, "on": on, "off": max(end, on + 1), "vel": vel})
    drums = [x for x in raw if x["ch"] == 9]
    if len(drums) < len(raw):
        raw = [x for x in raw if x["ch"] != 9]   # GM percussion is not piano music
    if not raw:
        raise ValueError(f"{os.path.basename(path)} has no notes")
    raw.sort(key=lambda x: (x["on"], x["pitch"]))

    # hands
    grp = {}
    for x in raw:
        grp.setdefault((x["track"], x["ch"]), []).append(x)
    by_name = {g: _name_hand(names.get(g[0])) for g in grp}
    if len(grp) == 2 and not any(by_name.values()):
        hi, lo = sorted(grp, key=lambda g: -np.mean([x["pitch"] for x in grp[g]]))
        by_name = {hi: "R", lo: "L"}
    for g, xs in grp.items():
        for x in xs:
            x["hand"] = by_name.get(g) or ("R" if x["pitch"] >= split else "L")
    how = "; ".join(f"track {g[0] + 1}" + (f" ({names[g[0]]})" if g[0] in names else "")
                    + f" ch {g[1] + 1}: {by_name.get(g) or 'split at ' + str(split)}" for g in sorted(grp))

    # score notes (beats)
    q = lambda tk: snap(tk / tpb)  # noqa: E731
    notes = []
    for x in raw:
        a, b = q(x["on"]), q(x["off"])
        notes.append({"start": a, "dur": max(1.0 / GRID, b - a), "pitch": x["pitch"],
                      "hand": x["hand"], "vel": x["vel"]})
    # bars from the time signatures (a change mid-bar closes that bar)
    sigs = sorted({t: (a, b) for t, a, b in sorted(sigs)}.items())
    if not sigs or sigs[0][0] > 0:
        sigs.insert(0, (0, tuple(time_sig) if time_sig else (4, 4)))
    end = max(n["start"] + n["dur"] for n in notes)
    measures, pos, k, weight = [], 0.0, 0, {}
    while pos < end - 1e-6:
        while k + 1 < len(sigs) and sigs[k + 1][0] / tpb <= pos + 1e-6:
            k += 1
        a, b = sigs[k][1]
        nom = 4.0 * a / b
        L = nom
        if k + 1 < len(sigs) and sigs[k + 1][0] / tpb < pos + nom - 1e-6:
            L = sigs[k + 1][0] / tpb - pos
        measures.append({"start": pos, "len": L, "chords": [], "chunk": 0, "nominal": nom})
        weight[(a, b)] = weight.get((a, b), 0.0) + L
        pos += L
    # the piece's time signature: the one most of it is in (not a lead-in bar's)
    main_sig = max(weight, key=weight.get) if weight else sigs[0][1]
    st = np.array([m["start"] for m in measures])
    for n in notes:
        n["measure"] = int(np.clip(np.searchsorted(st, n["start"] + 1e-6) - 1, 0, len(st) - 1))
    # tempo map in beats; the representative tempo = the one most beats are played at
    tm = sorted({t: v for t, v in sorted(tempos)}.items()) or [(0, 500000)]
    if tm[0][0] > 0:
        tm.insert(0, (0, 500000))
    tmap = [(t / tpb, round(float(mido.tempo2bpm(v)), 3)) for t, v in tm]
    beats = np.arange(0.0, max(1.0, end), 1.0)
    tb = np.array([b for b, _ in tmap])
    bpm_at = np.array([v for _, v in tmap])[np.clip(np.searchsorted(tb, beats, side="right") - 1, 0, len(tb) - 1)]
    fifths = None
    if keys:
        from . import prefix
        try:
            fifths = prefix.parse_key(keys[0][1])
        except (ValueError, IndexError):
            fifths = None
    return {"notes": notes, "measures": measures, "key_fifths": fifths,
            "time": main_sig, "tempos": tmap, "bpm": float(np.median(bpm_at)),
            "hands": how, "tpb": tpb, "raw": raw, "tempo_events": tm,
            "sig_events": [(t, a, b) for t, (a, b) in sigs], "key_events": sorted(keys),
            "cc_events": sorted(set(ccs))}


def snap(b, tol=1.0 / 16):
    """A MIDI time (beats) on the score grid: a 16th or 8th-triplet position
    when it is within 1/16 beat of one (a played note a little early or late),
    else the nearest 1/24 beat (32nds, 16th triplets)."""
    base = np.floor(b)
    f = b - base
    cand = [k / 4 for k in range(5)] + [1 / 3, 2 / 3]
    c = min(cand, key=lambda x: abs(x - f))
    if abs(c - f) <= tol:
        return float(base + c)
    return float(round(b * GRID) / GRID)


def write_hands_midi(m, path, program=0):
    """The input MIDI re-written for Synthesia: a tempo track (its tempo map,
    time and key signatures) + Right Hand / Left Hand tracks with its notes,
    velocities and pedal at exactly their original ticks."""
    import mido
    mf = mido.MidiFile(ticks_per_beat=m["tpb"], type=1)
    t0 = [(0, 0, mido.MetaMessage("track_name", name="Tempo"))]
    t0 += [(t, 1, mido.MetaMessage("time_signature", numerator=a, denominator=b))
           for t, a, b in m["sig_events"]]
    seen = set()
    for t, k in m["key_events"]:
        if t not in seen:
            seen.add(t)
            try:
                t0.append((t, 2, mido.MetaMessage("key_signature", key=k)))
            except (ValueError, KeyError):
                pass
    t0 += [(t, 3, mido.MetaMessage("set_tempo", tempo=v)) for t, v in m["tempo_events"]]
    mf.tracks.append(_track(t0))
    for ch, (hand, name) in enumerate((("R", "Right Hand"), ("L", "Left Hand"))):
        ev = [(0, 0, mido.MetaMessage("track_name", name=name)),
              (0, 1, mido.Message("program_change", program=program, channel=ch))]
        ev += [(t, 2 if v < 64 else 3, mido.Message("control_change", control=c, value=v, channel=ch))
               for t, c, v in m["cc_events"]]
        by_p = {}
        for x in m["raw"]:
            if x["hand"] == hand:
                by_p.setdefault(x["pitch"], []).append([x["on"], x["off"], x["vel"]])
        for p, items in by_p.items():
            items.sort()
            keep = []
            for it in items:   # one key can't sound twice: merge same-tick strikes
                if keep and it[0] == keep[-1][0]:
                    keep[-1] = [it[0], max(it[1], keep[-1][1]), max(it[2], keep[-1][2])]
                else:
                    keep.append(it)
            for i, (a, b, v) in enumerate(keep):
                if i + 1 < len(keep):
                    b = min(b, keep[i + 1][0])   # released where the key is struck again
                b = max(b, a + 1)
                ev += [(a, 4, mido.Message("note_on", note=p, velocity=v, channel=ch)),
                       (b, 1, mido.Message("note_off", note=p, velocity=0, channel=ch))]
        mf.tracks.append(_track(ev))
    mf.save(path)


def _track(ev):
    import mido
    tr = mido.MidiTrack()
    last = 0
    for t, _, msg in sorted(ev, key=lambda e: (e[0], e[1])):
        tr.append(msg.copy(time=int(t) - last))
        last = int(t)
    tr.append(mido.MetaMessage("end_of_track", time=0))
    return tr


def midi_to_musicxml(mid_path, dst, fifths=None):
    """An editable score from the hands MIDI (music21 quantizes and notates it)."""
    from music21 import clef, converter, key, layout, stream
    sc = converter.parse(mid_path, quantizePost=True)
    parts = list(sc.parts)
    for p, (name, cl) in zip(parts, (("Right Hand", clef.TrebleClef), ("Left Hand", clef.BassClef))):
        p.partName = name
        ms = list(p.getElementsByClass(stream.Measure))
        if ms:
            for c in list(ms[0].recurse().getElementsByClass(clef.Clef)):
                c.activeSite.remove(c)
            ms[0].insert(0, cl())
            if fifths is not None:
                for k in list(ms[0].recurse().getElementsByClass(key.KeySignature)):
                    k.activeSite.remove(k)
                ms[0].insert(0, key.KeySignature(fifths))
    if len(parts) >= 2:
        sc.insert(0, layout.StaffGroup(parts[:2], name="Piano", symbol="brace", barTogether=True))
    sc.write("musicxml", fp=dst)
