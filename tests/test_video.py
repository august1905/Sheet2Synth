"""Staff detection on frames that mix sheet music with video footage (concert
video above a sheet-music strip). Regression: footage was taken for a staff,
paired with a real one, and cv2.resize crashed on an empty band."""
import numpy as np
import pytest

from sheet2synth import video


def staff(img, top, S, x0, x1, lw=2):
    for k in range(5):
        y = int(round(top + k * S))
        img[y:y + lw, x0:x1] = True


def frame():
    """1080p 'dark' mask: noisy footage with five bright-light stripes on top,
    a real grand staff (spacing 12 px) on white paper below."""
    rng = np.random.default_rng(0)
    d = np.zeros((1080, 1920), bool)
    d[:700] = rng.random((700, 1920)) < 0.65            # footage: mostly "ink"
    for k in range(5):                                  # stage-light stripes, 80 px apart
        d[160 + 80 * k: 163 + 80 * k, 300:1920] = True
    staff(d, 806, 12, 60, 1880)                          # real treble staff
    staff(d, 964, 12, 60, 1880)                          # real bass staff
    for x in range(120, 1860, 37):                       # a few notes / stems on the paper
        d[800:830, x:x + 2] = True
    return d


def test_footage_is_not_a_staff():
    st = video.find_staves(frame())
    assert [round(s["S"]) for s in st] == [12, 12]
    assert [round(s["top"]) for s in st] == [806, 964]


def test_systems_need_matching_spacing_and_no_overlap():
    a = {"top": 159, "bot": 480, "S": 80.0, "x0": 341, "x1": 1920}
    b = {"top": 393, "bot": 421, "S": 7.0, "x0": 428, "x1": 1014}   # inside a, other spacing
    c = {"top": 806, "bot": 854, "S": 12.0, "x0": 60, "x1": 1880}
    e = {"top": 964, "bot": 1012, "S": 12.0, "x0": 60, "x1": 1880}
    assert video.group_systems([a, b], 2) == []
    assert video.group_systems([a, b, c, e], 2) == [[c, e]]


def test_extract_survives_mixed_frames(tmp_path):
    """A degenerate system is skipped instead of crashing the whole run."""
    d = frame()
    norm = np.where(d, 0, 255).astype(np.uint8)
    layout = video.Layout(2, [9.0])
    narrow = [{"top": 806, "bot": 854, "S": 12.0, "x0": 100, "x1": 160, "ys": [], "lw": 2},
              {"top": 964, "bot": 1012, "S": 12.0, "x0": 100, "x1": 160, "ys": [], "lw": 2}]
    assert video.canonicalize(d, norm, narrow, None, None, layout) is None
    good = video.group_systems(video.find_staves(d), 2)[0]
    img = video.canonicalize(d, norm, good, None, None, layout)
    assert img is not None and img.shape[0] == layout.h


def test_dense_chords_under_a_staff_are_not_a_barrier():
    """Regression (Sunny, bars 7-9 and 50-55): a row of chords on ledger lines
    below the treble staff covers >30% of the width, was taken for a keyboard /
    frame border and the treble band was cut there: line 5 and every note below
    it vanished and OMR read three bars as one."""
    d = np.zeros((700, 1300), bool)
    staff(d, 453, 12, 70, 1220)                         # treble
    staff(d, 580, 12, 70, 1220)                         # bass
    for x in range(110, 1200, 26):                      # eighth-note chords hanging
        d[500:510, x:x + 13] = True                     # off the treble's line 5
    d[0:60, :] = True                                   # a real dark frame border on top
    norm = np.where(d, 0, 255).astype(np.uint8)
    sy = video.group_systems(video.find_staves(d), 2)[0]
    bar = video._barrier_rows(d, 50, 1230, 12.0, sy)
    assert not bar[440:640].any() and bar[:60].all()
    layout = video.Layout(2, [6.6])
    img = video.canonicalize(d, norm, sy, None, None, layout)
    lines = [y for y in range(img.shape[0]) if (img[y] < 160).mean() > 0.6]
    t0 = layout.tops[0]
    for k in range(5):                                  # all five treble lines survive
        assert any(abs(y - (t0 + 20 * k)) <= 2 for y in lines), k
    assert (img[int(t0 + 4 * 20) + 4:int(t0 + 4 * 20) + 20] < 160).any()  # the chords too


def _system(seed, W=2000, H=590):
    import cv2
    rng = np.random.default_rng(seed)
    img = np.full((H, W), 255, np.uint8)
    for top in (170, 380):
        for k in range(5):
            img[top + 20 * k:top + 20 * k + 2, 30:W - 10] = 0
    for i in range(70):
        x = 60 + i * 27 + int(rng.integers(0, 8))
        for top in (170, 380):
            y = top + int(rng.integers(-3, 12)) * 10
            cv2.ellipse(img, (x, y), (11, 8), -20, 0, 360, 0, -1)
            cv2.line(img, (x + 10, y), (x + 10, y - 60), 0, 2)
    return img


def test_a_system_seen_again_is_not_captured_twice():
    """Regression (Anomalie bars 15-17 twice in the MIDI): the same system came
    back nudged by a few px with its right edge cropped differently and scored
    0.918 < 0.93, so it was stitched in again. Different systems score < 0.5."""
    a = _system(1)
    b = np.full_like(a, 255)
    b[:, 4:] = a[:, :-4]
    b[:, -300:] = _system(9)[:, -300:]
    s = video.similarity(a, b)
    assert 0.86 < s < 0.93
    assert video.seen(b, [_system(2), a])
    assert not video.seen(_system(2), [a, _system(3)])


def _page_video(path, pages, secs=2.0, fps=10):
    """Synthetic page-turn video: each page is a list of (seed, dx) systems."""
    import cv2
    S = 12

    def draw(img, y0, seed, dx):
        rng = np.random.default_rng(seed)
        for top in (y0, y0 + 4 * S + 80):
            for k in range(5):
                cv2.line(img, (60 + dx, top + k * S), (1220 + dx, top + k * S), (0, 0, 0), 2)
        for x in (60, 350, 640, 930, 1220):
            cv2.line(img, (x + dx, y0), (x + dx, y0 + 8 * S + 80), (0, 0, 0), 2)
        for i in range(48):
            x = 90 + i * 23 + int(rng.integers(0, 6)) + dx
            for top in (y0, y0 + 4 * S + 80):
                y = int(top + int(rng.integers(-2, 10)) * S / 2)
                cv2.ellipse(img, (x, y), (7, 5), -20, 0, 360, (0, 0, 0), -1)
                cv2.line(img, (x + 6, y), (x + 6, y - 35), (0, 0, 0), 2)

    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (1280, 1080))
    for page in pages:
        img = np.full((1080, 1280, 3), 255, np.uint8)
        for j, (seed, dx) in enumerate(page):
            draw(img, 120 + 320 * j, seed, dx)
        for _ in range(int(secs * fps)):
            vw.write(img)
    vw.release()


@pytest.mark.parametrize("page2, want", [
    ([(1, 4), (4, 0), (5, 0)], 6),     # a chorus written out again: A' is new music
    ([(2, 3), (3, 0), (4, 0)], 4),     # the page moved up by one system: only D is new
])
def test_page_turn_keeps_repeated_music(tmp_path, page2, want):
    """Only the systems that continue the previous view in order are already
    captured; a look-alike of an earlier system on the next page is new."""
    path = tmp_path / "pages.mp4"
    _page_video(path, [[(1, 0), (2, 0), (3, 0)], page2])
    segs, _ = video.extract(str(path), 2, 0.5, log=lambda *a: None)
    assert len(segs) == want


def test_overlap_counts_only_the_continuation():
    sys_ = {k: _system(k) for k in range(1, 8)}
    near = np.full_like(sys_[1], 255)
    near[:, 3:] = sys_[1][:, :-3]
    A, B, C, D, E, F, G = (sys_[k] for k in range(1, 8))
    assert video.overlap([A, B, C, D], [near, E, F, G]) == 0
    b2 = np.full_like(B, 255)
    b2[:, 3:] = B[:, :-3]
    assert video.overlap([A, B, C, D], [b2, C, D, E]) == 3


def test_a_still_view_with_a_moving_cursor_is_captured_whole():
    """Regression (George Collier "cute" video, bars 16-18 missing from the
    MIDI): the playback cursor/highlight is removed, leaving a gap at a
    different place in every sample; two samples of the still page scored
    0.95-0.965 < 0.97 and the system was never committed. They now count as
    one still view and the ink of both fills the gap."""
    a = _system(1)
    v1, v2 = a.copy(), a.copy()
    v1[:, 600:680] = 255
    v2[:, 1300:1380] = 255
    assert video.SAME_VIEW < video.similarity(v1, v2) < 0.97
    assert (video.settle([v1], [v2])[0] == a).all()
    other = _system(2)
    assert video.similarity(v1, other) < video.SAME_VIEW
    assert (video.settle([v1], [other])[0] == other).all()   # a new page is not merged


def test_wide_cursor_gap_does_not_crop_the_system():
    """A removed cursor wider than one staff space split the staff lines and the
    system was cut to the longer half."""
    d = np.zeros((700, 1300), bool)
    staff(d, 300, 12, 70, 1220)
    staff(d, 430, 12, 70, 1220)
    d[:, 640:658] = False                               # an 18 px cursor gap
    st = video.find_staves(d)
    assert all(abs(s["x0"] - 70) <= 2 and abs(s["x1"] - 1220) <= 2 for s in st) and len(st) == 2


def _staff_img(img, top, seed, S=12, x0=60, x1=1220):
    import cv2
    rng = np.random.default_rng(seed)
    for k in range(5):
        cv2.line(img, (x0, top + k * S), (x1, top + k * S), (0, 0, 0), 2)
    for x in (x0, 350, 640, 930, x1):
        cv2.line(img, (x, top), (x, top + 4 * S), (0, 0, 0), 2)
    for i in range(46):
        x = 90 + i * 24 + int(rng.integers(0, 6))
        y = int(top + int(rng.integers(-1, 9)) * S / 2)
        cv2.ellipse(img, (x, y), (7, 5), -20, 0, 360, (0, 0, 0), -1)
        cv2.line(img, (x + 6, y), (x + 6, y - 35), (0, 0, 0), 2)


def _views_video(path, views, secs=2.0, fps=10):
    """views: list of [(staff_top_y, seed), ...] drawn on a 1280x720 page."""
    import cv2
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (1280, 720))
    for v in views:
        img = np.full((720, 1280, 3), 255, np.uint8)
        for top, seed in v:
            _staff_img(img, top, seed)
            if top > 600:   # a cut-off grand staff: its barlines run on below the frame
                for x in (350, 640, 930):
                    cv2.line(img, (x, top), (x, 719), (0, 0, 0), 2)
        for _ in range(int(secs * fps)):
            vw.write(img)
    vw.release()


GRAND = lambda seed: [(250, seed), (378, seed + 100)]   # treble + bass, gap ~6.7 spaces


def test_first_system_cut_off_by_the_frame_edge_is_captured(tmp_path):
    """Regression (Anomalie: while the title shows, only the first system's
    treble staff is on screen, its bass below the frame; bars 1-5 and the only
    4/4 sign were lost). It is captured as a system with the bass blank."""
    path = tmp_path / "v.mp4"
    _views_video(path, [[(620, 1)], GRAND(2), GRAND(3)])
    segs, layout = video.extract(str(path), 2, 0.5, log=lambda *a: None)
    assert len(segs) == 3 and segs[0].visible == [True, False]
    assert segs[1].visible is None and segs[0].col_time[0] < segs[1].col_time[0]
    img = segs[0].img
    mid = int((layout.tops[0] + 80 + layout.tops[1]) / 2)
    assert (img[:mid] < 160).any() and not (img[mid:] < 160).any()
    chunks = video.make_chunks(segs, layout)
    assert chunks[0]["visible"] == [True, False]
    # its barlines stop at the visible staff (running on, Audiveris read 5 bars as 1)
    bot = int(layout.tops[0] + 80)
    below = (img[bot + 3:mid] < 160).mean(axis=0)
    assert below.max() < 0.6


def test_cut_off_staff_that_reappears_whole_or_comes_late_is_not_added(tmp_path):
    """A cut-off staff that turns up again as part of a whole system is not new
    music; a lone staff at the edge after the music started (scrolling,
    transitions) is ignored."""
    path = tmp_path / "a.mp4"
    _views_video(path, [[(620, 2)], GRAND(2), GRAND(3)])         # system 2's treble first
    segs, _ = video.extract(str(path), 2, 0.5, log=lambda *a: None)
    assert len(segs) == 2 and all(s.visible is None for s in segs)
    path = tmp_path / "b.mp4"
    _views_video(path, [GRAND(2), [(620, 7)], GRAND(3)])
    segs, _ = video.extract(str(path), 2, 0.5, log=lambda *a: None)
    assert len(segs) == 2 and all(s.visible is None for s in segs)


def test_a_system_with_a_wider_staff_gap_keeps_it(tmp_path):
    """Regression (Hugo's Nocturne: systems with staves 10.5 spaces apart in a
    song laid out at 6.5): the system is pasted at its own gap, so what lies
    between its staves (dynamics, hairpins, ledger notes) stays where it is
    instead of being pasted over the other staff's notes."""
    import cv2
    path = tmp_path / "w.mp4"
    S = 12
    wide_top2 = 150 + 4 * S + 126                      # 10.5 spaces below the treble staff
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (1280, 720))
    for v in ([GRAND(2)[0], GRAND(2)[1]], [(150, 4), (wide_top2, 104)]):
        img = np.full((720, 1280, 3), 255, np.uint8)
        for top, seed in v:
            _staff_img(img, top, seed)
        if v[0][0] == 150:                             # a hairpin 3 spaces under the treble staff
            y = 150 + 4 * S + 3 * S
            cv2.line(img, (400, y - 8), (900, y), (0, 0, 0), 2)
            cv2.line(img, (400, y + 8), (900, y), (0, 0, 0), 2)
        for _ in range(20):
            vw.write(img)
    vw.release()
    segs, layout = video.extract(str(path), 2, 0.5, log=lambda *a: None)
    assert len(segs) == 2 and abs(layout.gaps[0] - 80 / 12) < 0.3
    assert segs[0].layout is None
    own = segs[1].layout
    assert own is not None and abs(own.gaps[0] - 10.5) < 0.3
    img = segs[1].img
    C = video.CANON_S
    assert img.shape[0] == own.h > layout.h
    rows = (img < 160).mean(axis=1)
    for t in own.tops:                                 # both staves' lines where the tops say
        assert max(rows[int(t) + k * C - 2: int(t) + k * C + 3].max() for k in range(5)) > 0.8
    y = int(own.tops[0] + 4 * C + 3 * C)               # the hairpin, 3 spaces under the treble
    band = (img[:, int(400 / S * C):int(800 / S * C)] < 160)
    assert band[y - 12:y + 13].any(axis=1).sum() >= 8
    # 7.5 spaces above the bass staff, as on screen (the song's layout put it 4 spaces over it)
    assert abs((own.tops[1] - y) / C - 7.5) < 0.3
    chunks = video.make_chunks(segs, layout)
    assert chunks[0]["tops"] == list(layout.tops) and chunks[-1]["tops"] == list(own.tops)
