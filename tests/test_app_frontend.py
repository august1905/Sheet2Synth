"""Front end flows in a real (headless) browser, app in mock mode, plus static checks of the
front-end sources."""
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "sheet2synth" / "app" / "web"
NODE = shutil.which("node")


def _run_node(script: str):
    r = subprocess.run([NODE, str(ROOT / "tests" / "app" / script), str(WEB / "index.html")],
                       capture_output=True, text=True, timeout=180)
    lines = r.stdout.strip().splitlines()
    assert lines, r.stderr
    out = json.loads(lines[-1])
    if out.get("skipped"):
        pytest.skip(out["skipped"])
    return out


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_realign_end_returns_to_the_form_and_retry_realigns():
    """Regression: after a re-align the Convert tab stayed on a 'Finished' run
    panel with no way back to the form, a cancelled re-align said 'Conversion
    cancelled', and 'Try again' started a conversion instead."""
    out = _run_node("realign_flow.js")
    assert out["ok"], out


@pytest.fixture(scope="module")
def ui():
    if NODE is None:
        pytest.skip("node is not installed")
    return _run_node("ui_checks.js")


def test_guitar_tab_is_off_by_default(ui):
    """Off for a new user, off for a profile that stored the old default (true) under the old
    key, remembered once the user turns it on, and sent to the backend as off."""
    assert ui["guitarFresh"] is False, ui
    assert ui["guitarOldStoredTrue"] is False, ui
    assert ui["guitarRemembered"] is True, ui
    assert ui["submittedGuitar"] is False, ui


def test_progress_moves_smoothly_and_never_backwards(ui):
    """With the backend reporting coarsely (transcribe / align silent until done) and every
    bridge call answered late, the bar keeps moving, never goes back (also in the job pill on
    another tab), never claims a stage the backend hasn't reached, and ends at 100 %."""
    p = ui["progress"]
    assert p["backwards"] == 0 and p["pillBackwards"] == 0, p
    assert p["overclaims"] == 0, p
    assert p["maxStallMs"] < 1500, p          # the old bar stood still for whole stages
    assert p["distinctPct"] >= 25, p           # it advances, not in a few jumps
    assert p["pillSamples"] > 3 and p["pillRange"][1] > p["pillRange"][0], p
    assert p["final"] == 100 and p["finalState"] == "done", p
    assert ui["runShownAtOnce"], ui            # the run screen shows before the backend answers
    assert not ui["errors"], ui["errors"]


def test_nothing_animates_when_idle(ui):
    assert ui["idleAnimations"] == 0, ui
    assert ui["doneAnimations"] == 0, ui
    assert ui["fxGone"], ui
    assert ui["ok"], ui


def test_no_fancy_effects_left_in_the_sources():
    """The visual effects were removed, not just switched off."""
    assert not (WEB / "js" / "fx.js").exists()
    html = (WEB / "index.html").read_text(encoding="utf-8")
    js = (WEB / "js" / "app.js").read_text(encoding="utf-8")
    css = (WEB / "css" / "app.css").read_text(encoding="utf-8")
    player_css = (ROOT / "sheet2synth" / "web" / "player" / "player.css").read_text(encoding="utf-8")
    assert "fx.js" not in html and "confetti" not in html and 'id="rain"' not in html
    for name in ("FX.", "confetti", "tilt(", "ripple", "spotlight", "countTo", "rainFx"):
        assert name not in js, name
    for text in (css, player_css):
        assert "backdrop-filter" not in text
        assert "infinite" not in text.replace("spin .9s linear infinite", "")   # only a loading spinner
        assert not re.search(r"filter:\s*blur", text)
        assert "background-clip: text" not in text                           # no gradient text
    for name in (".aurora", ".blob", "grid-floor", ".grain", ".ripple", "command-glow", "sheen", "@keyframes ping",
                 "@keyframes breathe", "@keyframes float", "card-rise", "--s2s-spring"):
        assert name not in css, name
    assert "s2s-breathe" not in player_css


def test_no_match_percentages_shown():
    """Songs say what their timing follows ('Follows the recording' / 'Score tempo'),
    never an 'Aligned NN%' match rate."""
    js = (WEB / "js" / "app.js").read_text(encoding="utf-8")
    assert "matched_pct" not in js and "quality(" not in js
    assert "Follows the recording" in js and "Score tempo" in js


def test_guitar_toggle_markup_and_store_key():
    html = (WEB / "index.html").read_text(encoding="utf-8")
    m = re.search(r'<input type="checkbox" id="opt-guitar"[^>]*>', html)
    assert m and "checked" not in m.group(0)
    js = (WEB / "js" / "app.js").read_text(encoding="utf-8")
    assert "store.get('guitarTab', false)" in js
    assert "store.get('guitar'," not in js     # the old key held the old default (on)


def test_bravura_is_served_with_the_app():
    """The music font the UI uses for its ornaments ships next to it (offline), with its licence."""
    assert (WEB / "fonts" / "Bravura.otf").stat().st_size > 100_000
    assert "Reserved Font Name" in (WEB / "fonts" / "Bravura-OFL.txt").read_text(encoding="utf-8")
    css = (WEB / "css" / "app.css").read_text(encoding="utf-8")
    assert 'url("../fonts/Bravura.otf")' in css
    assert "http://" not in css and "https://" not in css


def test_recital_is_the_default_design():
    js = (ROOT / "sheet2synth" / "web" / "player" / "player.js").read_text(encoding="utf-8")
    assert "{ id: 'recital', name: 'Recital'" in js
    assert "var view = { theme: 'recital'," in js
