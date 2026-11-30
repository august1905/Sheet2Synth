"""Front end flows in a real (headless) browser, app in mock mode."""
import json
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
NODE = shutil.which("node")


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_realign_end_returns_to_the_form_and_retry_realigns():
    """Regression: after a re-align the Convert tab stayed on a 'Finished' run
    panel with no way back to the form, a cancelled re-align said 'Conversion
    cancelled', and 'Try again' started a conversion instead."""
    r = subprocess.run([NODE, str(ROOT / "tests" / "app" / "realign_flow.js"),
                        str(ROOT / "sheet2synth" / "app" / "web" / "index.html")],
                       capture_output=True, text=True, timeout=120)
    out = json.loads(r.stdout.strip().splitlines()[-1])
    if out.get("skipped"):
        pytest.skip(out["skipped"])
    assert out["ok"], out
