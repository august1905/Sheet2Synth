"""Training checkpoint -> the listener the app ships.

    python export_listener.py runs/stage1/best.pt [--out ../sheet2synth/listener/models/listener.pt]

Keeps only the note model's weights, in float16 (~50 MB); the pedal model
stays ByteDance's (loaded from its checkpoint). Prints the tag the app's
transcription cache will record.
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
DATA = r"C:\Users\augus\s2s_data\listener"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--out", default=os.path.join(ROOT, "sheet2synth", "listener", "models", "listener.pt"))
    a = ap.parse_args()
    import torch
    from sheet2synth import listener as L
    path = a.ckpt if os.path.isabs(a.ckpt) else os.path.join(DATA, a.ckpt)
    ck = torch.load(path, map_location="cpu", weights_only=False)
    sd = {k: (v.half() if v.is_floating_point() and k != "logmel.mel_w" else v) for k, v in ck["note_model"].items()}
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    tmp = a.out + ".part"
    out = {"note_model": sd, "step": ck.get("step"), "val": ck.get("val"), "source": os.path.relpath(path, DATA)}
    out.update({k: ck[k] for k in ("thresholds", "blend") if ck.get(k)})
    torch.save(out, tmp)
    os.replace(tmp, a.out)
    L._cache.clear()
    note, _ = L.load_models(a.out, "cpu")          # strict load check
    print(f"wrote {a.out} ({os.path.getsize(a.out) / 2 ** 20:.0f} MB), step {ck.get('step')}, "
          f"thresholds {L.thresholds_of(a.out)}, tag {L.tag(a.out)}")


if __name__ == "__main__":
    main()
