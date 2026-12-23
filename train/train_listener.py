"""Fine-tune the listener on rendered keyboards and real piano recordings.

    python train_listener.py --run pilot --steps 1500
    python train_listener.py --run stage1 --steps 20000 [--resume]
    python train_listener.py --run x --val-only            # just score ByteDance (step 0) on the validation set

Starts from ByteDance's note model (sheet2synth/listener/net.py, same layers
and weights); the pedal model is not trained. Loss as Kong et al. 2020: BCE on
onset and offset regression and on frames (every key, every frame), plus
velocity BCE on the onset frames of velocity-sensitive instruments, computed
from logits in float32. fp16 autocast (the log-mel front end stays float32),
GradScaler, AdamW, linear warm-up then cosine decay. --bn frozen keeps
ByteDance's BatchNorm running statistics (untried; stage1 updated them).

--distill W adds a piano anchor: on the real MAESTRO examples the model is
also pulled toward ByteDance's own outputs (BCE against the frozen teacher's
probabilities on the onset, offset and frame heads, times W), so training on
other keyboards stops costing real piano and the whole model can ship instead
of a blend. --family-weights tilts the rendered clips (families are equally
likely by default). With --init the first validation line is ByteDance itself
(step -1), and the real-piano guard compares against it.

Validation every --val-every steps on fixed segments, clean and with a fixed
augmentation: note-onset F1 (50 ms, mir_eval) per family; real piano
(MAESTRO validation recordings) is its own family. Step 0 is ByteDance.
best.pt is the best mean score among validations that keep clean real-piano F1
within --guard-real of step 0 (the pilot, with drums + bass stems, 0.3 real and
1e-4, lost 3 points of real-piano recall, most on low and re-struck notes).
Writes DATA/runs/<run>/: log.jsonl, val.jsonl, last.pt, best.pt, wNNNNN.pt
(fp16 weights at every validation, same format as export_listener's output).
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
import listener_data as D  # noqa: E402

RUNS = os.path.join(D.DATA, "runs")
HEADS = (("reg_onset", "reg_onset_logits"), ("reg_offset", "reg_offset_logits"), ("frame", "frame_logits"))


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


class MixStream(torch.utils.data.IterableDataset):
    """Endless training examples; each DataLoader worker gets its own random stream."""

    def __init__(self, mix):
        self.mix = mix

    def __iter__(self):
        wi = torch.utils.data.get_worker_info()
        rng = np.random.default_rng([self.mix.seed, wi.id if wi else 0, int(time.time() * 1000) % 2 ** 31])
        while True:
            yield D.stream_item(self.mix, rng)


# ---------------------------------------------------------------- loss
def distill_loss(out, tout, m):
    """BCE of the student's logits on the real examples (mask m) against the teacher's probabilities."""
    import torch.nn.functional as F
    return sum(F.binary_cross_entropy_with_logits(out[key][m].float(), torch.sigmoid(tout[key][m].float()))
               for _, key in HEADS) / len(HEADS)


def losses(out, b):
    import torch.nn.functional as F
    res = {}
    for tgt, key in HEADS:
        res[tgt] = F.binary_cross_entropy_with_logits(out[key].float(), b[tgt])
    m = b["vel_mask"]
    v = F.binary_cross_entropy_with_logits(out["velocity_logits"].float(), b["velocity"], reduction="none")
    res["velocity"] = (v * m).sum() / m.sum().clamp(min=1.0)
    return res


# ---------------------------------------------------------------- validation
def build_val(n_per_family, n_maestro, seed=123):
    """[(family, clean audio, augmented audio, notes)] - fixed for the whole run."""
    rng = np.random.default_rng(seed)
    items = []
    band = D.BandSource()
    if os.path.exists(os.path.join(D.DATA, "clips", "validation", "meta.json")):
        cs = D.ClipSource("validation")
        for fam in sorted({cs.meta["family"][i] for i in cs.idx}):
            idx = [int(i) for i in cs.idx if cs.meta["family"][i] == fam]
            for i in rng.choice(idx, min(n_per_family, len(idx)), replace=False):
                y, notes, info = cs.sample(rng, 1.0, i=int(i))
                ya, _ = D.augment(y, np.random.default_rng(int(rng.integers(1 << 30))), band, family=fam)
                items.append((fam, y, ya, notes))
    ms = D.MaestroSource("validation")
    rng = np.random.default_rng(seed + 1)        # real piano: the same segments whatever clips exist
    for _ in range(n_maestro if len(ms) else 0):
        y, notes, info = ms.sample(rng)
        ya, _ = D.augment(y, np.random.default_rng(int(rng.integers(1 << 30))), band, family="acoustic")
        items.append(("real-piano", y, ya, notes))
    return items


def note_hits(est, ref, tol=0.05):
    """Onset matches (same pitch, |dt| <= tol), mir_eval's bipartite matching."""
    import mir_eval
    if not est or not ref:
        return 0
    hz = lambda p: 440.0 * 2 ** ((np.asarray(p, float) - 69) / 12)
    ri = np.array([[t, t + 0.1] for t, _ in ref])
    ei = np.array([[t, t + 0.1] for t, _ in est])
    m = mir_eval.transcription.match_notes(ri, hz([p for _, p in ref]), ei, hz([p for _, p in est]),
                                           onset_tolerance=tol, offset_ratio=None)
    return len(m)


def set_train(model, bn="train"):
    """Training mode; with bn="frozen" every BatchNorm keeps ByteDance's running statistics (eval mode).
    The conv BatchNorms are built BatchNorm2d(c, 0.01) - eps 0.01, momentum 0.1 - so in train mode their
    running stats follow the last ~10 batches of 6 mixed clips, which cost the pilot real-piano recall."""
    model.train()
    if bn == "frozen":
        for m in model.modules():
            if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
                m.eval()


def evaluate(model, items, device, batch=6):
    import torch
    from sheet2synth import listener as L
    modes = [(m, m.training) for m in model.modules()]
    model.eval()
    acc = {}
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=device.startswith("cuda")):
        for kind, col in (("clean", 1), ("aug", 2)):
            for i in range(0, len(items), batch):
                part = items[i:i + batch]
                o = model(torch.from_numpy(np.stack([it[col] for it in part])).to(device))
                for j, it in enumerate(part):
                    od = {k: v[j].float().cpu().numpy() for k, v in o.items()}
                    tr = L.to_transcription(od)
                    est = [(n[0], n[2]) for n in tr["notes"] if n[0] < D.SEG]
                    ref = [(n[0], n[2]) for n in it[3] if 0.0 <= n[0] < D.SEG]
                    a = acc.setdefault((kind, it[0]), [0, 0, 0])
                    a[0] += note_hits(est, ref)
                    a[1] += len(est)
                    a[2] += len(ref)
    for m, was in modes:
        m.train(was)
    res = {}
    for (kind, fam), (h, ne, nr) in sorted(acc.items()):
        p, r = h / max(ne, 1), h / max(nr, 1)
        res[f"{kind}/{fam}"] = {"f1": round(2 * p * r / max(p + r, 1e-9), 4), "p": round(p, 4), "r": round(r, 4)}
    clean = [v["f1"] for k, v in res.items() if k.startswith("clean/")]
    aug = [v["f1"] for k, v in res.items() if k.startswith("aug/")]
    res["score"] = round(float(np.mean(clean + aug)) if clean else 0.0, 4)
    return res


# ---------------------------------------------------------------- training
def make_loader(args):
    import torch
    from winpool import hidden_context
    srcs, w = [], []
    if os.path.exists(os.path.join(D.DATA, "clips", args.train_split, "meta.json")):
        fw = {k: float(v) for k, v in (x.split("=") for x in args.family_weights.split(",") if x)}
        srcs.append(D.ClipSource(args.train_split, family_weights=fw))
        log(f"clips: {len(srcs[-1].idx)}; family weights {fw or 'equal'}")
        w.append(1.0 - args.real)
    ms = D.MaestroSource("train")
    if len(ms) and args.real > 0:
        srcs.append(ms)
        w.append(args.real)
    if not srcs:
        raise SystemExit("no training data: render clips (listener_render.py) or transcode MAESTRO first")
    log("sources:", ", ".join(f"{type(s).__name__} x{x:.2f}" for s, x in zip(srcs, w)))
    band = {"drums": D.BAND_DRUMS, "mix": D.BAND, "none": None}[args.band]
    log(f"band stems: {args.band}; detune +-{args.detune:g} cents")
    mix = D.Mix(srcs, w, band=band, detune_cents=args.detune, seed=args.seed)
    return torch.utils.data.DataLoader(MixStream(mix), batch_size=args.batch, num_workers=args.workers,
                                       multiprocessing_context=hidden_context() if args.workers else None,
                                       persistent_workers=args.workers > 0, prefetch_factor=4 if args.workers else None,
                                       pin_memory=True)


def lr_at(step, args):
    if step < args.warmup:
        return args.lr * (step + 1) / args.warmup
    t = (step - args.warmup) / max(1, args.steps - args.warmup)
    return args.lr_min + 0.5 * (args.lr - args.lr_min) * (1 + math.cos(math.pi * min(1.0, t)))


def save(path, model, opt, scaler, step, args, val):
    import torch
    tmp = path + ".part"
    torch.save({"note_model": model.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(),
                "step": step, "args": vars(args), "val": val}, tmp)
    os.replace(tmp, path)


def keep_awake():
    """Stops Windows sleeping on idle while this process runs (ends with the process; a closed lid still sleeps)."""
    if sys.platform == "win32":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)  # ES_CONTINUOUS | ES_SYSTEM_REQUIRED


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=6)
    ap.add_argument("--accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--lr-min", type=float, default=5e-6)
    ap.add_argument("--warmup", type=int, default=300)
    ap.add_argument("--real", type=float, default=0.5, help="share of real MAESTRO recordings in each batch")
    ap.add_argument("--band", choices=("drums", "mix", "none"), default="drums",
                    help="unlabelled stems under the keys: drums only, drums + bass (the pilot: cost low piano notes), none")
    ap.add_argument("--detune", type=float, default=30.0, help="max detune in cents (half the examples)")
    ap.add_argument("--bn", choices=("frozen", "train"), default="train",
                    help="BatchNorm running stats: update them (train: pilot and stage1) or keep ByteDance's (frozen, untried)")
    ap.add_argument("--guard-real", type=float, default=0.003,
                    help="best.pt only from validations whose clean real-piano F1 is within this of step 0's")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--val-every", type=int, default=500)
    ap.add_argument("--val-per-family", type=int, default=40)
    ap.add_argument("--val-maestro", type=int, default=48)
    ap.add_argument("--max-hours", type=float, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--init", default="", help="start from a listener checkpoint instead of ByteDance")
    ap.add_argument("--val-only", action="store_true")
    ap.add_argument("--train-split", default="train", help="clip split to train on (validation: smoke tests only)")
    ap.add_argument("--distill", type=float, default=0.0, help="weight of the pull toward ByteDance on real piano")
    ap.add_argument("--family-weights", default="", help="e.g. synth=1.5,acoustic=0.5 (rendered clips)")
    args = ap.parse_args()
    keep_awake()

    import torch
    from sheet2synth import listener as L
    from sheet2synth.listener import net
    torch.backends.cudnn.benchmark = True
    dev = "cuda"
    out_dir = os.path.join(RUNS, args.run)
    os.makedirs(out_dir, exist_ok=True)
    model = net.load_bytedance(L.BYTEDANCE_CKPT, dev)[0]
    t = time.time()
    val_items = build_val(args.val_per_family, args.val_maestro)
    log(f"validation: {len(val_items)} segments ({time.time() - t:.0f} s to build)")
    vpath = os.path.join(out_dir, "val.jsonl")
    if args.init and not (args.resume and os.path.exists(vpath)):
        res = evaluate(model, val_items, dev)            # ByteDance itself: the reference for the guard
        res["step"] = -1
        with open(vpath, "a", encoding="utf-8") as f:
            f.write(json.dumps(res) + "\n")
        log(f"val ByteDance: score {res['score']:.4f}  " +
            "  ".join(f"{k}={v['f1']:.3f}" for k, v in res.items() if isinstance(v, dict)))
    teacher = None
    if args.distill > 0:
        teacher = net.load_bytedance(L.BYTEDANCE_CKPT, dev)[0].eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
    if args.init:
        model.load_state_dict(torch.load(args.init, map_location="cpu", weights_only=False)["note_model"])
    set_train(model, args.bn)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda")
    step, best = 0, -1.0
    last = os.path.join(out_dir, "last.pt")
    base_real = None
    if os.path.exists(vpath):
        with open(vpath, encoding="utf-8") as f:
            first = json.loads(f.readline())
        base_real = first.get("clean/real-piano", {}).get("f1")
    if args.resume and os.path.exists(last):
        ck = torch.load(last, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["note_model"])
        opt.load_state_dict(ck["opt"])
        scaler.load_state_dict(ck["scaler"])
        step = ck["step"]
        if os.path.exists(os.path.join(out_dir, "best.pt")):
            best = torch.load(os.path.join(out_dir, "best.pt"), map_location="cpu", weights_only=False)["val"]["score"]
        log(f"resumed at step {step} (best score {best})")

    def run_val(step):
        t = time.time()
        res = evaluate(model, val_items, dev)
        res["step"] = step
        with open(os.path.join(out_dir, "val.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps(res) + "\n")
        fams = "  ".join(f"{k}={v['f1']:.3f}" for k, v in res.items() if isinstance(v, dict))
        log(f"val step {step}: score {res['score']:.4f}  {fams}  ({time.time() - t:.0f} s)")
        return res

    if args.val_only:
        run_val(step)
        return
    if step == 0:
        r0 = run_val(0).get("clean/real-piano", {}).get("f1")
        base_real = r0 if base_real is None else base_real

    loader = make_loader(args)
    it = iter(loader)
    t0, tlog = time.time(), time.time()
    run_loss = {}
    with open(os.path.join(out_dir, "args.json"), "w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=1)
    while step < args.steps:
        for g in opt.param_groups:
            g["lr"] = lr_at(step, args)
        opt.zero_grad(set_to_none=True)
        for _ in range(args.accum):
            b = next(it)
            b = {k: (v.to(dev, non_blocking=True) if hasattr(v, "to") else v) for k, v in b.items()}
            with torch.autocast("cuda", dtype=torch.float16):
                out = model(b["audio"], with_logits=True)
            ls = losses(out, b)
            if teacher is not None and bool(b["real"].any()):
                m = b["real"]
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                    tout = teacher(b["audio"], with_logits=True)    # whole batch: one input shape for cuDNN
                ls["distill"] = args.distill * distill_loss(out, tout, m)
                del tout
            loss = sum(ls.values()) / args.accum
            scaler.scale(loss).backward()
            for k, v in ls.items():
                run_loss[k] = run_loss.get(k, 0.0) + float(v.detach()) / args.accum
        scaler.unscale_(opt)
        gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0))
        scaler.step(opt)
        scaler.update()
        step += 1
        if step % 50 == 0:
            el = time.time() - tlog
            rec = {"step": step, "lr": lr_at(step, args), "grad_norm": round(gn, 3), "s_per_step": round(el / 50, 3),
                   **{k: round(v / 50, 5) for k, v in run_loss.items()}}
            with open(os.path.join(out_dir, "log.jsonl"), "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            log(f"step {step}  " + "  ".join(f"{k} {v}" for k, v in rec.items() if k != "step"))
            run_loss, tlog = {}, time.time()
        if step % args.val_every == 0 or step == args.steps:
            res = run_val(step)
            save(last, model, opt, scaler, step, args, res)
            torch.save({"note_model": {k: (v.half() if v.is_floating_point() and k != "logmel.mel_w" else v)
                                       for k, v in model.state_dict().items()}, "step": step, "val": res},
                       os.path.join(out_dir, f"w{step:05d}.pt"))      # weights only, for picking later
            real = res.get("clean/real-piano", {}).get("f1")
            ok = base_real is None or real is None or real >= base_real - args.guard_real
            if not ok:
                log(f"real piano {real:.3f} < step 0 {base_real:.3f} - {args.guard_real}: not a best candidate")
            if ok and res["score"] > best:
                best = res["score"]
                save(os.path.join(out_dir, "best.pt"), model, opt, scaler, step, args, res)
                log(f"new best {best:.4f}")
        if args.max_hours and time.time() - t0 > args.max_hours * 3600:
            log("time limit reached")
            save(last, model, opt, scaler, step, args, {})
            break
    log("done")


if __name__ == "__main__":
    main()
