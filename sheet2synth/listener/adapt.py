"""Learn one recording's sound from the recording itself.

After a first alignment, the app's notes for a song (every sheet note, timed
by the recording) are a far better answer key for that recording than the
listener's own guesses: the sheet says which keys, the alignment says when.
Fine-tuning the note model for a few minutes on the recording against those
notes teaches it this exact organ registration or synth patch; listening
again with it then hears notes it missed and stops hearing the patch's
octave doublings as keys.

    path = adapt(y, notes, base_model)      # -> a listener checkpoint for this recording
"""
import os
import tempfile

import numpy as np

from . import net

SR, FPS = net.SR, net.FPS
SEG = 10.0
SEG_N = int(SEG * SR)
FRAMES = int(SEG * FPS) + 1
J = 0.05                         # regression half-width: 5 frames (Kong et al.)
HEADS = (("reg_onset", "reg_onset_logits"), ("reg_offset", "reg_offset_logits"), ("frame", "frame_logits"))


def _tri(roll, t, k):
    f0 = max(0, int(np.ceil((t - J) * FPS - 1e-9)))
    f1 = min(len(roll) - 1, int(np.floor((t + J) * FPS + 1e-9)))
    if f1 >= f0:
        val = 1.0 - np.abs(np.arange(f0, f1 + 1) / FPS - t) / J
        roll[f0:f1 + 1, k] = np.maximum(roll[f0:f1 + 1, k], val)


DOUBT_D = (0, -1, 1, -2, 2, -12, 12)   # an unheard sheet note may be a misread: its key and where the played one may be
DOUBT_PAD = 0.1


def targets(notes, doubt=()):
    """notes: (on, off, pitch, vel) in seconds from the segment start -> training
    targets. doubt: (on, off, pitch) of sheet notes the first listen didn't hear
    (maybe misread): no target either way at their key and its neighbours ("mask")."""
    out = {k: np.zeros((FRAMES, net.KEYS), np.float32) for k in ("frame", "reg_onset", "reg_offset", "onset", "velocity")}
    out["mask"] = np.ones((FRAMES, net.KEYS), np.float32)
    tmax = (FRAMES - 1) / FPS
    for on, off, p in doubt:
        f0 = max(0, int((on - DOUBT_PAD) * FPS))
        f1 = min(FRAMES, int(np.ceil((off + DOUBT_PAD) * FPS)) + 1)
        for d in DOUBT_D:
            k = int(p) + d - 21
            if 0 <= k < net.KEYS and f1 > f0:
                out["mask"][f0:f1, k] = 0.0
    for on, off, p, v in notes:
        k = int(p) - 21
        if not 0 <= k < net.KEYS or off < -J or on > tmax + J:
            continue
        _tri(out["reg_onset"], on, k)
        _tri(out["reg_offset"], off, k)
        b, e = int(round(on * FPS)), int(round(off * FPS))
        if 0 <= b < FRAMES:
            out["onset"][b, k] = 1.0
            out["velocity"][b, k] = v / 128.0
        fb, fe = max(b, 0), min(max(e, b), FRAMES - 1)
        if fe >= fb:
            out["frame"][fb:fe + 1, k] = 1.0
    return out


TARGETS = ("frame", "reg_onset", "reg_offset", "velocity", "onset", "mask")


def _batch(y, notes, starts, rng, augment=True, doubt=()):
    import torch
    xs, tg = [], {k: [] for k in TARGETS}
    for s in starts:
        a = int(s * SR)
        x = y[a:a + SEG_N]
        x = np.pad(x, (0, SEG_N - len(x)))
        if augment:
            x = x * 10 ** (rng.uniform(-6, 3) / 20)
            x = x + rng.normal(0, 10 ** (rng.uniform(-80, -50) / 20), len(x))
        xs.append(x.astype(np.float32))
        win = [(on - s, off - s, p, v) for on, off, p, v in notes if off > s - J and on < s + SEG + J]
        dw = [(on - s, off - s, p) for on, off, p in doubt if off > s - 1 and on < s + SEG + 1]
        for k, v in targets(win, dw).items():
            tg[k].append(v)
    b = {k: torch.from_numpy(np.stack(v)) for k, v in tg.items()}
    b["audio"] = torch.from_numpy(np.stack(xs))
    return b


ACOUSTIC = ("frame_model", "reg_onset_model", "reg_offset_model", "velocity_model")


def _trunk(m, x, part):
    """An Acoustic model up to the layers that are trained ("top": after the
    conv blocks; "head": after the GRU)."""
    import torch.nn.functional as F
    for blk in (m.conv_block1, m.conv_block2, m.conv_block3, m.conv_block4):
        x = blk(x)
    x = x.transpose(1, 2).flatten(2)
    if part == "top":
        return x
    x = F.relu(m.bn5(m.fc5(x).transpose(1, 2)).transpose(1, 2))
    x, _ = m.gru(x)
    return x


def _rest(m, h, part, training):
    import torch.nn.functional as F
    if part == "top":
        h = F.relu(m.bn5(m.fc5(h).transpose(1, 2)).transpose(1, 2))
        h = F.dropout(h, p=0.5, training=training)
        h, _ = m.gru(h)
    return m.fc(F.dropout(h, p=0.5, training=training))


def _combine(note, logits, training):
    """NoteModel.forward from the four acoustic models' logits."""
    import torch
    import torch.nn.functional as F
    frame = torch.sigmoid(logits["frame_model"].float())
    onset = torch.sigmoid(logits["reg_onset_model"].float())
    offset_l, velocity_l = logits["reg_offset_model"], logits["velocity_model"]
    offset, velocity = torch.sigmoid(offset_l.float()), torch.sigmoid(velocity_l.float())
    h, _ = note.reg_onset_gru(torch.cat((onset, (onset ** 0.5) * velocity.detach()), dim=2))
    onset_l = note.reg_onset_fc(F.dropout(h, p=0.5, training=training))
    onset = torch.sigmoid(onset_l.float())
    h, _ = note.frame_gru(torch.cat((frame, onset.detach(), offset.detach()), dim=2))
    frame_l = note.frame_fc(F.dropout(h, p=0.5, training=training))
    return {"reg_onset_logits": onset_l, "reg_offset_logits": offset_l,
            "frame_logits": frame_l, "velocity_logits": velocity_l}


def adapt(y, notes, model="bytedance", device="cuda", steps=200, lr=5e-5, batch=4, seed=0, log=print,
          check=None, part="all", progress=None, doubt=(), crop=None):
    """y: mono 16 kHz audio of the whole recording; notes: [(on, off, pitch, vel)]
    in seconds of y (the app's aligned notes). Returns the path of a listener
    checkpoint (temporary file) fine-tuned on this recording.

    part: "all" trains the whole note model on random 10 s windows; "top"
    freezes the conv blocks and "head" also the acoustic GRUs: their output is
    computed once for the recording (tiled 10 s windows), so a step costs a
    fraction (what makes it practical on a CPU). crop: train those on random
    crops of this many seconds (a recurrent layer's cost is its length).
    doubt: (on, off, pitch) of notes to leave open (see targets)."""
    import copy

    import torch
    import torch.nn.functional as F
    from . import load_models, _thresholds
    rng = np.random.default_rng(seed)
    base, _ = load_models(model, "cpu")
    note = copy.deepcopy(base).to(device)
    note.train()
    for mod in note.modules():               # BatchNorm keeps its statistics: one song is no population
        if isinstance(mod, torch.nn.modules.batchnorm._BatchNorm):
            mod.eval()
    notes = [(float(a), float(b), int(p), int(v)) for a, b, p, v in notes]
    t0 = max(0.0, min(a for a, _, _, _ in notes) - 1.0)
    t1 = min(len(y) / SR - 1.0, max(b for _, b, _, _ in notes) + 1.0)
    use_amp = str(device).startswith("cuda")
    cache = None
    if part != "all":
        frozen = [note.logmel, note.bn0] + [getattr(getattr(note, a), c) for a in ACOUSTIC for c in
                                            ("conv_block1", "conv_block2", "conv_block3", "conv_block4")]
        if part == "head":
            frozen += [getattr(getattr(note, a), c) for a in ACOUSTIC for c in ("fc5", "bn5", "gru")]
        for mod in frozen:
            mod.eval()
            for prm in mod.parameters():
                prm.requires_grad_(False)
        starts = list(np.arange(t0, max(t0, t1 - SEG) + 1e-6, SEG))
        if starts[-1] + SEG < t1:
            starts.append(t1 - SEG)
        cache = []
        with torch.no_grad():
            for i in range(0, len(starts), 4):
                if check:
                    check()
                b = _batch(y, notes, starts[i:i + 4], np.random.default_rng(0), augment=False, doubt=doubt)
                x = note.features(b["audio"].to(device))
                with torch.autocast("cuda" if use_amp else "cpu", dtype=torch.float16, enabled=use_amp):
                    feats = {a: _trunk(getattr(note, a), x, part).half().cpu() for a in ACOUSTIC}
                for j in range(len(b["audio"])):
                    cache.append(({a: v[j] for a, v in feats.items()},
                                  {k: b[k][j] for k in TARGETS}))
        log(f"adapt: {len(cache)} windows of the recording cached ({part})")
    params = [p for p in note.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    for step in range(steps):
        if check:
            check()
        if cache is None:
            starts = rng.uniform(t0, max(t0, t1 - SEG), batch)
            b = {k: v.to(device) for k, v in _batch(y, notes, starts, rng, doubt=doubt).items()}
            with torch.autocast("cuda" if use_amp else "cpu", dtype=torch.float16, enabled=use_amp):
                out = note(b["audio"], with_logits=True)
        else:
            pick = rng.choice(len(cache), min(batch, len(cache)), replace=False)
            n_c = int(crop * FPS) if crop else FRAMES
            c0 = [int(rng.integers(0, FRAMES - n_c + 1)) for _ in pick]
            b = {k: torch.stack([cache[i][1][k][c:c + n_c] for i, c in zip(pick, c0)]).to(device) for k in TARGETS}
            with torch.autocast("cuda" if use_amp else "cpu", dtype=torch.float16, enabled=use_amp):
                lg = {a: _rest(getattr(note, a), torch.stack([cache[i][0][a][c:c + n_c] for i, c in zip(pick, c0)])
                               .to(device).float(), part, True) for a in ACOUSTIC}
                out = _combine(note, lg, True)
        mk = b["mask"]
        loss = sum((F.binary_cross_entropy_with_logits(out[key].float(), b[tgt], reduction="none") * mk).sum()
                   / mk.sum().clamp(min=1.0) for tgt, key in HEADS)
        v = F.binary_cross_entropy_with_logits(out["velocity_logits"].float(), b["velocity"], reduction="none")
        loss = loss + (v * b["onset"] * mk).sum() / (b["onset"] * mk).sum().clamp(min=1.0)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(opt)
        scaler.update()
        if progress:
            progress((step + 1) / steps)
        if step % 50 == 0 or step == steps - 1:
            log(f"adapt: step {step} loss {float(loss.detach()):.4f}")
    fd, path = tempfile.mkstemp(suffix=".pt", prefix="s2s_adapted_")
    os.close(fd)
    torch.save({"note_model": {k: v.detach().cpu() for k, v in note.state_dict().items()},
                "thresholds": dict(_thresholds.get(model) or {})}, path)
    return path


def default_plan(device):
    """(part, steps, crop) for a device: the whole model on a GPU; on a CPU only
    the top layers, whose inputs are computed once, on 5 s crops."""
    return ("all", 200, None) if str(device).startswith("cuda") else ("head", 200, 5.0)


HEARD = ("match", "octave", "pitchfix", "moved")


def learn(y, res, model="bytedance", device=None, log=print, check=None, progress=None, part=None, steps=None,
          trust_unheard=True, crop=-1):
    """The second listen: fine-tune the listener on this recording against the
    first alignment's notes (res: align.align's result), then transcribe the
    recording again with it. Returns the transcription (transcribe_array's
    dict) and a tag naming how it was made.

    trust_unheard: the sheet notes the first listen didn't hear are labels too
    (measured better: they are what teaches the instrument's sound; leaving them
    open, in case they are misreads, caught fewer misreads, not more)."""
    import torch
    from . import _cache, _thresholds, infer, thresholds_of, to_transcription
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    p0, s0, c0 = default_plan(dev)
    part, steps = part or p0, steps or s0
    crop = (c0 if part == p0 else None) if crop == -1 else crop
    prog = progress or (lambda f: None)
    off = float(res.get("offset") or 0.0)
    heard = [x for x in res["notes"] if trust_unheard or x.get("src", "match") in HEARD]
    unheard = [x for x in res["notes"] if not (trust_unheard or x.get("src", "match") in HEARD)]
    lab = [(x["on"] + off, x["off"] + off, int(x["pitch"]), int(x.get("vel") or 70)) for x in heard]
    doubt = [(x["on"] + off, x["off"] + off, int(x["pitch"])) for x in unheard]
    if len(lab) < 20:
        return None, None
    log(f"learning this recording's sound: {len(lab)} heard notes, {len(doubt)} unheard left open, "
        f"{steps} steps ({part}, {dev})")
    path = adapt(y, lab, model, dev, steps=steps, part=part, log=log, check=check,
                 progress=lambda f: prog(0.8 * f), doubt=doubt, crop=crop)
    try:
        od = infer(y, path, dev, batch=4 if dev.startswith("cuda") else 2, check=check,
                   progress=lambda f: prog(0.8 + 0.2 * f))
        tr = to_transcription(od, thresholds_of(path))
    finally:
        _cache.pop((path, str(dev)), None)
        _thresholds.pop(path, None)
        try:
            os.remove(path)
        except OSError:
            pass
    log(f"listened again: {len(tr['notes'])} notes")
    return tr, f"learned:{part}{steps}"
