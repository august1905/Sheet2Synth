"""The listener's network: Kong et al.'s high-resolution piano transcription
CRNN ("High-resolution Piano Transcription with Pedals by Regressing Onset and
Offset Times", 2020), the model behind ByteDance's piano_transcription_inference
(MIT License, Qiuqiang Kong). Layer names match that package, so its checkpoint
loads unchanged; the log-mel front end is plain torch (torch.stft) instead of
torchlibrosa, with the checkpoint's own mel matrix, so no librosa is needed.

Input: mono float audio at 16 kHz, (batch, samples). Output: 100 frames/s,
88 keys (A0..C8)."""
import torch
import torch.nn as nn
import torch.nn.functional as F

SR = 16000
FPS = 100
HOP = SR // FPS
N_FFT = 2048
N_MELS = 229
KEYS = 88
BEGIN_NOTE = 21          # MIDI note of key 0 (A0)
VELOCITY_SCALE = 128
MOMENTUM = 0.01
MIDFEAT = 1792           # 128 channels x 14 mel bins after 4 poolings


class LogMel(nn.Module):
    """|STFT|^2 (hann 2048, hop 160, centred, reflect pad) -> mel (229 bands,
    30 Hz..8 kHz, librosa's Slaney filters) -> 10 log10(max(x, 1e-10))."""

    def __init__(self, mel_w=None):
        super().__init__()
        self.register_buffer("window", torch.hann_window(N_FFT, periodic=True), persistent=False)
        self.register_buffer("mel_w", mel_w if mel_w is not None else torch.zeros(N_FFT // 2 + 1, N_MELS))

    def forward(self, x):                                   # (B, T) -> (B, 1, frames, mels)
        # always float32: under fp16 autocast the power spectrum overflows in the matmul (NaNs)
        with torch.autocast(device_type=x.device.type, enabled=False):
            spec = torch.stft(x.float(), N_FFT, HOP, N_FFT, self.window, center=True, pad_mode="reflect",
                              return_complex=True)
            power = spec.real ** 2 + spec.imag ** 2          # (B, freq, frames)
            mel = torch.matmul(power.transpose(1, 2), self.mel_w.float())
            return (10.0 * torch.log10(torch.clamp(mel, min=1e-10)))[:, None]


class ConvBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, 1, 1, bias=False)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout, MOMENTUM)
        self.bn2 = nn.BatchNorm2d(cout, MOMENTUM)

    def forward(self, x):
        x = F.relu_(self.bn1(self.conv1(x)))
        x = F.relu_(self.bn2(self.conv2(x)))
        return F.avg_pool2d(x, kernel_size=(1, 2))


class Acoustic(nn.Module):
    """AcousticModelCRnn8Dropout: 4 conv blocks (frequency pooling only), a
    768-unit projection and a 2-layer bidirectional GRU, sigmoid outputs."""

    def __init__(self, classes):
        super().__init__()
        self.conv_block1 = ConvBlock(1, 48)
        self.conv_block2 = ConvBlock(48, 64)
        self.conv_block3 = ConvBlock(64, 96)
        self.conv_block4 = ConvBlock(96, 128)
        self.fc5 = nn.Linear(MIDFEAT, 768, bias=False)
        self.bn5 = nn.BatchNorm1d(768, momentum=MOMENTUM)
        self.gru = nn.GRU(768, 256, num_layers=2, bias=True, batch_first=True, dropout=0., bidirectional=True)
        self.fc = nn.Linear(512, classes, bias=True)

    def logits(self, x):
        for blk in (self.conv_block1, self.conv_block2, self.conv_block3, self.conv_block4):
            x = F.dropout(blk(x), p=0.2, training=self.training)
        x = x.transpose(1, 2).flatten(2)
        x = F.relu(self.bn5(self.fc5(x).transpose(1, 2)).transpose(1, 2))
        x = F.dropout(x, p=0.5, training=self.training)
        x, _ = self.gru(x)
        x = F.dropout(x, p=0.5, training=self.training)
        return self.fc(x)

    def forward(self, x):
        return torch.sigmoid(self.logits(x).float())


class NoteModel(nn.Module):
    """Regress_onset_offset_frame_velocity_CRNN: onset/offset regression, frame
    and velocity heads; onsets are conditioned on velocity, frames on onsets
    and offsets."""

    def __init__(self, mel_w=None):
        super().__init__()
        self.logmel = LogMel(mel_w)
        self.bn0 = nn.BatchNorm2d(N_MELS, MOMENTUM)
        self.frame_model = Acoustic(KEYS)
        self.reg_onset_model = Acoustic(KEYS)
        self.reg_offset_model = Acoustic(KEYS)
        self.velocity_model = Acoustic(KEYS)
        self.reg_onset_gru = nn.GRU(KEYS * 2, 256, num_layers=1, bias=True, batch_first=True, bidirectional=True)
        self.reg_onset_fc = nn.Linear(512, KEYS, bias=True)
        self.frame_gru = nn.GRU(KEYS * 3, 256, num_layers=1, bias=True, batch_first=True, bidirectional=True)
        self.frame_fc = nn.Linear(512, KEYS, bias=True)

    def features(self, audio):
        x = self.logmel(audio).transpose(1, 3)
        return self.bn0(x).transpose(1, 3)

    def forward(self, audio, with_logits=False):
        """Probabilities (float32) per head; with_logits adds the pre-sigmoid
        scores ("<head>_logits") for a numerically stable training loss (a
        sigmoid rounded to 1.0 under fp16 would give a confident mistake no
        gradient)."""
        x = self.features(audio)
        frame = self.frame_model(x)
        onset = self.reg_onset_model(x)
        offset_l = self.reg_offset_model.logits(x)
        offset = torch.sigmoid(offset_l.float())
        velocity_l = self.velocity_model.logits(x)
        velocity = torch.sigmoid(velocity_l.float())
        h, _ = self.reg_onset_gru(torch.cat((onset, (onset ** 0.5) * velocity.detach()), dim=2))
        onset_l = self.reg_onset_fc(F.dropout(h, p=0.5, training=self.training))
        onset = torch.sigmoid(onset_l.float())
        h, _ = self.frame_gru(torch.cat((frame, onset.detach(), offset.detach()), dim=2))
        frame_l = self.frame_fc(F.dropout(h, p=0.5, training=self.training))
        frame = torch.sigmoid(frame_l.float())
        out = {"reg_onset_output": onset, "reg_offset_output": offset,
               "frame_output": frame, "velocity_output": velocity}
        if with_logits:
            out.update(reg_onset_logits=onset_l, reg_offset_logits=offset_l,
                       frame_logits=frame_l, velocity_logits=velocity_l)
        return out


class PedalModel(nn.Module):
    """Regress_pedal_CRNN: sustain-pedal onset/offset regression and frames."""

    def __init__(self, mel_w=None):
        super().__init__()
        self.logmel = LogMel(mel_w)
        self.bn0 = nn.BatchNorm2d(N_MELS, MOMENTUM)
        self.reg_pedal_onset_model = Acoustic(1)
        self.reg_pedal_offset_model = Acoustic(1)
        self.reg_pedal_frame_model = Acoustic(1)

    def forward(self, audio):
        x = self.logmel(audio).transpose(1, 3)
        x = self.bn0(x).transpose(1, 3)
        return {"reg_pedal_onset_output": self.reg_pedal_onset_model(x),
                "reg_pedal_offset_output": self.reg_pedal_offset_model(x),
                "pedal_frame_output": self.reg_pedal_frame_model(x)}


_TORCHLIBROSA = ("spectrogram_extractor.", "logmel_extractor.")


def from_bytedance(state):
    """A ByteDance state dict (checkpoint["model"]["note_model"] or
    ["pedal_model"]) -> (our state dict, mel matrix). Raises on any key that
    doesn't map, so a silent half-load can't happen."""
    mel_w = state["logmel_extractor.melW"].float()
    out = {k: v for k, v in state.items() if not k.startswith(_TORCHLIBROSA)}
    out["logmel.mel_w"] = mel_w
    return out, mel_w


def load_bytedance(path, device="cpu"):
    """(NoteModel, PedalModel) with ByteDance's weights, strictly loaded."""
    ck = torch.load(path, map_location="cpu", weights_only=False)["model"]
    models = []
    for key, cls in (("note_model", NoteModel), ("pedal_model", PedalModel)):
        sd, mel_w = from_bytedance(ck[key])
        m = cls(mel_w)
        m.load_state_dict(sd, strict=True)
        models.append(m.to(device).eval())
    return tuple(models)
