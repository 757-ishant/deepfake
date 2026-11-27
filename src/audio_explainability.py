from pathlib import Path
import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
from transformers import Wav2Vec2Model

SAMPLE_RATE = 16000


class AttentiveStatsPooling(nn.Module):
    """Computes attention-weighted mean + standard deviation over temporal frames."""
    def __init__(self, in_dim: int):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.Tanh(),
            nn.Linear(128, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, D]
        weights = torch.softmax(self.attn(x), dim=1)               # [B, T, 1]
        mean = torch.sum(x * weights, dim=1)                   # [B, D]
        var = torch.sum(((x - mean.unsqueeze(1)) ** 2) * weights, dim=1)
        std = torch.sqrt(var.clamp(min=1e-6))                  # [B, D]
        return torch.cat([mean, std], dim=-1)                  # [B, 2*D]


class AudioDeepfakeNet(nn.Module):
    """Matches exact architecture from upgraded 03_train_audio.py for checkpoint loading."""
    def __init__(self, model_name: str = "facebook/wav2vec2-base", dropout: float = 0.3):
        super().__init__()
        self.backbone = Wav2Vec2Model.from_pretrained(model_name)
        hidden_dim = self.backbone.config.hidden_size            # 768
        self.pool = AttentiveStatsPooling(hidden_dim)
        self.embed_dim = hidden_dim * 2                        # 1536
        self.proj = nn.Sequential(
            nn.LayerNorm(self.embed_dim),
            nn.Dropout(dropout),
            nn.Linear(self.embed_dim, 768),
            nn.GELU(),
        )
        self.classifier = nn.Sequential(
            nn.LayerNorm(768),
            nn.Dropout(dropout),
            nn.Linear(768, 1),
        )

    def forward(self, input_values):
        outputs = self.backbone(input_values)
        hidden = outputs.last_hidden_state                     # [B, T_frames, 768]
        stats = self.pool(hidden)                              # [B, 1536]
        pooled = self.proj(stats)                              # [B, 768]
        logit = self.classifier(pooled).squeeze(-1)            # [B]
        return logit, pooled, hidden


def get_audio_attribution(
    wav_path: str,
    checkpoint_path: str = "models/audio_wav2vec2.pt",
    device: str = "cuda",
) -> dict:
    """
    Computes temporal frame-level attribution over the audio timeline using
    Gradient x Activation saliency on Wav2Vec2 hidden states (~20ms resolution).

    Returns:
        {
            "timestamps": list[float],   # time in seconds for each temporal bin
            "scores": list[float],       # normalized importance scores in [0.0, 1.0]
            "fake_prob": float,          # overall predicted probability of deepfake
            "summary": str               # human-readable explanation of peak suspicious window
        }
    """
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(checkpoint_path, map_location=dev)
    model_name = ckpt.get("model_name", "facebook/wav2vec2-base")
    max_seconds = float(ckpt.get("max_seconds", 8.0))

    model = AudioDeepfakeNet(model_name=model_name).to(dev)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    wav, sr = sf.read(wav_path, dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)

    if len(wav) == 0:
        return {
            "timestamps": [0.0],
            "scores": [0.0],
            "fake_prob": 0.0,
            "summary": "Empty audio track detected.",
        }

    peak = np.max(np.abs(wav))
    if peak > 1e-6:
        wav = wav / peak

    # Cap at max_seconds (up to 12s safely fits in 6GB VRAM for single-sample inference)
    max_samples = int(SAMPLE_RATE * min(max(max_seconds, 8.0), 12.0))
    wav = wav[:max_samples]
    duration_sec = len(wav) / float(SAMPLE_RATE)

    inp = torch.from_numpy(wav).unsqueeze(0).to(dev)  # [1, L]
    model.zero_grad()

    logit, _, hidden = model(inp)
    hidden.retain_grad()
    fake_prob = float(torch.sigmoid(logit).item())

    # Backprop deepfake logit to get temporal hidden-state sensitivity
    logit.backward()

    # Gradient * Activation L2 norm per temporal frame -> [T_frames]
    grad_act = (hidden.grad * hidden).detach().squeeze(0)  # [T_frames, 768]
    frame_scores = torch.norm(grad_act, p=2, dim=-1).cpu().numpy()

    # Smooth with a small moving average (~0.2s window = 10 frames at 50Hz) for clean UI plotting
    kernel_size = min(10, max(1, len(frame_scores)))
    if kernel_size > 1:
        kernel = np.ones(kernel_size) / kernel_size
        frame_scores = np.convolve(frame_scores, kernel, mode="same")

    s_min, s_max = float(frame_scores.min()), float(frame_scores.max())
    if s_max - s_min > 1e-8:
        norm_scores = (frame_scores - s_min) / (s_max - s_min)
    else:
        norm_scores = np.zeros_like(frame_scores)

    num_frames = len(norm_scores)
    timestamps = [round(float(t), 2) for t in np.linspace(0.0, duration_sec, num_frames)]
    scores_list = [round(float(s), 4) for s in norm_scores]

    peak_idx = int(np.argmax(norm_scores))
    peak_time = timestamps[peak_idx]
    win_start = max(0.0, round(peak_time - 0.25, 2))
    win_end = min(round(duration_sec, 2), round(peak_time + 0.25, 2))

    verdict = "SYNTHETIC / CLONED SPEECH" if fake_prob >= 0.5 else "AUTHENTIC HUMAN SPEECH"
    summary = (
        f"Audio model predicts {verdict} ({fake_prob*100:.2f}% fake probability). "
        f"Highest acoustic anomaly concentration detected between {win_start}s and {win_end}s."
    )

    return {
        "timestamps": timestamps,
        "scores": scores_list,
        "fake_prob": fake_prob,
        "summary": summary,
    }


if __name__ == "__main__":
    import pandas as pd

    df = pd.read_csv("data/splits.csv")
    sample_fake = df[(df["split"] == "test") & (df["label"] == 1)].iloc[0]
    res = get_audio_attribution(sample_fake["wav_path"])
    print("Sample ID :", sample_fake["sample_id"])
    print("Fake Prob :", round(res["fake_prob"], 4))
    print("Points    :", len(res["timestamps"]))
    print("Summary   :", res["summary"])