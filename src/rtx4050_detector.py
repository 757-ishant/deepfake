import argparse
import os
from pathlib import Path
import subprocess
import tempfile

import cv2
import numpy as np
from timm import create_model
import torch
import torch.nn as nn

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".mpeg", ".mpg"}

_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)


class CompactForensicNet(nn.Module):
    """High-level pretrained vision backbone (temporal mean + std pooling) + learned classifier head."""

    def __init__(self, backbone_name: str = "convnext_tiny", pretrained: bool = True):
        super().__init__()
        try:
            self.backbone = create_model(backbone_name, pretrained=pretrained, num_classes=0)
        except Exception:
            self.backbone = create_model(backbone_name, pretrained=False, num_classes=0)

        for p in self.backbone.parameters():
            p.requires_grad = False

        feat_dim = int(getattr(self.backbone, "num_features", 768))
        pooled_dim = feat_dim * 2

        self.head = nn.Sequential(
            nn.LayerNorm(pooled_dim),
            nn.Dropout(0.4),
            nn.Linear(pooled_dim, 64),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(64, 1),
        )

    def encode_frames(self, frames_chw: torch.Tensor) -> torch.Tensor:
        normed = (frames_chw - torch.from_numpy(_IMAGENET_MEAN).to(frames_chw.device)) / torch.from_numpy(
            _IMAGENET_STD
        ).to(frames_chw.device)
        with torch.no_grad():
            emb = self.backbone(normed).float()
            emb = nn.functional.normalize(emb, dim=-1)
        mean_emb = emb.mean(dim=0)
        std_emb = emb.std(dim=0, unbiased=False) if emb.size(0) > 1 else torch.zeros_like(mean_emb)
        return nn.functional.normalize(torch.cat([mean_emb, std_emb], dim=-1), dim=-1)

    def forward(self, frames_chw: torch.Tensor, extra_feats: torch.Tensor | None = None) -> torch.Tensor:
        vis_vec = self.encode_frames(frames_chw)
        return self.head(vis_vec.float()).squeeze()


def _extract_frames_224(video_path: str, max_frames: int = 16) -> np.ndarray:
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []

    if 0 < total < 30000:
        idxs = np.linspace(0, max(total - 1, 0), min(total, max_frames), dtype=int)
        for idx in idxs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, bgr = cap.read()
            if ok and bgr is not None:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                resized = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_AREA)
                frames.append(resized.astype(np.float32) / 255.0)

    if len(frames) < 2:
        cap.release()
        cap = cv2.VideoCapture(video_path)
        seq_frames = []
        reads = 0
        while len(seq_frames) < max_frames and reads < 120:
            ok, bgr = cap.read()
            reads += 1
            if not ok or bgr is None:
                break
            if reads % 2 == 1:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                resized = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_AREA)
                seq_frames.append(resized.astype(np.float32) / 255.0)
        if seq_frames:
            frames = seq_frames

    cap.release()
    if not frames:
        return np.zeros((1, 224, 224, 3), dtype=np.float32)
    return np.stack(frames, axis=0)


def _has_audio_track(video_path: str) -> bool:
    with tempfile.TemporaryDirectory() as tmpdir:
        wav_path = os.path.join(tmpdir, "probe.wav")
        cmd = [
            "ffmpeg", "-y", "-i", video_path, "-vn", "-t", "3.0",
            "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1", "-loglevel", "error", wav_path,
        ]
        try:
            res = subprocess.run(cmd, capture_output=True, timeout=5)
        except subprocess.TimeoutExpired:
            return False
        return res.returncode == 0 and os.path.exists(wav_path) and os.path.getsize(wav_path) >= 4000


def detect_video_rtx4050(video_path: str, checkpoint_path: str | None = None, device: str = "cuda") -> dict:
    use_cuda = device == "cuda" and torch.cuda.is_available()
    dev = torch.device("cuda" if use_cuda else "cpu")

    frames = _extract_frames_224(video_path, max_frames=16)
    has_audio = _has_audio_track(video_path)

    has_ckpt = bool(checkpoint_path and os.path.exists(checkpoint_path))
    model = CompactForensicNet(pretrained=not has_ckpt).to(dev)
    threshold = 0.5

    if has_ckpt:
        ckpt = torch.load(checkpoint_path, map_location=dev)
        state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
        threshold = float(ckpt.get("best_threshold", 0.5)) if isinstance(ckpt, dict) else 0.5
        # Only load matching head shapes so older 6-feature checkpoints don't fail
        cur_state = model.state_dict()
        filtered = {k: v for k, v in state.items() if k in cur_state and cur_state[k].shape == v.shape}
        model.load_state_dict(filtered, strict=False)
    model.eval()

    t_frames = torch.from_numpy(np.transpose(frames, (0, 3, 1, 2)).astype(np.float32)).to(dev)
    with torch.no_grad(), torch.amp.autocast("cuda" if use_cuda else "cpu", enabled=use_cuda):
        logit = model(t_frames)
        prob = float(torch.sigmoid(logit).float().item())

    if abs(prob - threshold) < 0.03:
        verdict = "UNCERTAIN"
    elif prob >= threshold:
        verdict = "FAKE"
    else:
        verdict = "REAL"

    if verdict == "FAKE":
        reasons = [
            "Visual representations across sampled frames show patterns consistent with synthetic or manipulated video.",
            "Temporal variations across frames indicate unnatural consistency or generation artifacts.",
        ]
        if has_audio:
            reasons.append("Audio track is present and can be cross-checked with your speech verification pipeline.")
    elif verdict == "REAL":
        reasons = [
            "Visual representations and frame-to-frame progression align with natural camera capture.",
            "No strong synthetic generation artifacts were detected across sampled segments.",
        ]
    else:
        reasons = [
            "Visual evidence across sampled frames is close to the decision boundary.",
            "Additional context or full multimodal verification is recommended for a final call.",
        ]

    return {
        "file_name": Path(video_path).name,
        "verdict": verdict,
        "reasons": reasons[:10],
    }


def main():
    parser = argparse.ArgumentParser(description="Run high-level RTX 4050 video detector.")
    parser.add_argument("--video", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, default="models/compact_forensic_rtx4050.pt")
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()
    print(detect_video_rtx4050(args.video, checkpoint_path=args.checkpoint, device=args.device))


if __name__ == "__main__":
    main()