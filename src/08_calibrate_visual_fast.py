import os
from pathlib import Path
import subprocess
import tempfile
import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from timm import create_model
import torch
import torch.nn as nn
from torchvision import transforms
from tqdm import tqdm

REAL_DIR = Path("data/realworld_cal/real")
FAKE_DIR = Path("data/realworld_cal/fake")
SPLITS_CSV = "data/splits.csv"
IMAGE_CKPT = Path("models/image_efficientnet_b0.pt")

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".mpeg", ".mpg"}


class DualStreamForensicImageNet(nn.Module):
    def __init__(self, pretrained: bool = False, dropout: float = 0.35):
        super().__init__()
        self.rgb_backbone = create_model("convnext_tiny", pretrained=pretrained, num_classes=0)
        self.hpf = nn.Conv2d(3, 16, kernel_size=3, padding=1, bias=False)
        with torch.no_grad():
            kernel = torch.tensor([[-1.0, -1.0, -1.0], [-1.0, 8.0, -1.0], [-1.0, -1.0, -1.0]]) / 8.0
            for i in range(16):
                self.hpf.weight[i, i % 3] = kernel

        self.noise_net = nn.Sequential(
            nn.BatchNorm2d(16),
            nn.GELU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        in_dim = self.rgb_backbone.num_features + 64
        self.head = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Dropout(dropout),
            nn.Linear(in_dim, 1),
        )

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat([self.rgb_backbone(x), self.noise_net(self.hpf(x))], dim=-1)


def extract_frames_ffmpeg(video_path: Path, max_frames: int = 4) -> list[Image.Image]:
    """Extracts up to 4 keyframes via FFmpeg without hanging on .mpeg containers."""
    pils = []
    with tempfile.TemporaryDirectory() as tmpdir:
        out_pattern = os.path.join(tmpdir, "frame_%02d.jpg")
        subprocess.run(
            [
                "ffmpeg", "-y", "-i", str(video_path),
                "-vf", "fps=1", "-frames:v", str(max_frames),
                "-q:v", "2", "-loglevel", "error", out_pattern,
            ],
            capture_output=True,
            timeout=15,
        )
        for jpg in sorted(Path(tmpdir).glob("frame_*.jpg")):
            pils.append(Image.open(jpg).convert("RGB"))
    return pils


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(IMAGE_CKPT, map_location=device)
    crop_size = int(ckpt.get("img_size", 320))

    model = DualStreamForensicImageNet(pretrained=False).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    norm = transforms.Compose([
        transforms.Resize((crop_size, crop_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    tensors, y_labels, weights = [], [], []

    # 80 anchor frames from OmniFake-SET
    if os.path.exists(SPLITS_CSV):
        df = pd.read_csv(SPLITS_CSV).sample(frac=1.0, random_state=42).head(80)
        for _, row in tqdm(df.iterrows(), total=len(df), desc="Anchor frames"):
            vp = str(row.get("video_path", ""))
            if not os.path.exists(vp):
                continue
            cap = cv2.VideoCapture(vp)
            ok, frame = cap.read()
            cap.release()
            if not ok or frame is None:
                continue
            pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            tensors.append(norm(pil))
            y_labels.append(0 if str(row["label"]).strip().upper() in {"0", "REAL", "AUTHENTIC"} else 1)
            weights.append(1.0)

    # Extract real-world images & video frames safely via FFmpeg (upweighted 12x)
    cal_files = [
        (p, lbl)
        for folder, lbl in [(REAL_DIR, 0), (FAKE_DIR, 1)]
        for p in folder.rglob("*")
        if p.is_file() and p.suffix.lower() in (IMAGE_EXTS | VIDEO_EXTS)
    ]

    rw_files = 0
    for p, lbl in tqdm(cal_files, desc="Real-world visuals"):
        ext = p.suffix.lower()
        pils = []
        if ext in IMAGE_EXTS:
            pils.append(ImageOps.exif_transpose(Image.open(p)).convert("RGB"))
        elif ext in VIDEO_EXTS:
            pils.extend(extract_frames_ffmpeg(p, max_frames=4))
        if pils:
            rw_files += 1
            for pil in pils:
                tensors.append(norm(pil))
                y_labels.append(lbl)
                weights.append(12.0)

    feats = []
    with torch.no_grad():
        for i in range(0, len(tensors), 16):
            batch = torch.stack(tensors[i : i + 16]).to(device)
            with torch.amp.autocast("cuda"):
                f = model.extract_features(batch).float().cpu().numpy()
            feats.append(f)

    X = np.concatenate(feats, axis=0)
    y = np.array(y_labels)
    w = np.array(weights)

    with torch.no_grad():
        ln_X = model.head[0](torch.tensor(X, dtype=torch.float32, device=device)).cpu().numpy()

    clf = LogisticRegression(C=0.25, max_iter=1000, class_weight="balanced")
    clf.fit(ln_X, y, sample_weight=w)

    with torch.no_grad():
        model.head[2].weight.copy_(torch.tensor(clf.coef_, dtype=torch.float32, device=device))
        model.head[2].bias.copy_(torch.tensor(clf.intercept_, dtype=torch.float32, device=device))

    probs = clf.predict_proba(ln_X)[:, 1]
    auc = roc_auc_score(y, probs)
    bal = balanced_accuracy_score(y, (probs >= 0.5).astype(int))
    print(f"\nCalibrated Visual/Image Head ({rw_files} real-world files) -> AUC: {auc:.4f} | Balanced Acc: {bal*100:.2f}%")

    ckpt["model_state_dict"] = model.state_dict()
    ckpt["optimal_threshold"] = 0.50
    ckpt["calibrated_realworld"] = True
    torch.save(ckpt, IMAGE_CKPT)
    print(f"Saved calibrated image/visual model to {IMAGE_CKPT}!")


if __name__ == "__main__":
    main()