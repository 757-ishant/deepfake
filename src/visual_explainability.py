import base64
from io import BytesIO
from pathlib import Path
import cv2
import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

NUM_FRAMES = 4
IMG_SIZE = 224


class VisualDeepfakeNet(nn.Module):
    """Matches exact architecture from 02_train_visual.py for weight loading."""
    def __init__(self, pretrained: bool = False, dropout: float = 0.3):
        super().__init__()
        self.backbone = timm.create_model("efficientnet_b0", pretrained=pretrained, num_classes=0)
        self.embed_dim = self.backbone.num_features
        self.head = nn.Sequential(
            nn.LayerNorm(self.embed_dim),
            nn.Dropout(dropout),
            nn.Linear(self.embed_dim, 1),
        )

    def forward(self, x):
        b, t, c, h, w = x.shape
        x = x.view(b * t, c, h, w)
        frame_embeds = self.backbone(x)
        frame_embeds = frame_embeds.view(b, t, -1)
        video_embed = frame_embeds.mean(dim=1)
        logit = self.head(video_embed).squeeze(-1)
        return logit, video_embed


def _sample_frames_with_timestamps(video_path: str, img_size: int = 224):
    """Returns 4 RGB frames, their timestamps (in seconds), and normalized tensors."""
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps is None or fps <= 0:
        fps = 25.0

    raw_frames = []
    timestamps = []

    if total_frames > 0:
        indices = np.linspace(
            max(0, int(total_frames * 0.10)),
            max(0, total_frames - 1),
            NUM_FRAMES,
            dtype=int,
        )
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ret, frame = cap.read()
            if ret and frame is not None:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frame = cv2.resize(frame, (img_size, img_size), interpolation=cv2.INTER_AREA)
                raw_frames.append(frame)
                timestamps.append(round(float(idx) / float(fps), 2))

    cap.release()

    if len(raw_frames) == 0:
        raw_frames = [np.zeros((img_size, img_size, 3), dtype=np.uint8) for _ in range(NUM_FRAMES)]
        timestamps = [0.0] * NUM_FRAMES
    while len(raw_frames) < NUM_FRAMES:
        raw_frames.append(raw_frames[-1].copy())
        timestamps.append(timestamps[-1])

    norm = transforms.Compose([
        transforms.ToPILImage(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    tensors = torch.stack([norm(f) for f in raw_frames[:NUM_FRAMES]], dim=0)  # [4, 3, 224, 224]
    return raw_frames[:NUM_FRAMES], timestamps[:NUM_FRAMES], tensors


def _numpy_to_base64(rgb_img: np.ndarray) -> str:
    pil_img = Image.fromarray(rgb_img)
    buf = BytesIO()
    pil_img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def get_visual_gradcam(
    video_path: str,
    checkpoint_path: str = "models/visual_efficientnet_b0.pt",
    device: str = "cuda",
    save_dir: str | None = None,
) -> dict:
    """
    Computes Grad-CAM heatmaps across the 4 sampled frames of a video.

    Returns:
        {
            "fake_prob": float,
            "logit": float,
            "timestamps": list[float],
            "frame_importance": list[float],      # relative activation strength per frame
            "overlays_rgb": list[np.ndarray],     # 4 RGB uint8 overlay images [224, 224, 3]
            "overlays_base64": list[str],         # base64 PNG strings ready for Streamlit/JSON
            "summary": str
        }
    """
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    model = VisualDeepfakeNet(pretrained=False).to(dev)
    ckpt = torch.load(checkpoint_path, map_location=dev)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    # Hook target: last convolutional layer of EfficientNet-B0
    target_layer = model.backbone.conv_head
    activations = []
    gradients = []

    def forward_hook(_, __, output):
        activations.append(output)

    def backward_hook(_, __, grad_output):
        gradients.append(grad_output[0])

    fh = target_layer.register_forward_hook(forward_hook)
    bh = target_layer.register_full_backward_hook(backward_hook)

    try:
        raw_frames, timestamps, video_tensor = _sample_frames_with_timestamps(video_path, IMG_SIZE)
        inp = video_tensor.unsqueeze(0).to(dev)  # [1, 4, 3, 224, 224]
        inp.requires_grad_(True)

        model.zero_grad()
        logit, _ = model(inp)
        fake_prob = float(torch.sigmoid(logit).item())

        # Backpropagate the deepfake logit (class 1 = FULL_SYNTHETIC)
        logit.backward()

        acts = activations[0].detach()   # [4, 1280, 7, 7]
        grads = gradients[0].detach()    # [4, 1280, 7, 7]

        # Global average pool gradients over spatial dims (H, W) -> channel weights [4, 1280, 1, 1]
        weights = grads.mean(dim=(2, 3), keepdim=True)
        cam = (weights * acts).sum(dim=1, keepdim=True)  # [4, 1, 7, 7]
        cam = F.relu(cam)

        # Upsample CAM to [4, 1, 224, 224]
        cam_up = F.interpolate(cam, size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False)
        cam_up = cam_up.squeeze(1).cpu().numpy()  # [4, 224, 224]

        overlays_rgb = []
        overlays_b64 = []
        frame_raw_scores = []

        if save_dir:
            Path(save_dir).mkdir(parents=True, exist_ok=True)

        for i in range(NUM_FRAMES):
            heatmap = cam_up[i]
            frame_raw_scores.append(float(heatmap.max()))

            h_min, h_max = heatmap.min(), heatmap.max()
            if h_max - h_min > 1e-8:
                heatmap_norm = (heatmap - h_min) / (h_max - h_min)
            else:
                heatmap_norm = np.zeros_like(heatmap)

            heatmap_uint8 = np.uint8(255 * heatmap_norm)
            heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
            heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)

            # Blend 60% original frame + 40% Grad-CAM heatmap
            overlay = cv2.addWeighted(raw_frames[i], 0.60, heatmap_color, 0.40, 0)
            overlays_rgb.append(overlay)
            overlays_b64.append(_numpy_to_base64(overlay))

            if save_dir:
                out_file = Path(save_dir) / f"gradcam_frame_{i+1}_{timestamps[i]}s.png"
                cv2.imwrite(str(out_file), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))

        total_score = sum(frame_raw_scores) + 1e-8
        frame_importance = [round(s / total_score, 4) for s in frame_raw_scores]
        peak_idx = int(np.argmax(frame_importance))

        verdict = "SYNTHETIC / DEEPFAKE" if fake_prob >= 0.5 else "REAL"
        summary = (
            f"Visual model predicts {verdict} ({fake_prob*100:.2f}% fake probability). "
            f"Strongest spatial artifact activation detected at t={timestamps[peak_idx]}s "
            f"(frame {peak_idx+1}/4, relative weight {frame_importance[peak_idx]*100:.1f}%)."
        )

        return {
            "fake_prob": fake_prob,
            "logit": float(logit.item()),
            "timestamps": timestamps,
            "frame_importance": frame_importance,
            "overlays_rgb": overlays_rgb,
            "overlays_base64": overlays_b64,
            "summary": summary,
        }
    finally:
        fh.remove()
        bh.remove()


if __name__ == "__main__":
    import pandas as pd

    df = pd.read_csv("data/splits.csv")
    sample_fake = df[(df["split"] == "test") & (df["label"] == 1)].iloc[0]
    res = get_visual_gradcam(sample_fake["video_path"], save_dir="outputs/gradcam_test")
    print("Sample ID:", sample_fake["sample_id"])
    print("Summary  :", res["summary"])
    print("Saved 4 Grad-CAM overlays to outputs/gradcam_test/")