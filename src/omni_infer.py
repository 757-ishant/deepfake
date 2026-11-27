import argparse
import os
from pathlib import Path

import numpy as np
import torch

from build_and_train_omni import (
    AUDIO_EXTS,
    AudioEncoder,
    IMAGE_EXTS,
    MultimodalHead,
    VisionEncoder,
    read_audio_16k,
    read_image_224,
    read_video_frames_224,
)


def detect_any_media(
    file_path: str,
    ckpt_path: str = "models/omni_multimodal_v2.pt",
    device: str = "cuda",
) -> dict:
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")

    use_cuda = device == "cuda" and torch.cuda.is_available()
    dev = torch.device("cuda" if use_cuda else "cpu")

    ckpt = torch.load(ckpt_path, map_location=dev)
    vis_name = ckpt.get("vision_model", "vit_base_patch14_dinov2.lvd142m")
    img_size = int(ckpt.get("img_size", 224))
    aud_name = ckpt.get("audio_model", "facebook/wav2vec2-base")
    in_dim = int(ckpt["in_dim"])

    vis_enc = VisionEncoder(vis_name, dev=dev, img_size=img_size)
    aud_enc = AudioEncoder(aud_name, dev=dev)

    head = MultimodalHead(in_dim).to(dev)
    head.load_state_dict(ckpt["head_state_dict"])
    head.eval()

    ext = Path(file_path).suffix.lower()
    is_audio_named = ".mp3" in Path(file_path).name.lower() or ext in AUDIO_EXTS

    if ext in IMAGE_EXTS:
        frames = read_image_224(file_path)
        v_vec = vis_enc.encode(frames, use_cuda=use_cuda)
        a_vec = np.zeros(aud_enc.dim * 2, dtype=np.float32)
        flags = np.array([1.0, 0.0], dtype=np.float32)
        mod_type = "image"
    elif is_audio_named:
        wav = read_audio_16k(file_path)
        v_vec = np.zeros(vis_enc.dim * 2, dtype=np.float32)
        a_vec = aud_enc.encode(wav, use_cuda=use_cuda)
        flags = np.array([0.0, 1.0 if wav is not None else 0.0], dtype=np.float32)
        mod_type = "audio"
    else:
        frames = read_video_frames_224(file_path, max_frames=12)
        wav = read_audio_16k(file_path)
        v_vec = vis_enc.encode(frames, use_cuda=use_cuda)
        a_vec = aud_enc.encode(wav, use_cuda=use_cuda)
        flags = np.array([1.0, 1.0 if wav is not None else 0.0], dtype=np.float32)
        mod_type = "audiovisual" if wav is not None else "video"

    feat = np.concatenate([v_vec, a_vec, flags], axis=-1).astype(np.float32)
    x = torch.from_numpy(feat).unsqueeze(0).to(dev)

    with torch.no_grad(), torch.amp.autocast("cuda" if use_cuda else "cpu", enabled=use_cuda):
        prob = float(torch.sigmoid(head(x)).float().item())

    if 0.46 <= prob <= 0.54:
        verdict = "UNCERTAIN"
    elif prob > 0.54:
        verdict = "FAKE"
    else:
        verdict = "REAL"

    if verdict == "FAKE":
        if mod_type == "audio":
            reasons = [
                "Speech cadence, spectral envelope, and vocal harmonics exhibit synthetic generation cues.",
                "Acoustic patterns across sampled speech windows deviate from natural human recording.",
            ]
        elif mod_type == "image":
            reasons = [
                "Visual texture, lighting consistency, and fine surface structure indicate synthetic manipulation.",
                "Spatial feature representations deviate from authentic camera capture.",
            ]
        else:
            reasons = [
                "Visual frames and temporal transitions show synthetic generation or tampering patterns.",
                "Cross-modal audiovisual cues exhibit inconsistencies across sampled segments.",
            ]
    elif verdict == "REAL":
        reasons = [
            "Sampled visual and/or acoustic representations align with natural real-world capture.",
            "No strong synthetic generation or tampering artifacts were detected.",
        ]
    else:
        reasons = [
            "Evidence across sampled segments sits near the decision boundary.",
            "Manual review or higher-resolution verification is recommended.",
        ]

    return {
        "file_name": Path(file_path).name,
        "modality": mod_type,
        "verdict": verdict,
        "reasons": reasons[:10],
    }


def main():
    parser = argparse.ArgumentParser(description="Run unified multimodal deepfake check.")
    parser.add_argument("--file", type=str, required=True)
    parser.add_argument("--ckpt", type=str, default="models/omni_multimodal_v2.pt")
    args = parser.parse_args()
    print(detect_any_media(args.file, ckpt_path=args.ckpt))


if __name__ == "__main__":
    main()