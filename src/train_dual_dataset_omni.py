import argparse
import csv
import os
from pathlib import Path

from datasets import Audio, Features, Value, load_dataset
import numpy as np
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from train_omni_pro import (
    GatedResidualFusionHead,
    extract_features_sequentially,
    find_optimal_threshold,
    load_manifest_rows,
    set_seed,
)


def _save_audio_field(aud_val, out_base: Path) -> Path | None:
    if aud_val is None:
        return None
    if isinstance(aud_val, (bytes, bytearray)):
        p = out_base.with_suffix(".wav")
        p.write_bytes(bytes(aud_val))
        return p
    if hasattr(aud_val, "read"):
        p = out_base.with_suffix(".wav")
        p.write_bytes(aud_val.read())
        return p
    if isinstance(aud_val, dict):
        src_path = aud_val.get("path")
        ext = Path(src_path).suffix.lower() if src_path else ".wav"
        if not ext:
            ext = ".wav"
        p = out_base.with_suffix(ext)
        if aud_val.get("bytes") is not None:
            p.write_bytes(aud_val["bytes"])
            return p
        if src_path and os.path.exists(src_path):
            p.write_bytes(Path(src_path).read_bytes())
            return p
    return None


def stream_dfbench_speech(out_dir: Path, limit: int = 240) -> list[tuple[str, str, int]]:
    """Streams balanced real (0) and fake (1) audio clips from DFBench/DFBench_Speech25."""
    rows: list[tuple[str, str, int]] = []
    target_each = max(1, limit // 2)
    real_n, fake_n = 0, 0

    print(f"[Second Dataset] Streaming DFBench/DFBench_Speech25 (target {target_each} real + {target_each} fake)...", flush=True)
    try:
        ds = load_dataset("DFBench/DFBench_Speech25", split="train", streaming=True)
        if getattr(ds, "features", None):
            new_feats = {}
            for col, feat in ds.features.items():
                if isinstance(feat, Audio):
                    new_feats[col] = Value("binary")
                else:
                    new_feats[col] = feat
            ds = ds.cast(Features(new_feats))
        ds = ds.decode(False)
    except Exception as e:
        print(f"  [warn] Could not configure DFBench/DFBench_Speech25 stream: {e}", flush=True)
        return rows

    try:
        for idx, row in enumerate(ds):
            if real_n >= target_each and fake_n >= target_each:
                break

            raw_lbl = str(row.get("label", "")).strip().lower()
            if raw_lbl in {"real", "0", "bonafide"}:
                if real_n >= target_each:
                    continue
                is_fake = 0
            elif raw_lbl in {"fake", "1", "spoof"}:
                if fake_n >= target_each:
                    continue
                is_fake = 1
            else:
                continue

            aud_field = None
            for k in ["audio", "file", "path"]:
                if k in row and row[k] is not None:
                    aud_field = row[k]
                    break
            if aud_field is None:
                for v in row.values():
                    if isinstance(v, (bytes, bytearray, dict)):
                        aud_field = v
                        break

            sub = "fake" if is_fake == 1 else "real"
            folder = out_dir / sub
            folder.mkdir(parents=True, exist_ok=True)
            saved = _save_audio_field(aud_field, folder / f"speech25_{idx:06d}")
            if saved is not None and saved.exists() and saved.stat().st_size > 0:
                rows.append((str(saved), "audio", is_fake))
                if is_fake == 1:
                    fake_n += 1
                else:
                    real_n += 1
    except Exception as e:
        print(f"  [warn] Stopped DFBench_Speech25 stream early (kept {len(rows)} saved clips): {e}", flush=True)

    print(f"  Saved DFBench_Speech25 audio -> real={real_n}, fake={fake_n}", flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description="Train multimodal detector on OmniFake-SET + DFBench_Speech25.")
    parser.add_argument("--omni-manifest", type=str, default="data/omni_manifest.csv")
    parser.add_argument("--speech-dir", type=str, default="data/speech_set")
    parser.add_argument("--speech-limit", type=int, default=240)
    parser.add_argument("--manifest-out", type=str, default="data/dual_manifest.csv")
    parser.add_argument("--cache-path", type=str, default="data/embeddings_dual_cache.npz")
    parser.add_argument(
        "--vision-models",
        nargs="+",
        default=["vit_base_patch14_dinov2.lvd142m", "swin_base_patch4_window7_224.ms_in22k_ft_in1k"],
    )
    parser.add_argument(
        "--audio-models",
        nargs="+",
        default=["facebook/wav2vec2-base", "facebook/hubert-base-ls960"],
    )
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--max-frames", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--lr", type=float, default=4e-4)
    parser.add_argument("--out-ckpt", type=str, default="models/omni_dual_dataset.pt")
    args = parser.parse_args()

    set_seed(42)
    use_cuda = torch.cuda.is_available()
    dev = torch.device("cuda" if use_cuda else "cpu")
    print(f"Device: {dev} | AMP: {use_cuda}", flush=True)

    omni_rows = load_manifest_rows(args.omni_manifest)
    speech_rows = stream_dfbench_speech(Path(args.speech_dir), limit=args.speech_limit)

    seen = set()
    combined: list[tuple[str, str, int]] = []
    for p, m, l in omni_rows + speech_rows:
        if p not in seen:
            seen.add(p)
            combined.append((p, m, l))

    if len(combined) < 10:
        print(f"Too few samples ({len(combined)}).", flush=True)
        return

    os.makedirs(os.path.dirname(args.manifest_out), exist_ok=True)
    with open(args.manifest_out, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["filepath", "modality", "label"])
        w.writerows(combined)
    print(f"Combined manifest saved ({len(combined)} rows) -> {args.manifest_out}", flush=True)

    x_all, y_all = extract_features_sequentially(
        combined, args.vision_models, args.audio_models, args.img_size, args.max_frames, dev, use_cuda
    )
    os.makedirs(os.path.dirname(args.cache_path), exist_ok=True)
    np.savez_compressed(args.cache_path, x_all=x_all, y_all=y_all)

    classes, counts = np.unique(y_all.astype(int), return_counts=True)
    if len(classes) < 2 or min(counts) < 2:
        print("Need at least 2 real and 2 fake samples.", flush=True)
        return

    n_splits = min(5, int(min(counts)))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    oof_probs = np.zeros(len(y_all), dtype=np.float32)

    for fold, (tr_idx, va_idx) in enumerate(skf.split(x_all, y_all.astype(int)), start=1):
        head = GatedResidualFusionHead(x_all.shape[1]).to(dev)
        loader = DataLoader(
            TensorDataset(torch.from_numpy(x_all[tr_idx]), torch.from_numpy(y_all[tr_idx])),
            batch_size=max(1, min(args.batch_size, len(tr_idx))),
            shuffle=True,
        )
        opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=2.5e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(args.epochs, 1))
        crit = nn.BCEWithLogitsLoss()

        for _ in range(args.epochs):
            head.train()
            for xb, yb in loader:
                xb, yb = xb.to(dev, non_blocking=True), yb.to(dev, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda" if use_cuda else "cpu", enabled=use_cuda):
                    loss = crit(head(xb), yb)
                loss.backward()
                opt.step()
            sched.step()

        head.eval()
        with torch.no_grad(), torch.amp.autocast("cuda" if use_cuda else "cpu", enabled=use_cuda):
            oof_probs[va_idx] = torch.sigmoid(head(torch.from_numpy(x_all[va_idx]).to(dev))).float().cpu().numpy()
        print(f"Fold {fold}/{n_splits} Acc (@0.50): {accuracy_score(y_all[va_idx].astype(int), oof_probs[va_idx] >= 0.5) * 100:.2f}%", flush=True)

    best_thresh = find_optimal_threshold(y_all.astype(int), oof_probs)
    cv_acc = float(accuracy_score(y_all.astype(int), oof_probs >= best_thresh))
    cv_auc = float(roc_auc_score(y_all.astype(int), oof_probs))
    print(f"Dual-Dataset OOF Acc (@{best_thresh:.2f}): {cv_acc * 100:.2f}% | OOF AUC: {cv_auc:.4f}", flush=True)

    final_head = GatedResidualFusionHead(x_all.shape[1]).to(dev)
    full_loader = DataLoader(
        TensorDataset(torch.from_numpy(x_all), torch.from_numpy(y_all)),
        batch_size=max(1, min(args.batch_size, len(y_all))),
        shuffle=True,
    )
    opt = torch.optim.AdamW(final_head.parameters(), lr=args.lr, weight_decay=2.5e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(args.epochs, 1))
    crit = nn.BCEWithLogitsLoss()
    for _ in range(args.epochs):
        final_head.train()
        for xb, yb in full_loader:
            xb, yb = xb.to(dev, non_blocking=True), yb.to(dev, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda" if use_cuda else "cpu", enabled=use_cuda):
                loss = crit(final_head(xb), yb)
            loss.backward()
            opt.step()
        sched.step()

    out_dir = os.path.dirname(args.out_ckpt)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    torch.save(
        {
            "head_state_dict": {k: v.cpu() for k, v in final_head.state_dict().items()},
            "in_dim": int(x_all.shape[1]),
            "vision_models": args.vision_models,
            "audio_models": args.audio_models,
            "img_size": args.img_size,
            "max_frames": args.max_frames,
            "best_threshold": best_thresh,
            "cv_acc": cv_acc,
            "cv_auc": cv_auc,
        },
        args.out_ckpt,
    )
    print(f"Saved dual-dataset checkpoint -> '{args.out_ckpt}'", flush=True)


if __name__ == "__main__":
    main()