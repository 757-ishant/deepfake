import os
import shutil
from pathlib import Path
import pandas as pd
from datasets import load_dataset, Video
from sklearn.model_selection import train_test_split
from tqdm import tqdm

# Configuration
DATA_DIR = Path("data")
VIDEO_DIR = DATA_DIR / "raw_videos"
AUDIO_DIR = DATA_DIR / "audio_wav"
SPLITS_PATH = DATA_DIR / "splits.csv"
SEED = 42


def save_video_file(video_obj, out_path: Path) -> bool:
    """Saves raw video bytes/path from Hugging Face Video(decode=False)."""
    if out_path.exists() and out_path.stat().st_size > 0:
        return True

    try:
        if isinstance(video_obj, dict):
            if video_obj.get("bytes"):
                with open(out_path, "wb") as f:
                    f.write(video_obj["bytes"])
                return True
            if video_obj.get("path") and os.path.exists(video_obj["path"]):
                shutil.copy2(video_obj["path"], out_path)
                return True

        if isinstance(video_obj, str) and os.path.exists(video_obj):
            shutil.copy2(video_obj, out_path)
            return True
    except Exception as e:
        print(f"[ERROR] Failed saving {out_path.name}: {e}")
        return False

    return False


def main():
    VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading ONLY 'audiovisual' config of Zlatan-Ye/OmniFake-SET...")
    ds = load_dataset("Zlatan-Ye/OmniFake-SET", name="audiovisual")

    # Disable torchcodec auto-decoding so we can write raw MP4 bytes directly
    ds = ds.cast_column("video", Video(decode=False))

    records = []

    for hf_split in ["train", "test"]:
        split_ds = ds[hf_split]
        print(f"\nExtracting {hf_split} videos ({len(split_ds)} samples)...")

        for row in tqdm(split_ds):
            sample_id = str(row["id"])
            raw_label = str(row["label"]).strip().upper()
            binary_label = 0 if raw_label == "REAL" else 1

            video_path = VIDEO_DIR / f"{sample_id}.mp4"
            wav_path = AUDIO_DIR / f"{sample_id}.wav"

            if not save_video_file(row["video"], video_path):
                print(f"[WARN] Skipping {sample_id}: could not extract video.")
                continue

            records.append(
                {
                    "sample_id": sample_id,
                    "hf_split": hf_split,
                    "raw_label": raw_label,
                    "label": binary_label,
                    "video_path": str(video_path.as_posix()),
                    "wav_path": str(wav_path.as_posix()),
                }
            )

    df = pd.DataFrame(records)

    # Deterministic 85/15 stratified split on HF 'train' (matches Laptop B 100%)
    train_val_df = df[df["hf_split"] == "train"].copy()
    test_df = df[df["hf_split"] == "test"].copy()
    test_df["split"] = "test"

    train_idx, val_idx = train_test_split(
        train_val_df.index,
        test_size=0.15,
        random_state=SEED,
        stratify=train_val_df["label"],
    )
    train_val_df.loc[train_idx, "split"] = "train"
    train_val_df.loc[val_idx, "split"] = "val"

    final_df = pd.concat([train_val_df, test_df], ignore_index=True)
    final_df.to_csv(SPLITS_PATH, index=False)

    print(f"\nDone! Saved {len(final_df)} rows to {SPLITS_PATH}")
    print(final_df.groupby(["split", "raw_label"]).size())


if __name__ == "__main__":
    main()