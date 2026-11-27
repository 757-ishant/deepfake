from pathlib import Path
from datasets import load_dataset
import torch


def check_local_folders():
    print("=== Local Data & Models Check ===", flush=True)
    for folder in [
        "data/realworld_cal/real",
        "data/realworld_cal/fake",
        "data/raw_videos",
        "data/omni_set",
        "data/reels_ai_set",
        "models",
    ]:
        p = Path(folder)
        if not p.exists():
            print(f"  {folder}: [not created yet]", flush=True)
        else:
            files = [f for f in p.rglob("*") if f.is_file()]
            print(f"  {folder}: {len(files)} file(s)", flush=True)
    print(f"  CUDA available: {torch.cuda.is_available()}", flush=True)
    if torch.cuda.is_available():
        print(f"  GPU: {torch.cuda.get_device_name(0)}", flush=True)


def check_omnifake_stream():
    print("\n=== Checking Zlatan-Ye/OmniFake-SET Stream ===", flush=True)
    for mod in ["image", "audio", "video", "audiovisual"]:
        try:
            ds = load_dataset("Zlatan-Ye/OmniFake-SET", mod, split="train", streaming=True)
            row = next(iter(ds))
            keys = list(row.keys())
            lbl = row.get("label", "N/A")
            print(f"  {mod}: OK | label sample={lbl} | keys={keys}", flush=True)
        except Exception as e:
            print(f"  {mod}: FAILED -> {type(e).__name__}: {e}", flush=True)


if __name__ == "__main__":
    check_local_folders()
    check_omnifake_stream()