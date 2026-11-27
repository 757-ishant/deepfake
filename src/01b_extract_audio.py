import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pandas as pd
from tqdm import tqdm

SPLITS_PATH = Path("data/splits.csv")


def get_ffmpeg_bin() -> str:
    if shutil.which("ffmpeg"):
        return "ffmpeg"
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        raise RuntimeError("FFmpeg not found. Run: pip install imageio-ffmpeg")


FFMPEG_BIN = get_ffmpeg_bin()


def convert_one(row_tuple):
    video_path, wav_path = row_tuple
    wav_p = Path(wav_path)
    if wav_p.exists() and wav_p.stat().st_size > 1000:
        return True
    wav_p.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        FFMPEG_BIN,
        "-y",
        "-i",
        str(video_path),
        "-vn",
        "-acodec",
        "pcm_s16le",
        "-ar",
        "16000",
        "-ac",
        "1",
        "-loglevel",
        "error",
        str(wav_p),
    ]
    res = subprocess.run(cmd, capture_output=True)
    return res.returncode == 0 and wav_p.exists()


def main():
    df = pd.read_csv(SPLITS_PATH)
    pairs = list(zip(df["video_path"], df["wav_path"]))
    print(f"Extracting 16kHz mono WAVs for {len(pairs)} videos using {FFMPEG_BIN}...")

    with ThreadPoolExecutor(max_workers=8) as ex:
        results = list(tqdm(ex.map(convert_one, pairs), total=len(pairs)))

    ok = sum(results)
    print(f"Done! Successfully extracted {ok}/{len(pairs)} WAV files.")


if __name__ == "__main__":
    main()