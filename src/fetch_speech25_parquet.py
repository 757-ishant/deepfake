import argparse
from pathlib import Path
import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download


def _write_audio_cell(cell, out_base: Path) -> Path | None:
    if cell is None:
        return None
    if isinstance(cell, (bytes, bytearray)):
        p = out_base.with_suffix(".wav")
        p.write_bytes(bytes(cell))
        return p
    if isinstance(cell, dict):
        src = cell.get("path")
        ext = Path(src).suffix.lower() if src else ".wav"
        if not ext:
            ext = ".wav"
        p = out_base.with_suffix(ext)
        if cell.get("bytes") is not None:
            p.write_bytes(cell["bytes"])
            return p
        if src and Path(src).exists():
            p.write_bytes(Path(src).read_bytes())
            return p
    return None


def main():
    parser = argparse.ArgumentParser(description="Fetch DFBench_Speech25 samples from Parquet without datasets.Audio.")
    parser.add_argument("--out-dir", type=str, default="data/speech_set")
    parser.add_argument("--limit", type=int, default=240)
    parser.add_argument("--max-shards", type=int, default=4)
    args = parser.parse_args()

    out_root = Path(args.out_dir)
    target_each = max(1, args.limit // 2)
    real_n, fake_n = 0, 0
    saved_total = 0

    api = HfApi()
    files = [f for f in api.list_repo_files("DFBench/DFBench_Speech25", repo_type="dataset") if f.endswith(".parquet")]
    print(f"Found {len(files)} parquet file(s) in DFBench/DFBench_Speech25.", flush=True)

    for shard_idx, repo_file in enumerate(files[: args.max_shards], start=1):
        if real_n >= target_each and fake_n >= target_each:
            break
        print(f"[Shard {shard_idx}] Downloading {repo_file}...", flush=True)
        local_pq = hf_hub_download(repo_id="DFBench/DFBench_Speech25", filename=repo_file, repo_type="dataset")
        table = pq.read_table(local_pq)
        cols = table.column_names
        lbl_col = next((c for c in cols if c.lower() in {"label", "target", "class", "is_fake"}), None)
        aud_col = next((c for c in cols if c.lower() in {"audio", "file", "path", "wav"}), None)
        if not lbl_col or not aud_col:
            print(f"  [warn] Columns found: {cols}; skipping shard.", flush=True)
            continue

        lbls = table[lbl_col].to_pylist()
        auds = table[aud_col].to_pylist()

        for row_i, (raw_lbl, aud_cell) in enumerate(zip(lbls, auds)):
            if real_n >= target_each and fake_n >= target_each:
                break
            s_lbl = str(raw_lbl).strip().lower()
            if s_lbl in {"real", "0", "bonafide"}:
                if real_n >= target_each:
                    continue
                is_fake = 0
            elif s_lbl in {"fake", "1", "spoof"}:
                if fake_n >= target_each:
                    continue
                is_fake = 1
            else:
                continue

            sub = "fake" if is_fake == 1 else "real"
            folder = out_root / sub
            folder.mkdir(parents=True, exist_ok=True)
            out_path = _write_audio_cell(aud_cell, folder / f"sp25_s{shard_idx}_{row_i:06d}")
            if out_path is not None and out_path.exists() and out_path.stat().st_size > 0:
                saved_total += 1
                if is_fake == 1:
                    fake_n += 1
                else:
                    real_n += 1

        print(f"  Progress -> real={real_n}/{target_each}, fake={fake_n}/{target_each}", flush=True)

    print(f"Done. Saved {saved_total} audio files into '{out_root}'.", flush=True)


if __name__ == "__main__":
    main()