from datasets import load_dataset


def main():
    for mod in ["image", "audio", "video", "audiovisual"]:
        try:
            ds = load_dataset("Zlatan-Ye/OmniFake-SET", mod, split="train", streaming=True).decode(False)
            row = next(iter(ds))
            print(f"{mod}: OK | label={row.get('label')} | keys={list(row.keys())}", flush=True)
        except Exception as e:
            print(f"{mod}: FAILED -> {type(e).__name__}: {e}", flush=True)


if __name__ == "__main__":
    main()