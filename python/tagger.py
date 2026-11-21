"""kiln tagger: WD EVA02-Large v3 (timm) over a folder, one JSON line per image.

Writes generous candidate lists (general >= 0.15, character >= 0.3) so kiln can
apply its own thresholds without re-running the model. Images already present in
the output file are skipped, so an interrupted run resumes where it stopped.
"""

import argparse
import csv
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import timm
import torch
from huggingface_hub import hf_hub_download
from PIL import Image

Image.MAX_IMAGE_PIXELS = None
EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def emit(**kw):
    print("@kiln " + json.dumps(kw), flush=True)


def load_image(path: Path, size: int) -> np.ndarray:
    im = Image.open(path)
    if im.mode not in ("RGB", "RGBA"):
        im = im.convert("RGBA") if "transparency" in im.info else im.convert("RGB")
    if im.mode == "RGBA":
        bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
        bg.alpha_composite(im)
        im = bg.convert("RGB")
    w, h = im.size
    side = max(w, h)
    sq = Image.new("RGB", (side, side), (255, 255, 255))
    sq.paste(im, ((side - w) // 2, (side - h) // 2))
    sq = sq.resize((size, size), Image.BICUBIC)
    arr = np.asarray(sq, dtype=np.float32) / 255.0
    arr = (arr - 0.5) / 0.5  # timm config for the WD v3 models: mean 0.5, std 0.5
    arr = arr[:, :, ::-1]  # the WD taggers were trained on BGR
    return np.ascontiguousarray(arr.transpose(2, 0, 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--repo", default="SmilingWolf/wd-eva02-large-tagger-v3")
    ap.add_argument("--batch", type=int, default=16)
    args = ap.parse_args()

    images_dir = Path(args.images)
    files = sorted(p for p in images_dir.iterdir() if p.suffix.lower() in EXTS)
    done = set()
    out_path = Path(args.out)
    if out_path.exists():
        with out_path.open(encoding="utf-8") as f:
            for line in f:
                try:
                    done.add(json.loads(line)["f"])
                except Exception:
                    pass
    todo = [p for p in files if p.name not in done]
    emit(event="start", total=len(files), todo=len(todo))
    if not todo:
        emit(event="done", tagged=0)
        return

    emit(event="status", text="Loading tagger model")
    csv_path = hf_hub_download(args.repo, "selected_tags.csv")
    names, cats = [], []
    with open(csv_path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            names.append(row["name"])
            cats.append(int(row["category"]))
    cats = np.array(cats)
    rating_idx = np.where(cats == 9)[0]
    general_idx = np.where(cats == 0)[0]
    char_idx = np.where(cats == 4)[0]

    model = timm.create_model("hf-hub:" + args.repo, pretrained=True).eval()
    size = model.pretrained_cfg.get("input_size", (3, 448, 448))[-1]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    model = model.to(device, dtype=dtype)
    emit(event="status", text=f"Tagging on {torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'}")

    def safe_load(p):
        try:
            return p, load_image(p, size), None
        except Exception as e:
            return p, None, str(e)

    processed = len(files) - len(todo)
    with out_path.open("a", encoding="utf-8") as out, ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 4)) as pool:
        for start in range(0, len(todo), args.batch):
            chunk = list(pool.map(safe_load, todo[start : start + args.batch]))
            good = [(p, a) for p, a, err in chunk if a is not None]
            for p, _, err in chunk:
                if err is not None:
                    out.write(json.dumps({"f": p.name, "error": err}) + "\n")
            if good:
                x = torch.from_numpy(np.stack([a for _, a in good])).to(device, dtype=dtype)
                with torch.inference_mode():
                    probs = torch.sigmoid(model(x).float()).cpu().numpy()
                for (p, _), pr in zip(good, probs):
                    rec = {
                        "f": p.name,
                        "r": {names[i]: round(float(pr[i]), 4) for i in rating_idx},
                        "g": [[names[i], round(float(pr[i]), 4)] for i in general_idx if pr[i] >= 0.15],
                        "c": [[names[i], round(float(pr[i]), 4)] for i in char_idx if pr[i] >= 0.3],
                    }
                    rec["g"].sort(key=lambda t: -t[1])
                    rec["c"].sort(key=lambda t: -t[1])
                    out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out.flush()
            processed += len(chunk)
            emit(event="progress", done=processed, total=len(files))
    emit(event="done", tagged=len(todo))


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        emit(event="error", text=f"{type(e).__name__}: {e}")
        raise
