"""kiln tagger: PixAI Tagger v1.0 over a folder, one JSON line per image.

Writes generous candidate lists (general >= 0.15, character/copyright >= 0.2)
so kiln can apply its own thresholds without re-running the model. Images
already tagged by this model are skipped, so an interrupted run resumes where
it stopped; lines from an older tagger are dropped and those images re-tagged.

PixAI v1.0 (Sept 2026, 30,877 tags, 1008 px) replaced WD EVA02-Large v3: on
320 Danbooru posts uploaded after both models' training cutoff it found 2.3x
the characters and its general tags were 10 points more precise at the same
recall. The model code is an inference-only port of the one in
pixai-labs/pixai-tagger-v1.0 (identical scores in fp32), without transformers.
"""

import argparse
import json
import math
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from huggingface_hub import hf_hub_download
from PIL import Image, ImageOps
from safetensors.torch import load_file

Image.MAX_IMAGE_PIXELS = None
EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
REPO = "pixai-labs/pixai-tagger-v1.0"
MODEL_ID = "pixai-v1.0"
RATINGS = {"rating:g": "general", "rating:s": "sensitive", "rating:q": "questionable", "rating:e": "explicit"}


def emit(**kw):
    print("@kiln " + json.dumps(kw), flush=True)


# =============================================================================
#  PixAI Tagger v1.0 (SAM3 ViTDet backbone)
# =============================================================================
from timm.layers import Mlp  # noqa: E402


def _axial_cis(dim, end_x, end_y, theta=10000.0, scale_pos=1.0):
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 4)[: (dim // 4)].float() / dim))
    t = torch.arange(end_x * end_y, dtype=torch.float32)
    t_x = (t % end_x).float() * scale_pos
    t_y = torch.div(t, end_x, rounding_mode="floor").float() * scale_pos
    fx = torch.polar(torch.ones(len(t), len(freqs)), torch.outer(t_x, freqs))
    fy = torch.polar(torch.ones(len(t), len(freqs)), torch.outer(t_y, freqs))
    return torch.cat([fx, fy], dim=-1)


def _rope(xq, xk, freqs_cis):
    xq_ = torch.view_as_complex(xq.float().reshape(*xq.shape[:-1], -1, 2))
    xk_ = torch.view_as_complex(xk.float().reshape(*xk.shape[:-1], -1, 2))
    f = freqs_cis.view(*([1] * (xq_.ndim - 2)), *freqs_cis.shape)
    return torch.view_as_real(xq_ * f).flatten(3).type_as(xq), torch.view_as_real(xk_ * f).flatten(3).type_as(xk)


class _Attn(nn.Module):
    def __init__(self, dim, heads, size, rope_pt, interp):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        scale = rope_pt[0] / size[0] if interp else 1.0
        # Plain attribute, not a buffer: Module.to(bfloat16) would drop the imaginary part.
        self.freqs_cis = _axial_cis(dim // heads, size[0], size[1], scale_pos=scale)

    def forward(self, x):
        b, h, w, _ = x.shape
        qkv = self.qkv(x).reshape(b, h * w, 3, self.heads, -1)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        q, k = _rope(q, k, self.freqs_cis)
        x = F.scaled_dot_product_attention(q, k, v)
        x = x.view(b, self.heads, h, w, -1).permute(0, 2, 3, 1, 4).reshape(b, h, w, -1)
        return self.proj(x)


class _Block(nn.Module):
    def __init__(self, dim, heads, mlp_ratio, window, grid, rope_pt, interp):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-5)
        self.attn = _Attn(dim, heads, (window, window) if window else grid, rope_pt, interp)
        self.norm2 = nn.LayerNorm(dim, eps=1e-5)
        self.mlp = Mlp(in_features=dim, hidden_features=int(dim * mlp_ratio), act_layer=nn.GELU)
        self.window = window

    def forward(self, x):
        shortcut = x
        x = self.norm1(x)
        if self.window:
            b, h, w, c = x.shape
            ws = self.window
            ph, pw = (ws - h % ws) % ws, (ws - w % ws) % ws
            if ph or pw:
                x = F.pad(x, (0, 0, 0, pw, 0, ph))
            hp, wp = h + ph, w + pw
            x = x.view(b, hp // ws, ws, wp // ws, ws, c).permute(0, 1, 3, 2, 4, 5).reshape(-1, ws, ws, c)
            x = self.attn(x)
            x = x.reshape(b, hp // ws, wp // ws, ws, ws, -1).permute(0, 1, 3, 2, 4, 5).reshape(b, hp, wp, -1)
            x = x[:, :h, :w, :]
        else:
            x = self.attn(x)
        x = shortcut + x
        return x + self.mlp(self.norm2(x))


class _AttnPool(nn.Module):
    def __init__(self, dim, heads, n):
        super().__init__()
        self.heads = heads
        self.norm = nn.LayerNorm(dim)
        self.q = nn.Parameter(torch.empty(dim))
        self.kv = nn.Linear(dim, dim * 2)
        self.pos_embed = nn.Parameter(torch.empty(n, dim))
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        b, n, d = x.shape
        x = self.norm(x) + self.pos_embed[None]
        k, v = self.kv(x).chunk(2, dim=-1)
        q = self.q[None, None].expand(b, -1, -1).view(b, 1, self.heads, -1).transpose(1, 2)
        k = k.view(b, n, self.heads, -1).transpose(1, 2)
        v = v.view(b, n, self.heads, -1).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, 1, d)
        return self.proj(out).squeeze(1)


class PixAI(nn.Module):
    def __init__(self, c):
        super().__init__()
        p, dim = c["patch_size"], c["embed_dim"]
        grid = (c["img_size"] // p, c["img_size"] // p)
        window = c["window_size"]
        rope_pt = (c["rope_pt_size"],) * 2 if c.get("rope_pt_size") else (window, window)
        self.patch_embed = nn.Module()
        self.patch_embed.proj = nn.Conv2d(3, dim, p, p, bias=c.get("bias_patch_embed", True))
        n_pre = (c["pretrain_img_size"] // p) ** 2 + (1 if c["pretrain_use_cls_token"] else 0)
        self.pos_embed = nn.Parameter(torch.zeros(1, n_pre, dim))
        self.has_cls = c["pretrain_use_cls_token"]
        self.ln_pre = nn.LayerNorm(dim, eps=1e-5) if c.get("ln_pre") else nn.Identity()
        g = set(c["global_att_blocks"])
        self.last = max(g)
        self.blocks = nn.ModuleList(
            _Block(dim, c["num_heads"], c["mlp_ratio"], 0 if i in g else window, grid, rope_pt, c.get("use_interp_rope", False))
            for i in range(c["depth"])
        )
        self.head_pool = _AttnPool(dim, c["num_heads"], grid[0] * grid[1])
        self.head = nn.Linear(dim, c["num_classes"])

    def _abs_pos(self, h, w):
        pos = self.pos_embed[:, 1:] if self.has_cls else self.pos_embed
        s = int(math.sqrt(pos.shape[1]))
        pos = pos.reshape(1, s, s, -1).permute(0, 3, 1, 2)
        if s != h or s != w:
            pos = pos.tile([1, 1, h // s + 1, w // s + 1])[:, :, :h, :w]
        return pos.permute(0, 2, 3, 1)

    def forward(self, x):
        x = self.patch_embed.proj(x).permute(0, 2, 3, 1)
        x = self.ln_pre(x + self._abs_pos(x.shape[1], x.shape[2]))
        for i, blk in enumerate(self.blocks):
            x = blk(x)
            if i == self.last:
                break
        x = x.reshape(x.shape[0], -1, x.shape[-1])
        return self.head(self.head_pool(x))


def load_net(device, dtype):
    with open(hf_hub_download(REPO, "config.json"), encoding="utf-8") as f:
        c = json.load(f)
    net = PixAI(c)
    missing, unexpected = net.load_state_dict(load_file(hf_hub_download(REPO, "model.safetensors")), strict=False)
    if unexpected or missing:
        raise RuntimeError(f"PixAI weights do not match: missing {missing[:4]}, unexpected {unexpected[:4]}")
    net = net.to(device=device, dtype=dtype).eval()
    for m in net.modules():
        if isinstance(m, _Attn):
            m.freqs_cis = m.freqs_cis.to(device)
    cats = []
    for cat, n in c["tags_split"]:
        cats += [cat] * n
    return net, list(c["tags"]), np.array(cats), c["img_size"]


def load_image(path: Path) -> np.ndarray:
    """Full-resolution RGB with transparency composited on white."""
    with Image.open(path) as src:
        if getattr(src, "is_animated", False):
            src.seek(0)
        src.load()
        im = ImageOps.exif_transpose(src)
    if im.mode != "RGB":
        im = im.convert("RGBA")
        bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
        bg.alpha_composite(im)
        im = bg.convert("RGB")
    w, h = im.size
    if max(w, h) > 4032:  # huge scans only, to bound GPU memory
        r = 4032 / max(w, h)
        im = im.resize((max(1, round(w * r)), max(1, round(h * r))), Image.LANCZOS)
    return np.array(im)


def to_input(arr: np.ndarray, size: int, device) -> torch.Tensor:
    """PixAI's preprocessing: keep aspect, antialiased resize, black padding, mean/std 0.5."""
    t = torch.from_numpy(arr).to(device).permute(2, 0, 1).float().div_(255.0)
    h, w = t.shape[-2:]
    if h != size or w != size:
        r = min(size / h, size / w)
        nh, nw = int(h * r), int(w * r)
        t = TF.resize(t, [nh, nw], antialias=True)
        ph, pw = size - nh, size - nw
        t = F.pad(t, (pw // 2, pw - pw // 2, ph // 2, ph - ph // 2), value=0.0)
    return (t - 0.5) / 0.5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=8)
    args = ap.parse_args()

    images_dir = Path(args.images)
    files = sorted(p for p in images_dir.iterdir() if p.suffix.lower() in EXTS)
    out_path = Path(args.out)
    done, keep = set(), []
    if out_path.exists():
        with out_path.open(encoding="utf-8") as f:
            for line in f:
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                if rec.get("m") == MODEL_ID:
                    done.add(rec["f"])
                    keep.append(line if line.endswith("\n") else line + "\n")
        # Tags from an older model are dropped so those images get re-tagged.
        with out_path.open("w", encoding="utf-8") as f:
            f.writelines(keep)
    todo = [p for p in files if p.name not in done]
    emit(event="start", total=len(files), todo=len(todo))
    if not todo:
        emit(event="done", tagged=0)
        return

    emit(event="status", text="Loading tagger model")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    else:
        dtype = torch.float32
    net, names, cats, size = load_net(device, dtype)
    idx = {c: np.where(cats == c)[0] for c in ("general", "character", "copyright", "rating")}
    emit(event="status", text=f"Tagging on {torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'}")

    def safe_load(p):
        try:
            return p, load_image(p), None
        except Exception as e:
            return p, None, str(e)

    def pick(pr, c, floor):
        return sorted(([names[i], round(float(pr[i]), 4)] for i in idx[c] if pr[i] >= floor), key=lambda t: -t[1])

    processed = len(files) - len(todo)
    with out_path.open("a", encoding="utf-8") as out, ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 4)) as pool:
        for start in range(0, len(todo), args.batch):
            chunk = list(pool.map(safe_load, todo[start : start + args.batch]))
            good = [(p, a) for p, a, err in chunk if a is not None]
            for p, _, err in chunk:
                if err is not None:
                    out.write(json.dumps({"f": p.name, "m": MODEL_ID, "error": err}) + "\n")
            if good:
                with torch.inference_mode():
                    x = torch.stack([to_input(a, size, device) for _, a in good]).to(dtype)
                    probs = torch.sigmoid(net(x).float()).cpu().numpy()
                for (p, _), pr in zip(good, probs):
                    rec = {
                        "f": p.name,
                        "m": MODEL_ID,
                        "r": {RATINGS.get(names[i], names[i]): round(float(pr[i]), 4) for i in idx["rating"]},
                        "g": pick(pr, "general", 0.15),
                        "c": pick(pr, "character", 0.2),
                        "y": pick(pr, "copyright", 0.2),
                    }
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
