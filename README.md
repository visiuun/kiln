# kiln

<div align="center">
  <img src="docs/icon.png" width="112" height="112" alt="kiln icon">
  <br>
  <b>A folder of an artist's images in. A high quality Illustrious style LoRA out.</b>
  <br>
  Cleaning, deduplication, tagging, captioning, training and installing, all from one window. No Python, no config files, no notebooks.
  <br><br>
  <a href="https://github.com/visiuun/kiln/releases/latest">
    <img src="https://img.shields.io/badge/Download-Latest%20Release-white?style=for-the-badge&logo=windows&logoColor=black&labelColor=white&color=black" alt="Download">
  </a>
  <br><br>
  <img src="https://img.shields.io/badge/Windows-10%20%7C%2011-black?style=flat-square" alt="Windows 10 | 11">
  <img src="https://img.shields.io/badge/NVIDIA-RTX%2030%2F40%2F50-black?style=flat-square" alt="NVIDIA RTX">
  <img src="https://img.shields.io/badge/model-Illustrious%20XL%20%2F%20SDXL-black?style=flat-square" alt="Illustrious XL / SDXL">
  <img src="https://img.shields.io/badge/license-CC%20BY--NC%204.0-black?style=flat-square" alt="CC BY-NC 4.0">
</div>

<br>

<p align="center">
  <img src="docs/app.png" width="100%" alt="kiln main window after a finished run">
</p>

<p align="center">
  <img src="docs/examples.jpg" width="100%" alt="Same prompt and seed on the base model and with a kiln LoRA, for three different artists">
  <br>
  <sub>Same prompt, same seed. Left of each pair: Illustrious XL v0.1 alone. Right: with a LoRA kiln trained from an artist's folder, no hand-picking, default settings.</sub>
</p>

## At a glance

```text
You have    A folder with hundreds or thousands of one artist's images. Messy: duplicates,
            thumbnails, comic pages, Patreon link placeholders, transparent PNGs, subfolders.

kiln        1. Drop the folder on the window.
            2. Check the trigger word it guessed from the folder name.
            3. Press Start.

You get     <name>.safetensors in your Stability Matrix Lora folder, with a preview image,
            plus every intermediate checkpoint with sample images so you can pick a different one.
```

```powershell
kiln                          # open the app
kiln --setup                  # install the training environment only, then exit
kiln --headless request.json  # run a whole job without the window, progress on stdout
kiln --start --shutdown       # open, start the saved job immediately, power off when done
```

## Why this exists

Most artist LoRAs are trained on 30 hand-picked images with default settings, and it shows: weak style, baked-in characters, burned colours, the same three outfits in every generation. If you have hundreds or thousands of an artist's images you can do far better, but only after you clean the set, tag every image properly, choose a recipe that actually captures *style* rather than subjects, and babysit a Python trainer for hours.

kiln does all of that. It is a native Windows app that sets up its own private training environment, prepares the dataset with the care you'd do by hand if you had a week, runs kohya's sd-scripts with a recipe tuned for style on consumer GPUs, and shows you preview images from every checkpoint so you can pick the best one by eye.

## Features

- **Zero setup.** On first run kiln installs everything it needs into `%LOCALAPPDATA%\kiln`: [uv](https://github.com/astral-sh/uv), a private Python 3.10, PyTorch 2.8 with CUDA 12.8 (so RTX 50 series works), kohya sd-scripts pinned to a known-good commit, and the PixAI tagger. No Git, no Python, no CUDA toolkit needed. Your system Python, Stability Matrix and ComfyUI are never touched.
- **Base model handled.** Defaults to **Illustrious XL v0.1**, the base nearly every Illustrious model (Nova Anime, WAI, and the rest) is tuned from, so the LoRA transfers to all of them. It downloads it for you (resumable, ~6.9 GB) into Stability Matrix's checkpoint folder. Or train on any local SDXL checkpoint; v-prediction models (NoobAI style) are detected from the file header and trained correctly.
- **Real dataset cleaning.** Scans all subfolders and drops images under ~0.5 MP (they teach blur), extreme aspect ratios (comic strips, scrolls), unreadable files, and **near-duplicates** via a 256-bit perceptual hash, keeping the largest copy of each artwork. Transparent images are flattened onto white, huge ones are downscaled with Lanczos. Originals are never modified, and every dropped file is listed with the reason.
- **Best-in-class tagging.** Runs **PixAI Tagger v1.0** (Sept 2026, 30,877 tags, 1008 px) on the GPU. On 320 Danbooru posts uploaded after its training cutoff it found 2.3× the characters WD EVA02-Large v3 did, its general tags were 10 points more precise at the same recall, and it adds series tags. Interrupted tagging resumes where it stopped; projects tagged by an older kiln are re-tagged automatically.
- **Captions that teach style.** Illustrious-format captions: trigger word first, then counts, characters, rating and *every* visible tag. Tagging everything is what makes the LoRA attach the artist's style to the trigger instead of baking in their favourite subjects. Comic and 4koma pages and images without people (link placeholders, announcements, logos) are held back automatically.
- **A recipe tuned for style**, not copied from a tutorial:
  - LoRA rank 32/16 **plus conv layers (LoCon) 16/8**, which carry line weight, shading and texture: the bulk of an art style
  - full-precision AdamW, cosine schedule with 5% warmup, min-SNR γ=5, noise offset for true blacks and whites
  - bf16 training, 225-token captions (nothing truncated), shuffled tags with the trigger kept first
  - aspect-ratio bucketing from 512 to 2048 px, effective batch 4 on any card (gradient accumulation on smaller GPUs)
  - training length scaled to the dataset (about 6k–20k image views), so 80 images and 3000 images both come out right
- **Built for 12 GB cards.** Windows doesn't fail when VRAM runs out, it silently spills into system RAM and training gets 10–20x slower. kiln caps PyTorch to the VRAM that is actually free so it recycles memory instead, watches step times to warn you if spilling starts anyway, and never trades quality for memory on its own: below 16 GB the full-precision AdamW states live in system RAM (same fp32 math, ~0.9 GB of VRAM freed, ~2% slower). If a run still runs out of memory it retries at a smaller batch, then names the apps holding VRAM and restarts by itself once you close them.
- **Pick by eye.** Sample images are rendered before training and at every checkpoint, always with the same prompts and seeds: one from the artist's own most common tags, two that test flexibility. Click any to enlarge, then **install** the one you like. The final checkpoint is installed automatically.
- **Overnight friendly.** Keeps the PC awake while training, optional shutdown when finished (with a 2 minute cancel window), everything resumable, and closing kiln kills the trainer so nothing keeps running on your GPU.

## How to use

1. **Download** `kiln.exe` from [Releases](https://github.com/visiuun/kiln/releases/latest) and run it. There is no installer. (SmartScreen may warn about an unsigned exe: *More info → Run anyway*.)
2. **Pick the artist's folder.** Click *Choose a folder…* or drag the folder onto the window. Subfolders are included, so a whole download dump works as is. kiln shows how many images it found.
3. **Check the trigger word.** kiln guesses it from the folder name (`[artistname] - Artistname [patreon] 12345678` becomes `artistname`). This is the word you'll put in prompts. The LoRA file name follows it.
4. **Choose what to train on.** Leave *Illustrious XL v0.1 (base)* for a LoRA that works on every Illustrious model. Pick a specific finetune only if you'll only ever use that one.
5. **Look at the plan.** Steps, batch, optimizer and checkpoint count are shown before you start. The defaults are the highest quality that fits your GPU; *Advanced* lets you change them.
6. **Press Start.** The stage rail shows Environment → Base model → Clean images → Tag → Caption → Train. The first run spends extra time downloading PyTorch and the models (roughly 12 GB in total), later runs skip straight to work.
7. **Watch the previews.** Each checkpoint adds a row of samples next to the untrained baseline, plus a live loss curve. Training usually takes a few hours (about 5 s per step on a 12 GB RTX 5070), so tick *Shut down the PC when finished* for overnight runs.
8. **Install the one you like.** The final checkpoint is copied to Stability Matrix's `Models\Lora` folder automatically. If an earlier checkpoint looks better, click its **install** button to replace it. *open folder* shows every file of the run.

### Using the LoRA

Add it like any other LoRA and put the trigger word first:

```text
artistname, 1girl, solo, looking at viewer, smile, upper body, school uniform, cherry blossoms,
masterpiece, best quality, absurdres
<lora:artistname_kiln:0.9>
```

Strength **0.8–1.0** is a good start. Because the LoRA was trained on the Illustrious base with every subject tagged, it keeps responding to your prompt (outfits, poses, characters) while drawing them the way the artist does.

## Requirements

| | |
| --- | --- |
| OS | Windows 10 (1803 or newer) or Windows 11, 64-bit |
| GPU | NVIDIA RTX 30 series or newer (bf16). **12 GB VRAM or more recommended**; smaller cards keep full precision with the optimizer in system RAM |
| Driver | A recent NVIDIA driver (CUDA 12.8 support, i.e. 570 or newer) |
| Disk | ~15 GB for the environment and base model, plus space for your projects |
| Internet | First run only (PyTorch, sd-scripts, tagger, base model) |
| Optional | [Stability Matrix](https://github.com/LykosAI/StabilityMatrix). Found automatically, including portable installs. Without it, LoRAs stay in the run folder |

## Advanced settings

Every default is the best setting that fits your GPU; *Reset to recommended* puts them back.

| Setting | Default | What it does |
| --- | --- | --- |
| Steps | auto | Scaled to the cleaned dataset (6k–20k image views). Set a number to override |
| U-Net LR | 1e-4 | Learning rate of the image model |
| Text encoder LR | off | Training the text encoders hurts flexibility for style LoRAs; the trigger still works |
| Rank / alpha | 32 / 16 | Size of the attention and MLP LoRA |
| Conv rank / alpha | 16 / 8 | Size of the LoCon layers that capture texture and linework |
| Batch | auto | From VRAM: 1 below 15 GB, 2 below 22 GB, 4 above. Effective batch is always 4 |
| Checkpoints | 8 | How many checkpoints (and preview rows) the run saves |
| Tag threshold | 0.35 | Minimum tagger confidence for a general tag |
| Character threshold | 0.85 | Minimum confidence for a character tag |
| Hold back comics | on | Leaves comic and 4koma pages out; panel borders bleed into everything |
| Hold back images with no people | on | Leaves out link placeholders, logos and announcements |
| Mirror images | off | Random horizontal flips for more variety; only safe when the art has no text or asymmetric details |
| 8-bit optimizer | off | Quantised optimizer states. Never switched on automatically; kiln moves the full-precision states to system RAM instead |

## Command line

`kiln --headless request.json` runs a full job without the window and prints progress, which is handy for scripting or remote machines. The request is the same thing the app saves into each project:

```json
{
  "src": "D:\\art\\artistname",
  "name": "artistname_kiln",
  "trigger": "artistname",
  "base": "D:\\StabilityMatrix\\Data\\Models\\StableDiffusion\\Illustrious-XL-v0.1.safetensors",
  "settings": { "checkpoints": 8, "flip": false }
}
```

Any setting left out uses its default. If `base` points to a missing `Illustrious-XL-v0.1.safetensors`, kiln downloads it there.

## Where things go

| Path | What |
| --- | --- |
| `%LOCALAPPDATA%\kiln\env` | Python, PyTorch, sd-scripts |
| `%LOCALAPPDATA%\kiln\hf` | Tagger model cache |
| `%LOCALAPPDATA%\kiln\projects\<name>\img` | Cleaned images and their captions |
| `…\projects\<name>\excluded.tsv` | Every dropped image and why |
| `…\projects\<name>\sources.tsv` | Which original file each cleaned image came from |
| `…\projects\<name>\tag_frequency.txt` | The artist's most common tags |
| `…\projects\<name>\runs\run-*` | Checkpoints, previews, `train.log`, the plan and the exact trainer command |

Rerunning a project reuses cleaned images, tags and cached latents, so changing a setting and training again starts quickly.

## Troubleshooting

**Training got very slow and kiln warns about spilling into system RAM.** Another app is using VRAM (games, browsers with hardware acceleration, other AI tools). Close them and start again. To make Windows fail fast instead of spilling, open NVIDIA Control Panel → *Manage 3D settings* → *Program settings*, add `%LOCALAPPDATA%\kiln\env\venv\Scripts\python.exe` and set *CUDA - Sysmem Fallback Policy* to *Prefer No Sysmem Fallback*; kiln then catches the out-of-memory error and frees VRAM without lowering precision.

**"PyTorch cannot see an NVIDIA GPU".** Update the NVIDIA driver and press Start again; setup continues where it stopped.

**Setup failed halfway.** Press Start again. Every step is resumable. To start completely fresh, delete `%LOCALAPPDATA%\kiln\env`.

**"Only N usable images".** kiln needs at least 10 images after cleaning. `excluded.tsv` in the project folder lists what was dropped and why.

**The LoRA didn't show up in Stability Matrix.** kiln couldn't find Stability Matrix. Use *open folder* and copy the `.safetensors` into your UI's LoRA folder.

## Uninstall

Delete `kiln.exe` and `%LOCALAPPDATA%\kiln`. Installed LoRAs and the downloaded base model stay in Stability Matrix's folders until you delete them.

## Build from source

```powershell
# Rust: https://rustup.rs (rust-toolchain.toml selects the toolchain automatically)
git clone https://github.com/visiuun/kiln.git
cd kiln
cargo build --release
# → target\release\kiln.exe
```

Requires the MSVC build tools (*Desktop development with C++*). The C runtime is linked statically, so the exe runs on a clean Windows install. `cargo test` runs the unit tests. The two Python helpers in `python/` are embedded into the exe and written into the environment at run time.

## A note on artists

kiln makes it easy to learn an artist's style from their work. Please use it with respect: support the artists you love, don't pass generations off as their work, and don't sell or monetise LoRAs of artists who haven't agreed to it.

## License

**[CC BY-NC 4.0](LICENSE)**. You're free to use, share, modify and build on kiln, as long as you:

- **credit** Visiuun and link back to this repository, and
- **don't use it commercially** (no selling it, bundling it in paid products, or using it for paid services).

For commercial licensing, open an issue.

## Credits

Created by [Visiuun](https://github.com/visiuun).

Training by [kohya-ss/sd-scripts](https://github.com/kohya-ss/sd-scripts), tagging by [PixAI Tagger v1.0](https://huggingface.co/pixai-labs/pixai-tagger-v1.0), base model [Illustrious XL](https://huggingface.co/OnomaAIResearch/Illustrious-xl-early-release-v0) by OnomaAI, environment by [uv](https://github.com/astral-sh/uv), UI by [egui](https://github.com/emilk/egui).
