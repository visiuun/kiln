//! Dataset cleanup: find every image, drop what would hurt training (tiny,
//! extreme aspect, unreadable, near-duplicate), and write clean RGB copies.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use image::{ColorType, DynamicImage, GenericImageView, ImageFormat, imageops::FilterType};
use rayon::prelude::*;

const EXTS: &[&str] = &["png", "jpg", "jpeg", "jfif", "webp", "bmp", "gif", "tif", "tiff"];
pub const OUT_EXTS: &[&str] = &["png", "jpg", "webp"];

#[derive(Clone, Copy, Debug)]
pub struct Filters {
    /// Images below this many pixels get upscaled by bucketing and teach blur.
    pub min_pixels: u64,
    pub min_side: u32,
    /// Long side / short side. Comic strips and scroll art crop badly.
    pub max_aspect: f32,
    /// 256-bit dHash distance at or under which two images count as the same art.
    pub dup_distance: u32,
    /// Anything larger is downscaled (Lanczos) to this long side.
    pub max_side: u32,
}

impl Default for Filters {
    fn default() -> Self {
        Self {
            min_pixels: 500_000,
            min_side: 512,
            max_aspect: 3.0,
            dup_distance: 10,
            max_side: 4096,
        }
    }
}

#[derive(Default, Debug, Clone)]
pub struct Report {
    pub found: usize,
    pub kept: usize,
    pub small: usize,
    pub aspect: usize,
    pub unreadable: usize,
    pub duplicates: usize,
}

impl Report {
    pub fn summary(&self) -> String {
        format!(
            "{} of {} images kept · {} too small · {} extreme aspect · {} duplicates · {} unreadable",
            self.kept, self.found, self.small, self.aspect, self.duplicates, self.unreadable
        )
    }
}

pub fn scan(src: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut stack = vec![src.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&dir) else { continue };
        for e in rd.flatten() {
            let p = e.path();
            let Ok(ft) = e.file_type() else { continue };
            if ft.is_dir() {
                stack.push(p);
            } else if p
                .extension()
                .and_then(|x| x.to_str())
                .map(|x| EXTS.contains(&x.to_ascii_lowercase().as_str()))
                == Some(true)
            {
                out.push(p);
            }
        }
    }
    out.sort();
    out
}

struct Item {
    name: String,
    src: PathBuf,
    pixels: u64,
    hash: [u64; 4],
}

enum Outcome {
    Keep(Item),
    Small,
    Aspect,
    Unreadable(String),
}

fn fnv(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for chunk in bytes.chunks(8) {
        let mut w = [0u8; 8];
        w[..chunk.len()].copy_from_slice(chunk);
        h ^= u64::from_le_bytes(w);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h ^ bytes.len() as u64
}

/// 16x16 difference hash: fine enough to tell outfit variants apart, coarse
/// enough to catch re-uploads, recompressions, resizes and small crops.
fn dhash(img: &DynamicImage) -> [u64; 4] {
    let g = img.resize_exact(17, 16, FilterType::Triangle).to_luma8();
    let mut out = [0u64; 4];
    let mut bit = 0;
    for y in 0..16 {
        for x in 0..16 {
            if g.get_pixel(x, y)[0] < g.get_pixel(x + 1, y)[0] {
                out[bit / 64] |= 1 << (bit % 64);
            }
            bit += 1;
        }
    }
    out
}

fn distance(a: &[u64; 4], b: &[u64; 4]) -> u32 {
    a.iter().zip(b).map(|(x, y)| (x ^ y).count_ones()).sum()
}

fn has_transparency(img: &DynamicImage) -> bool {
    if !img.color().has_alpha() {
        return false;
    }
    match img {
        DynamicImage::ImageRgba8(b) => b.pixels().any(|p| p[3] < 255),
        DynamicImage::ImageLumaA8(b) => b.pixels().any(|p| p[1] < 255),
        other => other.to_rgba8().pixels().any(|p| p[3] < 255),
    }
}

fn flatten_on_white(img: &DynamicImage) -> DynamicImage {
    let rgba = img.to_rgba8();
    let mut rgb = image::RgbImage::new(rgba.width(), rgba.height());
    for (d, s) in rgb.pixels_mut().zip(rgba.pixels()) {
        let a = s[3] as u32;
        for c in 0..3 {
            d[c] = ((s[c] as u32 * a + 255 * (255 - a) + 127) / 255) as u8;
        }
    }
    DynamicImage::ImageRgb8(rgb)
}

fn process(src: &Path, out_dir: &Path, f: &Filters) -> Outcome {
    let bytes = match std::fs::read(src) {
        Ok(b) => b,
        Err(e) => return Outcome::Unreadable(e.to_string()),
    };
    let format = image::guess_format(&bytes).ok();
    let img = match image::load_from_memory(&bytes) {
        Ok(i) => i,
        Err(e) => return Outcome::Unreadable(e.to_string()),
    };
    let (w, h) = img.dimensions();
    let (short, long) = (w.min(h), w.max(h));
    if (w as u64 * h as u64) < f.min_pixels || short < f.min_side {
        return Outcome::Small;
    }
    if long as f32 / short.max(1) as f32 > f.max_aspect {
        return Outcome::Aspect;
    }

    let transparent = has_transparency(&img);
    let too_big = long > f.max_side;
    let plain = matches!(img.color(), ColorType::Rgb8 | ColorType::Rgba8 | ColorType::L8);
    let copy_ext = match format {
        Some(ImageFormat::Png) => Some("png"),
        Some(ImageFormat::Jpeg) => Some("jpg"),
        Some(ImageFormat::WebP) => Some("webp"),
        _ => None,
    };
    let id = format!("{:016x}", fnv(&bytes));

    let clean = if transparent { flatten_on_white(&img) } else { img };
    let hash = dhash(&clean);
    let (name, pixels) = match copy_ext {
        Some(ext) if plain && !transparent && !too_big => {
            let name = format!("{id}.{ext}");
            let dst = out_dir.join(&name);
            if !dst.exists()
                && let Err(e) = std::fs::write(&dst, &bytes)
            {
                return Outcome::Unreadable(e.to_string());
            }
            (name, w as u64 * h as u64)
        }
        _ => {
            let name = format!("{id}.png");
            let dst = out_dir.join(&name);
            let mut rgb = DynamicImage::ImageRgb8(clean.to_rgb8());
            if too_big {
                let s = f.max_side as f32 / long as f32;
                rgb = rgb.resize_exact((w as f32 * s).round() as u32, (h as f32 * s).round() as u32, FilterType::Lanczos3);
            }
            let px = rgb.width() as u64 * rgb.height() as u64;
            if !dst.exists()
                && let Err(e) = rgb.save_with_format(&dst, ImageFormat::Png)
            {
                return Outcome::Unreadable(e.to_string());
            }
            (name, px)
        }
    };
    Outcome::Keep(Item {
        name,
        src: src.to_path_buf(),
        pixels,
        hash,
    })
}

/// Cleans `files` into `out_dir`. Files already there from an earlier run are
/// reused; anything no longer selected (and its caption) is removed.
pub fn prepare(
    files: &[PathBuf],
    out_dir: &Path,
    f: &Filters,
    progress: &(dyn Fn(usize, usize) + Sync),
    cancelled: &(dyn Fn() -> bool + Sync),
    meta_dir: &Path,
) -> std::io::Result<Report> {
    std::fs::create_dir_all(out_dir)?;
    let done = AtomicUsize::new(0);
    let log = Mutex::new(Vec::<String>::new());
    let outcomes: Vec<Outcome> = files
        .par_iter()
        .map(|p| {
            if cancelled() {
                return Outcome::Unreadable("cancelled".into());
            }
            let o = process(p, out_dir, f);
            let n = done.fetch_add(1, Ordering::Relaxed) + 1;
            if n.is_multiple_of(8) || n == files.len() {
                progress(n, files.len());
            }
            match &o {
                Outcome::Small => log.lock().unwrap().push(format!("small\t{}", p.display())),
                Outcome::Aspect => log.lock().unwrap().push(format!("aspect\t{}", p.display())),
                Outcome::Unreadable(e) => log.lock().unwrap().push(format!("unreadable\t{}\t{e}", p.display())),
                Outcome::Keep(_) => {}
            }
            o
        })
        .collect();
    if cancelled() {
        return Err(std::io::Error::other("cancelled"));
    }

    let mut r = Report {
        found: files.len(),
        ..Default::default()
    };
    let mut items = Vec::new();
    for o in outcomes {
        match o {
            Outcome::Keep(i) => items.push(i),
            Outcome::Small => r.small += 1,
            Outcome::Aspect => r.aspect += 1,
            Outcome::Unreadable(_) => r.unreadable += 1,
        }
    }

    // Largest version of each artwork wins.
    items.sort_by(|a, b| b.pixels.cmp(&a.pixels).then(a.name.cmp(&b.name)));
    let mut kept: Vec<Item> = Vec::new();
    let mut seen: HashMap<String, ()> = HashMap::new();
    let mut log = log.into_inner().unwrap();
    for it in items {
        if seen.contains_key(&it.name) {
            r.duplicates += 1;
            log.push(format!("duplicate\t{}", it.src.display()));
            continue;
        }
        if let Some(k) = kept.iter().find(|k| distance(&k.hash, &it.hash) <= f.dup_distance) {
            r.duplicates += 1;
            log.push(format!("duplicate\t{}\tof {}", it.src.display(), k.src.display()));
            continue;
        }
        seen.insert(it.name.clone(), ());
        kept.push(it);
    }
    r.kept = kept.len();

    // Keep each selected image plus anything derived from it (caption, kohya's
    // cached latents), all of which start with the image's 16-hex content id.
    let ids: std::collections::HashSet<&str> = kept.iter().map(|k| &k.name[..16]).collect();
    for e in std::fs::read_dir(out_dir)?.flatten() {
        let name = e.file_name().to_string_lossy().to_string();
        if !name.get(..16).is_some_and(|id| ids.contains(id)) {
            let _ = std::fs::remove_file(e.path());
        }
    }

    let mut src_map = String::new();
    for k in &kept {
        src_map.push_str(&format!("{}\t{}\n", k.name, k.src.display()));
    }
    let _ = std::fs::write(meta_dir.join("sources.tsv"), src_map);
    log.sort();
    let _ = std::fs::write(meta_dir.join("excluded.tsv"), log.join("\n"));
    Ok(r)
}
