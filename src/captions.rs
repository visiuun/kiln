//! Tagger output -> Illustrious captions.
//!
//! Every visible thing is tagged so the LoRA learns the artist's *style*
//! (attached to the trigger) instead of baking subjects, outfits or
//! characters into it. Tags use Danbooru spelling with spaces, the way
//! Illustrious was trained and the way people prompt it.

use std::collections::HashMap;
use std::path::Path;

use serde::Deserialize;

#[derive(Deserialize)]
struct Rec {
    f: String,
    #[serde(default)]
    r: HashMap<String, f32>,
    #[serde(default)]
    g: Vec<(String, f32)>,
    #[serde(default)]
    c: Vec<(String, f32)>,
    /// Series / copyright (PixAI tagger; absent in older WD tag files).
    #[serde(default)]
    y: Vec<(String, f32)>,
    #[serde(default)]
    error: Option<String>,
}

#[derive(Clone, Copy, Debug)]
pub struct CaptionOpts {
    pub general: f32,
    pub character: f32,
    /// Leave comics / 4koma pages out of training: panel borders and speech
    /// bubbles bleed into everything the LoRA draws.
    pub skip_comics: bool,
    /// Leave out images with nobody in them. For a character artist these are
    /// almost always Patreon/Mega link placeholders, announcements or logos.
    pub skip_empty: bool,
}

impl Default for CaptionOpts {
    fn default() -> Self {
        Self {
            general: 0.35,
            character: 0.85,
            skip_comics: true,
            skip_empty: true,
        }
    }
}

#[derive(Default, Debug)]
pub struct CaptionReport {
    pub written: usize,
    pub comics: usize,
    pub empty: usize,
    pub untagged: usize,
    /// Most common tags, most frequent first (for sample prompts and display).
    pub top: Vec<(String, usize)>,
}

const KAOMOJI: &[&str] = &[
    "0_0", "(o)_(o)", "+_+", "+_-", "._.", "<o>_<o>", "<|>_<|>", "=_=", ">_<", "3_3", "6_9", ">_o", "@_@", "^_^", "o_o", "u_u", "x_x",
    "|_|", "||_||",
];

const COMIC: &[&str] = &["comic", "4koma", "2koma", "3koma", "manga"];

fn clean(tag: &str) -> String {
    if KAOMOJI.contains(&tag) {
        tag.to_string()
    } else {
        tag.replace('_', " ")
    }
}

fn is_count(tag: &str) -> bool {
    let t = tag.trim_start_matches(|c: char| c.is_ascii_digit()).trim_start_matches('+');
    tag.starts_with(|c: char| c.is_ascii_digit()) && matches!(t, "girl" | "girls" | "boy" | "boys" | "other" | "others")
        || tag == "no_humans"
}

fn rating(r: &HashMap<String, f32>) -> Option<&'static str> {
    let (top, _) = r.iter().max_by(|a, b| a.1.total_cmp(b.1))?;
    match top.as_str() {
        "sensitive" => Some("sensitive"),
        "questionable" => Some("nsfw"),
        "explicit" => Some("explicit, nsfw"),
        _ => None,
    }
}

/// Writes `<image>.txt` beside every image in `img_dir`; comics (if skipped)
/// and unreadable images are moved to `held_dir` so kohya never sees them.
pub fn write(tags_jsonl: &Path, img_dir: &Path, held_dir: &Path, trigger: &str, o: &CaptionOpts) -> std::io::Result<CaptionReport> {
    let text = std::fs::read_to_string(tags_jsonl)?;
    let mut recs: HashMap<String, Rec> = HashMap::new();
    for line in text.lines() {
        if let Ok(r) = serde_json::from_str::<Rec>(line) {
            recs.insert(r.f.clone(), r);
        }
    }
    let mut rep = CaptionReport::default();
    let mut freq: HashMap<String, usize> = HashMap::new();

    // Held-back images return to the pool first so a threshold change can re-include them.
    if let Ok(rd) = std::fs::read_dir(held_dir) {
        for e in rd.flatten() {
            let _ = std::fs::rename(e.path(), img_dir.join(e.file_name()));
        }
    }

    let mut images: Vec<_> = std::fs::read_dir(img_dir)?
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.extension()
                .and_then(|x| x.to_str())
                .map(|x| crate::dataset::OUT_EXTS.contains(&x))
                == Some(true)
        })
        .collect();
    images.sort();

    for img in images {
        let name = img.file_name().unwrap().to_string_lossy().to_string();
        let txt = img.with_extension("txt");
        let rec = match recs.get(&name) {
            Some(r) if r.error.is_none() => r,
            _ => {
                rep.untagged += 1;
                hold(&img, &txt, held_dir);
                continue;
            }
        };
        if o.skip_comics && rec.g.iter().any(|(t, p)| *p >= 0.5 && COMIC.contains(&t.as_str())) {
            rep.comics += 1;
            hold(&img, &txt, held_dir);
            continue;
        }
        if o.skip_empty && rec.g.iter().any(|(t, p)| *p >= 0.6 && t == "no_humans") {
            rep.empty += 1;
            hold(&img, &txt, held_dir);
            continue;
        }

        let mut counts = Vec::new();
        let mut general = Vec::new();
        for (t, p) in &rec.g {
            if *p < o.general {
                continue;
            }
            if is_count(t) {
                counts.push(clean(t))
            } else {
                general.push(clean(t))
            }
        }
        // Characters and their series share the character threshold: both name
        // a subject the LoRA should not absorb into the style.
        let chars: Vec<String> = rec
            .c
            .iter()
            .chain(&rec.y)
            .filter(|(_, p)| *p >= o.character)
            .map(|(t, _)| clean(t))
            .collect();

        let mut parts = vec![trigger.to_string()];
        parts.extend(counts.iter().cloned());
        parts.extend(chars.iter().cloned());
        if let Some(r) = rating(&rec.r) {
            parts.push(r.to_string());
        }
        parts.extend(general.iter().cloned());
        for t in counts.iter().chain(&general) {
            *freq.entry(t.clone()).or_default() += 1;
        }
        std::fs::write(&txt, parts.join(", "))?;
        rep.written += 1;
    }

    let mut top: Vec<_> = freq.into_iter().collect();
    top.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    top.truncate(60);
    rep.top = top;
    Ok(rep)
}

fn hold(img: &Path, txt: &Path, held_dir: &Path) {
    let _ = std::fs::create_dir_all(held_dir);
    let _ = std::fs::rename(img, held_dir.join(img.file_name().unwrap()));
    let _ = std::fs::remove_file(txt);
}

/// Sample prompts rendered at every checkpoint so epochs can be compared by eye.
/// One shows the artist's own typical subject, the others probe flexibility.
pub fn sample_prompts(trigger: &str, top: &[(String, usize)]) -> Vec<String> {
    const SKIP: &[&str] = &[
        "simple background",
        "white background",
        "signature",
        "watermark",
        "artist name",
        "twitter username",
        "web address",
    ];
    let typical: Vec<&str> = top.iter().map(|(t, _)| t.as_str()).filter(|t| !SKIP.contains(t)).take(14).collect();
    let neg = "lowres, worst quality, low quality, bad anatomy, bad hands, extra digits, fewer digits, jpeg artifacts, signature, watermark, username, blurry, text";
    let q = "masterpiece, best quality, absurdres";
    let p = |body: String, w: u32, h: u32, seed: u32| format!("{trigger}, {body}, {q} --n {neg} --w {w} --h {h} --d {seed} --l 5.5 --s 28");
    let mut out = Vec::new();
    if !typical.is_empty() {
        out.push(p(typical.join(", "), 832, 1216, 1234));
    }
    out.push(p(
        "1girl, solo, looking at viewer, smile, upper body, long hair, school uniform, cherry blossoms, outdoors".into(),
        832,
        1216,
        42,
    ));
    // Same size as the others: a new shape mid-training fragments VRAM.
    out.push(p(
        "1girl, solo, full body, sitting, from side, sundress, beach, ocean, sunset, wind".into(),
        832,
        1216,
        7,
    ));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn characters_and_series_are_captioned() {
        let dir = std::env::temp_dir().join(format!("kiln-cap-y-{}", std::process::id()));
        let (img, held) = (dir.join("img"), dir.join("held"));
        std::fs::create_dir_all(&img).unwrap();
        std::fs::write(img.join("a.png"), b"").unwrap();
        let line = r#"{"f":"a.png","m":"pixai-v1.0","r":{"general":0.9},"g":[["1girl",0.9],["smile",0.5],["blush",0.2]],"c":[["hatsune_miku",0.95],["kagamine_rin",0.4]],"y":[["vocaloid",0.97],["project_diva",0.3]]}"#;
        std::fs::write(dir.join("tags.jsonl"), format!("{line}\n")).unwrap();
        let rep = write(&dir.join("tags.jsonl"), &img, &held, "artist", &CaptionOpts::default()).unwrap();
        assert_eq!(rep.written, 1);
        let cap = std::fs::read_to_string(img.join("a.txt")).unwrap();
        assert_eq!(cap, "artist, 1girl, hatsune miku, vocaloid, smile");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
