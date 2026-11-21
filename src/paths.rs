//! Where things live: kiln's workspace, Stability Matrix, checkpoints.

use std::io::Read;
use std::path::{Path, PathBuf};

/// `%LOCALAPPDATA%\kiln`: the Python env, tagger cache and every project.
pub fn workspace() -> PathBuf {
    let base = std::env::var_os("LOCALAPPDATA")
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir);
    base.join("kiln")
}

pub fn env_dir() -> PathBuf {
    workspace().join("env")
}
pub fn venv_python() -> PathBuf {
    env_dir().join("venv").join("Scripts").join("python.exe")
}
pub fn sd_scripts() -> PathBuf {
    env_dir().join("sd-scripts")
}
pub fn hf_home() -> PathBuf {
    workspace().join("hf")
}
pub fn projects() -> PathBuf {
    workspace().join("projects")
}

/// Stability Matrix's `Data` folder. Portable installs keep it next to the exe,
/// which we find through the paths SM writes into its own log.
pub fn stability_matrix() -> Option<PathBuf> {
    let appdata = std::env::var_os("APPDATA").map(PathBuf::from)?;
    let sm = appdata.join("StabilityMatrix");
    let mut candidates = Vec::new();

    if let Ok(entries) = std::fs::read_dir(sm.join("Logs")) {
        let mut logs: Vec<_> = entries
            .flatten()
            .filter_map(|e| Some((e.metadata().ok()?.modified().ok()?, e.path())))
            .collect();
        logs.sort();
        for (_, log) in logs.iter().rev().take(4) {
            if let Some(dir) = data_dir_from_log(log) {
                candidates.push(dir);
            }
        }
    }
    candidates.push(sm.clone());
    if let Some(home) = std::env::var_os("USERPROFILE").map(PathBuf::from) {
        candidates.push(home.join("Documents").join("Programs").join("StabilityMatrix").join("Data"));
        candidates.push(home.join("StabilityMatrix").join("Data"));
    }
    candidates.into_iter().find(|d| d.join("Models").join("StableDiffusion").is_dir())
}

fn data_dir_from_log(log: &Path) -> Option<PathBuf> {
    let mut f = std::fs::File::open(log).ok()?;
    let mut buf = Vec::new();
    f.by_ref().take(4 << 20).read_to_end(&mut buf).ok()?;
    let text = String::from_utf8_lossy(&buf);
    let needle = "\\Data\\Packages\\";
    let at = text.find(needle)?;
    // Walk back to the drive letter that starts this path.
    let head = &text[..at];
    let start = head.rfind(":\\")?.checked_sub(1)?;
    Some(PathBuf::from(&text[start..at + "\\Data".len()]))
}

#[derive(Clone, Debug)]
pub struct Checkpoint {
    pub path: PathBuf,
    pub name: String,
    /// Base model family from Stability Matrix's CivitAI metadata, if any.
    pub family: Option<String>,
}

/// SDXL-family checkpoints in Stability Matrix's model folder.
pub fn checkpoints(sm: Option<&Path>) -> Vec<Checkpoint> {
    let Some(dir) = sm.map(|d| d.join("Models").join("StableDiffusion")) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    let Ok(entries) = std::fs::read_dir(&dir) else {
        return out;
    };
    for e in entries.flatten() {
        let p = e.path();
        if p.extension()
            .and_then(|x| x.to_str())
            .map(|x| x.eq_ignore_ascii_case("safetensors"))
            != Some(true)
        {
            continue;
        }
        let Ok(info) = inspect(&p) else { continue };
        if !info.sdxl {
            continue;
        }
        let stem = p.file_stem().unwrap().to_string_lossy().to_string();
        let family = std::fs::read_to_string(dir.join(format!("{stem}.cm-info.json")))
            .ok()
            .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
            .and_then(|v| v.get("BaseModel").and_then(|b| b.as_str()).map(str::to_string));
        out.push(Checkpoint {
            path: p,
            name: stem,
            family,
        });
    }
    out.sort_by_key(|c| (c.family.as_deref() != Some("Illustrious"), c.name.to_lowercase()));
    out
}

pub struct ModelInfo {
    pub sdxl: bool,
    pub vpred: bool,
}

/// Reads only the safetensors header: is it SDXL, and is it v-prediction
/// (NoobAI-style checkpoints carry a `v_pred` marker tensor)?
pub fn inspect(path: &Path) -> std::io::Result<ModelInfo> {
    let mut f = std::fs::File::open(path)?;
    let mut len = [0u8; 8];
    f.read_exact(&mut len)?;
    let len = u64::from_le_bytes(len);
    if len > 64 << 20 {
        return Err(std::io::Error::other("not a safetensors file"));
    }
    let mut header = vec![0u8; len as usize];
    f.read_exact(&mut header)?;
    let h = String::from_utf8_lossy(&header);
    Ok(ModelInfo {
        sdxl: h.contains("conditioner.embedders.1.model") || h.contains("text_encoder_2"),
        vpred: h.contains("\"v_pred\"") || h.contains("\"modelspec.prediction_type\":\"v"),
    })
}

/// Illustrious XL v0.1, the base nearly every Illustrious model is tuned from.
pub const BASE_URL: &str =
    "https://huggingface.co/OnomaAIResearch/Illustrious-xl-early-release-v0/resolve/main/Illustrious-XL-v0.1.safetensors";
pub const BASE_FILE: &str = "Illustrious-XL-v0.1.safetensors";

/// Where the base model goes: next to the user's other checkpoints if SM exists.
pub fn base_model_path(sm: Option<&Path>) -> PathBuf {
    match sm {
        Some(d) => d.join("Models").join("StableDiffusion").join(BASE_FILE),
        None => workspace().join("models").join(BASE_FILE),
    }
}

pub fn lora_dir(sm: Option<&Path>) -> Option<PathBuf> {
    sm.map(|d| d.join("Models").join("Lora"))
}

/// A folder/file-name safe version of a user string.
pub fn slug(s: &str) -> String {
    let mut out: String = s
        .trim()
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c.to_ascii_lowercase()
            } else {
                '_'
            }
        })
        .collect();
    while out.contains("__") {
        out = out.replace("__", "_");
    }
    let out = out.trim_matches('_').to_string();
    if out.is_empty() { "lora".into() } else { out }
}
