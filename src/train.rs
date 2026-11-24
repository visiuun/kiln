//! Training recipe and the sd-scripts command line that runs it.

use std::path::Path;

use serde::{Deserialize, Serialize};

/// User-facing knobs. Everything not here is fixed to what works best.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct Settings {
    /// 0 = auto from dataset size.
    pub steps: u32,
    pub unet_lr: f32,
    /// 0 = train the U-Net only (best for style; the trigger still works).
    pub te_lr: f32,
    pub dim: u32,
    pub alpha: u32,
    pub conv_dim: u32,
    pub conv_alpha: u32,
    /// 0 = auto from VRAM.
    pub batch: u32,
    pub resolution: u32,
    pub checkpoints: u32,
    pub tag_general: f32,
    pub tag_character: f32,
    pub skip_comics: bool,
    pub skip_empty: bool,
    pub flip: bool,
    /// Force 8-bit AdamW (quantised optimizer states). Never switched on
    /// automatically: kiln frees VRAM losslessly instead.
    pub adam8: bool,
    /// Keep the frozen base model in fp8 (frees ~2.5 GB, slight quality cost).
    /// Never switched on automatically.
    pub fp8: bool,
    /// Keep the fp32 AdamW states in system RAM. Set by kiln on an out-of-VRAM
    /// retry; small cards get it from the start (see `offload_optimizer`).
    #[serde(skip)]
    pub offload: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            steps: 0,
            unet_lr: 1e-4,
            te_lr: 0.0,
            dim: 32,
            alpha: 16,
            conv_dim: 16,
            conv_alpha: 8,
            batch: 0,
            resolution: 1024,
            checkpoints: 8,
            tag_general: 0.35,
            tag_character: 0.85,
            skip_comics: true,
            skip_empty: true,
            flip: false,
            adam8: false,
            fp8: false,
            offload: false,
        }
    }
}

/// Effective batch every run aims for; small cards reach it with accumulation.
pub const EFFECTIVE_BATCH: u32 = 4;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Plan {
    pub images: usize,
    pub batch: u32,
    pub accum: u32,
    pub steps: u32,
    pub every: u32,
    pub epochs_approx: f32,
    pub adam8: bool,
    /// Full-precision AdamW with its states in system RAM instead of VRAM.
    #[serde(default)]
    pub offload: bool,
}

pub fn vram_mib() -> Option<u32> {
    let out = crate::proc::command(Path::new("nvidia-smi"))
        .args(["--query-gpu=memory.total", "--format=csv,noheader,nounits"])
        .output()
        .ok()?;
    String::from_utf8_lossy(&out.stdout).lines().next()?.trim().parse().ok()
}

pub fn vram_used_mib() -> Option<u32> {
    let out = crate::proc::command(Path::new("nvidia-smi"))
        .args(["--query-gpu=memory.used", "--format=csv,noheader,nounits"])
        .output()
        .ok()?;
    String::from_utf8_lossy(&out.stdout).lines().next()?.trim().parse().ok()
}

pub fn vram_free_mib() -> Option<u32> {
    Some(vram_mib()?.saturating_sub(vram_used_mib()?))
}

/// Apps holding the most VRAM, biggest first. Windows' per-process counters
/// overcount, so only the names are shown, never sizes.
pub fn vram_apps() -> Vec<String> {
    const SCRIPT: &str = r#"(Get-Counter '\GPU Process Memory(*)\Dedicated Usage' -ErrorAction SilentlyContinue).CounterSamples |
 Where-Object CookedValue -gt 100MB | Sort-Object CookedValue -Descending | ForEach-Object {
 if ($_.InstanceName -match 'pid_(\d+)_') { (Get-Process -Id $matches[1] -ErrorAction SilentlyContinue).ProcessName } }"#;
    let Ok(out) = crate::proc::command(Path::new("powershell"))
        .args(["-NoProfile", "-NonInteractive", "-Command", SCRIPT])
        .output()
    else {
        return Vec::new();
    };
    let skip = ["dwm", "explorer", "kiln", "python", "csrss", "System", "Idle"];
    let mut names: Vec<String> = Vec::new();
    for n in String::from_utf8_lossy(&out.stdout).lines().map(str::trim) {
        if !n.is_empty() && !skip.iter().any(|s| s.eq_ignore_ascii_case(n)) && !names.iter().any(|x| x == n) {
            names.push(n.to_string());
        }
    }
    names
}

/// Share of VRAM the trainer may use: what's free right now minus a safety margin.
pub fn vram_fraction() -> Option<f32> {
    let (total, used) = (vram_mib()? as f32, vram_used_mib()? as f32);
    Some(((total - used - 350.0) / total).clamp(0.5, 0.98))
}

pub fn gpu_name() -> Option<String> {
    let out = crate::proc::command(Path::new("nvidia-smi"))
        .args(["--query-gpu=name", "--format=csv,noheader"])
        .output()
        .ok()?;
    Some(String::from_utf8_lossy(&out.stdout).lines().next()?.trim().to_string()).filter(|s| !s.is_empty())
}

/// Measured on a 12 GB RTX 5070 at 1024px: batch 2 overflows into shared system
/// memory (Windows spills instead of failing, ~15x slower). Batch 1 with full
/// AdamW, bf16 VAE and kiln's VRAM cap peaks at ~11.5 GB incl. the desktop.
pub fn auto_batch(vram: Option<u32>) -> u32 {
    match vram.unwrap_or(8192) {
        v if v >= 22_000 => 4,
        v if v >= 15_000 => 2,
        _ => 1,
    }
}

/// 8-bit AdamW only when the user asks for it. Offloaded fp32 states take less
/// VRAM than 8-bit states on the GPU, so small cards never need it.
pub fn use_adam8(s: &Settings, _vram: Option<u32>) -> bool {
    s.adam8
}

/// Below 16 GB the ~0.9 GB of fp32 AdamW states decide whether a run fits next
/// to whatever the desktop holds (1.5-2.5 GB measured on a 12 GB card), so they
/// go to system RAM from the start. Same math, ~2% slower, no OOM retry.
pub fn offload_optimizer(s: &Settings, vram: Option<u32>) -> bool {
    !use_adam8(s, vram) && (s.offload || vram.unwrap_or(8192) < 16_000)
}

/// How long to train. A style needs the model to see roughly 6-20k images
/// regardless of dataset size: small sets repeat more, big sets run ~2-7 epochs.
pub fn plan(images: usize, s: &Settings, vram: Option<u32>) -> Plan {
    let batch = if s.batch > 0 { s.batch } else { auto_batch(vram) };
    let accum = (EFFECTIVE_BATCH / batch).max(1);
    let views = (images as u32 * 8).clamp(6_000, 20_000);
    let target = if s.steps > 0 { s.steps } else { views.div_ceil(batch * accum) };
    let count = s.checkpoints.clamp(1, 20);
    let every = (target.div_ceil(count)).div_ceil(25) * 25;
    let steps = every * count;
    Plan {
        images,
        batch,
        accum,
        steps,
        every,
        epochs_approx: (steps * batch * accum) as f32 / images.max(1) as f32,
        adam8: use_adam8(s, vram),
        offload: offload_optimizer(s, vram),
    }
}

pub struct Job<'a> {
    pub base: &'a Path,
    pub vpred: bool,
    pub train_dir: &'a Path,
    pub output_dir: &'a Path,
    pub name: &'a str,
    pub trigger: &'a str,
    pub prompts: &'a Path,
    pub settings: &'a Settings,
    pub plan: &'a Plan,
}

pub fn args(j: &Job) -> Vec<String> {
    let s = j.settings;
    let p = j.plan;
    let path = |p: &Path| p.to_string_lossy().to_string();
    let warmup = (p.steps as f32 * 0.05).round() as u32;
    let mut a: Vec<String> = vec![
        path(&crate::paths::sd_scripts().join("sdxl_train_network.py")),
        "--pretrained_model_name_or_path".into(),
        path(j.base),
        "--train_data_dir".into(),
        path(j.train_dir),
        "--output_dir".into(),
        path(j.output_dir),
        "--output_name".into(),
        j.name.into(),
        "--save_model_as".into(),
        "safetensors".into(),
        "--save_precision".into(),
        "fp16".into(),
        "--mixed_precision".into(),
        "bf16".into(),
        // Network: LoRA on attention/MLP plus the 3x3 convs (LoCon), which
        // carry line weight, shading and texture: the bulk of an art style.
        "--network_module".into(),
        "networks.lora".into(),
        "--network_dim".into(),
        s.dim.to_string(),
        "--network_alpha".into(),
        s.alpha.to_string(),
        "--network_args".into(),
        format!("conv_dim={}", s.conv_dim),
        format!("conv_alpha={}", s.conv_alpha),
        // Data.
        "--resolution".into(),
        format!("{0},{0}", s.resolution),
        "--enable_bucket".into(),
        "--min_bucket_reso".into(),
        "512".into(),
        "--max_bucket_reso".into(),
        "2048".into(),
        "--bucket_reso_steps".into(),
        "64".into(),
        "--caption_extension".into(),
        ".txt".into(),
        "--shuffle_caption".into(),
        "--keep_tokens".into(),
        "1".into(),
        "--max_token_length".into(),
        "225".into(),
        "--cache_latents".into(),
        "--cache_latents_to_disk".into(),
        // VAE stays bf16 (no NaN issue unlike fp16). An fp32 VAE decoding the
        // preview images overflows 12 GB and made each preview take ~10 min.
        "--max_data_loader_n_workers".into(),
        "2".into(),
        "--persistent_data_loader_workers".into(),
        // Optimisation.
        "--train_batch_size".into(),
        p.batch.to_string(),
        "--gradient_accumulation_steps".into(),
        p.accum.to_string(),
        "--max_train_steps".into(),
        p.steps.to_string(),
        "--optimizer_type".into(),
        match (p.adam8, p.offload) {
            (true, _) => "AdamW8bit",
            (false, true) => "kiln_optim.OffloadAdamW",
            (false, false) => "AdamW",
        }
        .into(),
        "--optimizer_args".into(),
        "weight_decay=0.01".into(),
        "betas=0.9,0.99".into(),
        "--unet_lr".into(),
        format!("{:e}", s.unet_lr),
        "--learning_rate".into(),
        format!("{:e}", s.unet_lr),
        "--lr_scheduler".into(),
        "cosine".into(),
        "--lr_warmup_steps".into(),
        warmup.to_string(),
        "--max_grad_norm".into(),
        "1.0".into(),
        "--min_snr_gamma".into(),
        "5".into(),
        "--gradient_checkpointing".into(),
        "--sdpa".into(),
        "--seed".into(),
        "42".into(),
        // Checkpoints and previews on the same cadence.
        "--save_every_n_steps".into(),
        p.every.to_string(),
        "--sample_every_n_steps".into(),
        p.every.to_string(),
        "--sample_prompts".into(),
        path(j.prompts),
        "--sample_sampler".into(),
        "euler_a".into(),
        "--sample_at_first".into(),
        "--training_comment".into(),
        format!("kiln: {} images, trigger '{}'", p.images, j.trigger),
    ];
    if s.te_lr > 0.0 {
        a.extend(["--text_encoder_lr".into(), format!("{:e}", s.te_lr)]);
    } else {
        a.push("--network_train_unet_only".into());
    }
    if j.vpred {
        a.extend(["--v_parameterization".into(), "--zero_terminal_snr".into()]);
    } else {
        // Lets the LoRA reach true darks and brights (eps models only).
        a.extend(["--noise_offset".into(), "0.0357".into()]);
    }
    if s.flip {
        a.push("--flip_aug".into());
    }
    if s.fp8 {
        a.push("--fp8_base".into());
    }
    a
}

/// One parsed line of trainer output.
#[derive(Debug, PartialEq)]
pub enum Line {
    Step {
        step: u32,
        total: u32,
        rate: String,
        eta: String,
        loss: Option<f32>,
    },
    Bar {
        label: String,
        done: u32,
        total: u32,
    },
    Other,
}

/// Parses tqdm lines like
/// `steps:  12%|█▏  | 120/1000 [02:00<14:40,  1.00s/it, avr_loss=0.0812]`.
pub fn parse(line: &str) -> Line {
    let Some(bar) = line.find('|') else { return Line::Other };
    let Some(rest) = line[bar + 1..].find('|').map(|i| &line[bar + 1 + i + 1..]) else {
        return Line::Other;
    };
    let rest = rest.trim_start();
    let Some((frac, tail)) = rest.split_once(' ') else {
        return Line::Other;
    };
    let Some((d, t)) = frac.split_once('/') else { return Line::Other };
    let (Ok(done), Ok(total)) = (d.parse::<u32>(), t.parse::<u32>()) else {
        return Line::Other;
    };
    let label = line[..bar]
        .trim()
        .trim_end_matches(|c: char| c == '%' || c.is_ascii_digit())
        .trim()
        .trim_end_matches(':')
        .to_string();
    if label != "steps" {
        return Line::Bar { label, done, total };
    }
    // A log line can be glued onto the bar (`…?it/s]2026-11-17 INFO …`): stop at `]`.
    let inner = tail.trim().trim_start_matches('[');
    let inner = inner.split(']').next().unwrap_or(inner);
    let mut parts = inner.split(',').map(str::trim);
    let times = parts.next().unwrap_or("");
    let eta = times.split_once('<').map(|x| x.1.to_string()).unwrap_or_default();
    let rate = parts.next().unwrap_or("").to_string();
    let loss = parts.find_map(|p| p.strip_prefix("avr_loss=")).and_then(|v| v.parse().ok());
    Line::Step {
        step: done,
        total,
        rate,
        eta,
        loss,
    }
}

pub fn is_oom(line: &str) -> bool {
    line.contains("CUDA out of memory") || line.contains("OutOfMemoryError") || line.contains("CUBLAS_STATUS_ALLOC_FAILED")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_step_line() {
        let l = "steps:  12%|█▏        | 120/1000 [02:00<14:40,  1.00s/it, avr_loss=0.0812]";
        assert_eq!(
            parse(l),
            Line::Step {
                step: 120,
                total: 1000,
                rate: "1.00s/it".into(),
                eta: "14:40".into(),
                loss: Some(0.0812)
            }
        );
    }

    #[test]
    fn parses_glued_line() {
        let l = "steps:   0%|          | 0/50 [00:00<?, ?it/s]2026-11-17 00:41:40 INFO     epoch is incremented.";
        assert_eq!(
            parse(l),
            Line::Step {
                step: 0,
                total: 50,
                rate: "?it/s".into(),
                eta: "?".into(),
                loss: None
            }
        );
    }

    #[test]
    fn parses_other_bar() {
        let l = "100%|██████████| 12/12 [00:03<00:00,  3.51it/s]";
        assert_eq!(
            parse(l),
            Line::Bar {
                label: "".into(),
                done: 12,
                total: 12
            }
        );
    }

    #[test]
    fn plan_is_sane() {
        let s = Settings::default();
        let p = plan(3000, &s, Some(12227));
        assert_eq!((p.batch, p.accum, p.adam8, p.offload), (1, 4, false, true));
        assert!(!plan(3000, &s, Some(24_576)).offload);
        assert!(!plan(3000, &s, Some(6_144)).adam8, "small cards stay full precision");
        assert_eq!(plan(3000, &s, Some(24_576)).batch, 4);
        assert_eq!(p.steps % p.every, 0);
        assert!(p.steps >= 5000 && p.steps <= 5200, "{p:?}");
        let small = plan(60, &s, Some(12227));
        assert!(small.steps >= 1500, "{small:?}");
    }
}
