//! The full run, start to finish, on a worker thread: environment, base model,
//! dataset cleanup, tagging, captions, training, install.

use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::mpsc::Sender;

use serde::{Deserialize, Serialize};

use crate::captions::{self, CaptionOpts};
use crate::dataset::{self, Filters};
use crate::paths;
use crate::proc::{self, Cancel};
use crate::train::{self, Line, Settings};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    Setup,
    Model,
    Clean,
    Tag,
    Caption,
    Train,
}

impl Stage {
    pub const ALL: [Stage; 6] = [Stage::Setup, Stage::Model, Stage::Clean, Stage::Tag, Stage::Caption, Stage::Train];
    pub fn label(self) -> &'static str {
        match self {
            Stage::Setup => "Environment",
            Stage::Model => "Base model",
            Stage::Clean => "Clean images",
            Stage::Tag => "Tag",
            Stage::Caption => "Caption",
            Stage::Train => "Train",
        }
    }
}

pub enum Ev {
    Begin(Stage),
    Progress(f32, String),
    Done(Stage, String),
    Log(String),
    /// Something the user should act on while training continues.
    Warn(String),
    Step {
        step: u32,
        total: u32,
        loss: Option<f32>,
        rate: String,
        eta: String,
    },
    Run(PathBuf),
    Finished(Result<String, String>),
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Request {
    pub src: PathBuf,
    pub name: String,
    pub trigger: String,
    pub base: PathBuf,
    pub settings: Settings,
}

pub struct Project {
    pub dir: PathBuf,
}

impl Project {
    pub fn new(name: &str) -> Self {
        Self {
            dir: paths::projects().join(paths::slug(name)),
        }
    }
    pub fn img(&self) -> PathBuf {
        self.dir.join("img").join("1_data")
    }
    pub fn train_root(&self) -> PathBuf {
        self.dir.join("img")
    }
    pub fn held(&self) -> PathBuf {
        self.dir.join("held_back")
    }
    pub fn tags(&self) -> PathBuf {
        self.dir.join("tags.jsonl")
    }
    pub fn runs(&self) -> PathBuf {
        self.dir.join("runs")
    }
    pub fn latest_run(&self) -> Option<PathBuf> {
        let mut v: Vec<PathBuf> = std::fs::read_dir(self.runs())
            .ok()?
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.is_dir())
            .collect();
        v.sort();
        v.pop()
    }
}

struct Ctx<'a> {
    tx: &'a Sender<Ev>,
    cancel: &'a Cancel,
    repaint: &'a (dyn Fn() + Send + Sync),
}

impl Ctx<'_> {
    fn send(&self, e: Ev) {
        let _ = self.tx.send(e);
        (self.repaint)();
    }
    fn progress(&self, f: f32, t: impl Into<String>) {
        self.send(Ev::Progress(f, t.into()));
    }
    fn check(&self) -> Result<(), String> {
        if self.cancel.cancelled() { Err("Stopped".into()) } else { Ok(()) }
    }
}

pub fn run(req: Request, tx: Sender<Ev>, cancel: Cancel, repaint: Box<dyn Fn() + Send + Sync>) {
    use windows_sys::Win32::System::Power::{ES_CONTINUOUS, ES_SYSTEM_REQUIRED, SetThreadExecutionState};
    // Overnight runs: keep the PC awake (the screen may still turn off) until done.
    unsafe { SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED) };
    let ctx = Ctx {
        tx: &tx,
        cancel: &cancel,
        repaint: &*repaint,
    };
    let result = run_inner(&req, &ctx);
    unsafe { SetThreadExecutionState(ES_CONTINUOUS) };
    ctx.send(Ev::Finished(result));
}

fn run_inner(req: &Request, ctx: &Ctx) -> Result<String, String> {
    let project = Project::new(&req.name);
    std::fs::create_dir_all(&project.dir).map_err(|e| e.to_string())?;
    let _ = std::fs::write(
        project.dir.join("request.json"),
        serde_json::to_string_pretty(req).unwrap_or_default(),
    );

    // 1. Environment.
    ctx.send(Ev::Begin(Stage::Setup));
    if !crate::setup::ready() {
        let mut status = |s: &str| ctx.progress(0.0, s);
        let mut log = |l: &str| ctx.send(Ev::Log(l.to_string()));
        crate::setup::install(ctx.cancel, &mut status, &mut log)?;
    }
    ctx.send(Ev::Done(Stage::Setup, "Ready".into()));
    ctx.check()?;

    // 2. Base model.
    ctx.send(Ev::Begin(Stage::Model));
    if !req.base.exists() {
        if req.base.file_name().and_then(|n| n.to_str()) == Some(paths::BASE_FILE) {
            download(paths::BASE_URL, &req.base, ctx)?;
        } else {
            return Err(format!("Base model not found: {}", req.base.display()));
        }
    }
    let info = paths::inspect(&req.base).map_err(|e| format!("Can't read base model: {e}"))?;
    if !info.sdxl {
        return Err("That checkpoint is not SDXL / Illustrious.".into());
    }
    let base_name = req.base.file_stem().unwrap_or_default().to_string_lossy().to_string();
    ctx.send(Ev::Done(
        Stage::Model,
        format!("{base_name}{}", if info.vpred { " (v-pred)" } else { "" }),
    ));
    ctx.check()?;

    // 3. Clean.
    ctx.send(Ev::Begin(Stage::Clean));
    // Images held back last time rejoin the pool so cleanup judges them again.
    let _ = std::fs::create_dir_all(project.img());
    if let Ok(rd) = std::fs::read_dir(project.held()) {
        for e in rd.flatten() {
            let _ = std::fs::rename(e.path(), project.img().join(e.file_name()));
        }
    }
    let files = dataset::scan(&req.src);
    if files.is_empty() {
        return Err("No images found in that folder.".into());
    }
    ctx.progress(0.0, format!("Reading {} images", files.len()));
    let tx = ctx.tx.clone();
    let progress = move |d: usize, n: usize| {
        let _ = tx.send(Ev::Progress(d as f32 / n as f32, format!("{d} / {n}")));
    };
    let cancel = ctx.cancel.clone();
    let report = dataset::prepare(
        &files,
        &project.img(),
        &Filters::default(),
        &progress,
        &move || cancel.cancelled(),
        &project.dir,
    )
    .map_err(|e| e.to_string())?;
    ctx.check()?;
    if report.kept < 10 {
        return Err(format!("Only {} usable images. {}", report.kept, report.summary()));
    }
    ctx.send(Ev::Done(Stage::Clean, report.summary()));

    // 4. Tag.
    ctx.send(Ev::Begin(Stage::Tag));
    let script = crate::setup::tagger_script().map_err(|e| e.to_string())?;
    let mut cmd = proc::command(&paths::venv_python());
    cmd.arg(&script).arg("--images").arg(project.img()).arg("--out").arg(project.tags());
    let mut err_tail = Vec::new();
    let code = proc::run(cmd, ctx.cancel, |l| {
        if let Some(j) = l
            .strip_prefix("@kiln ")
            .and_then(|j| serde_json::from_str::<serde_json::Value>(j).ok())
        {
            match j["event"].as_str() {
                Some("progress") => {
                    let (d, n) = (j["done"].as_u64().unwrap_or(0), j["total"].as_u64().unwrap_or(1));
                    ctx.progress(d as f32 / n as f32, format!("{d} / {n}"));
                }
                Some("status") => ctx.progress(0.0, j["text"].as_str().unwrap_or("")),
                Some("error") => err_tail.push(j["text"].as_str().unwrap_or("").to_string()),
                _ => {}
            }
        } else {
            ctx.send(Ev::Log(l.to_string()));
            err_tail.push(l.to_string());
            if err_tail.len() > 8 {
                err_tail.remove(0);
            }
        }
    })
    .map_err(|e| e.to_string())?;
    match code {
        None => return Err("Stopped".into()),
        Some(0) => {}
        Some(c) => return Err(format!("Tagger failed (exit {c}):\n{}", err_tail.join("\n"))),
    }
    ctx.send(Ev::Done(Stage::Tag, "WD EVA02-Large v3".into()));

    // 5. Captions.
    ctx.send(Ev::Begin(Stage::Caption));
    let s = &req.settings;
    let copts = CaptionOpts {
        general: s.tag_general,
        character: s.tag_character,
        skip_comics: s.skip_comics,
        skip_empty: s.skip_empty,
    };
    let trigger = req.trigger.trim().replace(',', " ");
    let cap = captions::write(&project.tags(), &project.img(), &project.held(), &trigger, &copts).map_err(|e| e.to_string())?;
    if cap.written < 10 {
        return Err(format!("Only {} images left after captioning.", cap.written));
    }
    let mut note = format!("{} captioned", cap.written);
    if cap.comics > 0 {
        note += &format!(" · {} comic pages held back", cap.comics);
    }
    if cap.empty > 0 {
        note += &format!(" · {} without people held back", cap.empty);
    }
    if cap.untagged > 0 {
        note += &format!(" · {} unreadable", cap.untagged);
    }
    let _ = std::fs::write(
        project.dir.join("tag_frequency.txt"),
        cap.top.iter().map(|(t, n)| format!("{n}\t{t}")).collect::<Vec<_>>().join("\n"),
    );
    ctx.send(Ev::Done(Stage::Caption, note));
    ctx.check()?;

    // 6. Train.
    ctx.send(Ev::Begin(Stage::Train));
    let vram = train::vram_mib();
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let run_dir = project.runs().join(format!("run-{stamp}"));
    std::fs::create_dir_all(&run_dir).map_err(|e| e.to_string())?;
    let prompts = run_dir.join("prompts.txt");
    std::fs::write(&prompts, captions::sample_prompts(&trigger, &cap.top).join("\n")).map_err(|e| e.to_string())?;
    ctx.send(Ev::Run(run_dir.clone()));

    let lora_name = paths::slug(&req.name);
    let mut settings = s.clone();
    let mut attempt = 0u32;
    // Free VRAM a retry waits for after an out-of-VRAM failure that kiln can't
    // fix losslessly (the user's own apps hold too much).
    let mut want_free: Option<u32> = None;
    loop {
        if let Some(want) = want_free {
            wait_for_vram(ctx, want)?;
        }
        attempt += 1;
        let plan = train::plan(cap.written, &settings, vram);
        let _ = std::fs::write(run_dir.join("plan.json"), serde_json::to_string_pretty(&plan).unwrap_or_default());
        let job = train::Job {
            base: &req.base,
            vpred: info.vpred,
            train_dir: &project.train_root(),
            output_dir: &run_dir,
            name: &lora_name,
            trigger: &trigger,
            prompts: &prompts,
            settings: &settings,
            plan: &plan,
        };
        let mut args = train::args(&job);
        if attempt > 1 {
            // The "before training" previews already exist from the first try.
            args.retain(|a| a != "--sample_at_first");
        }
        let _ = std::fs::write(run_dir.join("command.txt"), args.join("\n"));
        ctx.progress(
            0.0,
            format!(
                "{} steps · batch {}×{} · ≈{:.1} epochs · caching latents",
                plan.steps, plan.batch, plan.accum, plan.epochs_approx
            ),
        );

        // Append so an out-of-VRAM attempt's log survives the retry.
        let mut log_file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(run_dir.join("train.log"))
            .ok();
        if let Some(f) = log_file.as_mut() {
            let _ = writeln!(f, "===== kiln attempt {attempt} · {} =====", args.join(" "));
        }
        let mut oom = false;
        let mut spill = SpillWatch::new(plan.every);
        let mut tail = Vec::new();
        let launcher = crate::setup::launcher_script().map_err(|e| e.to_string())?;
        let mut cmd = proc::command(&paths::venv_python());
        cmd.arg(&launcher).args(&args).current_dir(paths::sd_scripts());
        cmd.env("PYTORCH_CUDA_ALLOC_CONF", "garbage_collection_threshold:0.8");
        let free_at_launch = train::vram_free_mib();
        if let Some(f) = train::vram_fraction() {
            cmd.env("KILN_VRAM_FRACTION", format!("{f:.3}"));
            ctx.send(Ev::Log(format!("VRAM cap {:.0}% of the card", f * 100.0)));
        }
        let code = proc::run(cmd, ctx.cancel, |l| {
            if let Some(f) = log_file.as_mut() {
                let _ = writeln!(f, "{l}");
            }
            if train::is_oom(l) {
                oom = true;
            }
            match train::parse(l) {
                Line::Step {
                    step,
                    total,
                    rate,
                    eta,
                    loss,
                } => {
                    if let Some(w) = spill.step(step) {
                        ctx.send(Ev::Warn(w));
                    }
                    ctx.send(Ev::Step {
                        step,
                        total,
                        loss,
                        rate,
                        eta,
                    });
                }
                Line::Bar { label, done, total } => {
                    let what = if label.is_empty() { "Preparing".to_string() } else { label };
                    ctx.progress(done as f32 / total.max(1) as f32, format!("{what} {done}/{total}"));
                }
                Line::Other => {
                    tail.push(l.to_string());
                    if tail.len() > 14 {
                        tail.remove(0);
                    }
                    ctx.send(Ev::Log(l.to_string()));
                }
            }
        })
        .map_err(|e| e.to_string())?;
        match code {
            None => return Err("Stopped".into()),
            Some(0) => break,
            Some(_) if oom && plan.batch > 1 => {
                settings.batch = plan.batch / 2;
                ctx.send(Ev::Log(format!(
                    "Out of VRAM at batch {}; retrying at batch {}",
                    plan.batch, settings.batch
                )));
                continue;
            }
            Some(_) if oom && !plan.adam8 && !plan.offload => {
                settings.offload = true;
                ctx.send(Ev::Warn(
                    "Out of VRAM; retrying with the AdamW states in system RAM (same full-precision math, slightly slower).".into(),
                ));
                continue;
            }
            Some(_) if oom => {
                // Nothing left to move off the GPU without lowering precision:
                // wait for the user to close GPU apps instead.
                let total = vram.unwrap_or(0);
                let base = want_free.or(free_at_launch).unwrap_or(0);
                let want = base + 1024;
                if total == 0 || want + 300 > total {
                    return Err(format!(
                        "Out of VRAM even with nothing but the model on the GPU. Last output:
{}",
                        tail.join("
")
                    ));
                }
                want_free = Some(want);
                continue;
            }
            Some(c) => return Err(format!("Training failed (exit {c}). Last output:\n{}", tail.join("\n"))),
        }
    }
    let final_lora = run_dir.join(format!("{lora_name}.safetensors"));
    if !final_lora.exists() {
        return Err("Training finished but no LoRA was written.".into());
    }
    ctx.send(Ev::Done(Stage::Train, "Finished".into()));
    match install(&final_lora, &lora_name) {
        Ok(Some(p)) => Ok(format!("Installed {}", p.display())),
        Ok(None) => Ok(format!("Saved {}", final_lora.display())),
        Err(e) => Ok(format!("Saved {} (install failed: {e})", final_lora.display())),
    }
}

/// Blocks until `want` MiB of VRAM are free (the user closing GPU apps), telling
/// them which apps hold it. Stop cancels.
fn wait_for_vram(ctx: &Ctx, want: u32) -> Result<(), String> {
    let apps = train::vram_apps();
    let named = if apps.is_empty() {
        "other GPU apps".to_string()
    } else {
        apps.iter().take(5).cloned().collect::<Vec<_>>().join(", ")
    };
    ctx.send(Ev::Warn(format!(
        "Out of VRAM at full precision. Close {named} (or turn off their hardware acceleration) and training restarts by itself; kiln won't lower quality to fit."
    )));
    let gb = |m: u32| m as f32 / 1024.0;
    loop {
        ctx.check()?;
        let free = train::vram_free_mib().unwrap_or(0);
        if free >= want {
            ctx.send(Ev::Log(format!("{:.1} GB VRAM free, restarting training", gb(free))));
            return Ok(());
        }
        ctx.progress(
            free as f32 / want as f32,
            format!("Waiting for free VRAM · {:.1} of {:.1} GB", gb(free), gb(want)),
        );
        for _ in 0..20 {
            ctx.check()?;
            std::thread::sleep(std::time::Duration::from_millis(100));
        }
    }
}

/// Windows doesn't fail when VRAM runs out: the driver quietly spills into
/// system RAM and every step gets 10x+ slower. Spot that from step timing.
struct SpillWatch {
    every: u32,
    last: Option<(u32, std::time::Instant)>,
    times: Vec<f32>,
    warned: bool,
}

impl SpillWatch {
    fn new(every: u32) -> Self {
        Self {
            every: every.max(1),
            last: None,
            times: Vec::new(),
            warned: false,
        }
    }

    fn step(&mut self, step: u32) -> Option<String> {
        // tqdm reprints the same step several times; time from its first print.
        if self.last.is_some_and(|(s, _)| s == step) {
            return None;
        }
        let now = std::time::Instant::now();
        let prev = self.last.replace((step, now));
        let (ps, pt) = prev?;
        if step != ps + 1 || step <= 2 {
            return None;
        }
        // The step after a checkpoint includes preview rendering; skip it.
        if (step - 1).is_multiple_of(self.every) {
            return None;
        }
        self.times.push(now.duration_since(pt).as_secs_f32());
        if self.warned || self.times.len() < 12 {
            return None;
        }
        let mut base: Vec<f32> = self.times[..8].to_vec();
        base.sort_by(f32::total_cmp);
        let base = base[4];
        let recent: f32 = self.times[self.times.len() - 4..].iter().sum::<f32>() / 4.0;
        if base > 0.3 && recent > base * 3.0 {
            self.warned = true;
            return Some(format!(
                "Training slowed from {base:.1}s to {recent:.1}s per step: the GPU ran out of memory and Windows is spilling into system RAM. Close games, browsers and other GPU apps (or set CUDA Sysmem Fallback Policy to \"Prefer No Sysmem Fallback\" for python.exe in the NVIDIA Control Panel)."
            ));
        }
        None
    }
}

/// Every checkpoint in a run with its step (final = u32::MAX) and preview images.
pub struct Checkpoint {
    pub path: PathBuf,
    pub step: u32,
    pub samples: Vec<PathBuf>,
}

pub fn checkpoints(run: &Path) -> (Vec<Checkpoint>, Vec<PathBuf>) {
    let mut cks = Vec::new();
    let mut baseline = Vec::new();
    let mut samples: Vec<(u32, PathBuf)> = Vec::new();
    if let Ok(rd) = std::fs::read_dir(run.join("sample")) {
        for e in rd.flatten() {
            let p = e.path();
            let name = p.file_name().unwrap().to_string_lossy().to_string();
            // `{name}_{step:06}_{idx:02}_{timestamp}_{seed}.png`, name may contain '_'.
            let parts: Vec<&str> = name.trim_end_matches(".png").rsplitn(5, '_').collect();
            if parts.len() == 5
                // `e000000` is the before-training baseline (sample_at_first).
                && let Ok(step) = parts[3].trim_start_matches('e').parse::<u32>()
            {
                samples.push((step, p));
            }
        }
    }
    samples.sort();
    let mut max_step = 0;
    if let Ok(rd) = std::fs::read_dir(run) {
        for e in rd.flatten() {
            let p = e.path();
            if p.extension().and_then(|x| x.to_str()) != Some("safetensors") {
                continue;
            }
            let stem = p.file_stem().unwrap().to_string_lossy().to_string();
            let step = match stem.rsplit_once("-step") {
                Some((_, s)) => s.parse().unwrap_or(0),
                None => u32::MAX,
            };
            if step != u32::MAX {
                max_step = max_step.max(step);
            }
            cks.push(Checkpoint {
                path: p,
                step,
                samples: Vec::new(),
            });
        }
    }
    for (step, p) in samples {
        if step == 0 {
            baseline.push(p);
            continue;
        }
        let target = if cks.iter().any(|c| c.step == step) {
            step
        } else if step >= max_step {
            u32::MAX
        } else {
            continue;
        };
        if let Some(c) = cks.iter_mut().find(|c| c.step == target) {
            c.samples.push(p);
        }
    }
    cks.sort_by_key(|c| c.step);
    if cks.len() >= 2 && cks.last().is_some_and(|c| c.samples.is_empty()) {
        let prev = cks[cks.len() - 2].samples.clone();
        cks.last_mut().unwrap().samples = prev;
    }
    (cks, baseline)
}

/// Copies a checkpoint into Stability Matrix's Lora folder as `<name>.safetensors`
/// with its first sample as the preview. Returns where it went.
pub fn install(lora: &Path, name: &str) -> std::io::Result<Option<PathBuf>> {
    let Some(dir) = paths::lora_dir(paths::stability_matrix().as_deref()) else {
        return Ok(None);
    };
    std::fs::create_dir_all(&dir)?;
    let dst = dir.join(format!("{name}.safetensors"));
    let tmp = dir.join(format!("{name}.safetensors.kiln-tmp"));
    std::fs::copy(lora, &tmp)?;
    std::fs::rename(&tmp, &dst)?;
    let run = lora.parent().unwrap_or(Path::new("."));
    let (cks, _) = checkpoints(run);
    if let Some(sample) = cks.iter().find(|c| c.path == lora).and_then(|c| c.samples.first()) {
        let _ = std::fs::copy(sample, dir.join(format!("{name}.preview.png")));
    }
    Ok(Some(dst))
}

/// Resumable download (the base model is ~7 GB).
fn download(url: &str, dst: &Path, ctx: &Ctx) -> Result<(), String> {
    if let Some(d) = dst.parent() {
        std::fs::create_dir_all(d).map_err(|e| e.to_string())?;
    }
    let part = dst.with_extension("safetensors.part");
    let mut complete = false;
    for attempt in 0..6 {
        ctx.check()?;
        let have = std::fs::metadata(&part).map(|m| m.len()).unwrap_or(0);
        let mut req = ureq::get(url);
        if have > 0 {
            req = req.header("Range", format!("bytes={have}-"));
        }
        let resp = match req.call() {
            Ok(r) => r,
            Err(ureq::Error::StatusCode(416)) => {
                complete = true;
                break;
            }
            Err(e) => {
                ctx.send(Ev::Log(format!("download error (attempt {}): {e}", attempt + 1)));
                std::thread::sleep(std::time::Duration::from_secs(3));
                continue;
            }
        };
        let resumed = resp.status().as_u16() == 206;
        let len: u64 = resp
            .headers()
            .get("content-length")
            .and_then(|v| v.to_str().ok())
            .and_then(|v| v.parse().ok())
            .unwrap_or(0);
        let start = if resumed { have } else { 0 };
        let total = start + len;
        let mut f = std::fs::OpenOptions::new()
            .create(true)
            .write(true)
            .append(resumed)
            .truncate(!resumed)
            .open(&part)
            .map_err(|e| e.to_string())?;
        let mut r = resp.into_body().into_reader();
        let mut buf = vec![0u8; 1 << 20];
        let mut got = start;
        let mut last = std::time::Instant::now();
        let ok = loop {
            if ctx.cancel.cancelled() {
                return Err("Stopped".into());
            }
            match r.read(&mut buf) {
                Ok(0) => break true,
                Ok(n) => {
                    f.write_all(&buf[..n]).map_err(|e| e.to_string())?;
                    got += n as u64;
                    if last.elapsed().as_millis() > 250 {
                        last = std::time::Instant::now();
                        ctx.progress(
                            if total > 0 { got as f32 / total as f32 } else { 0.0 },
                            format!(
                                "Downloading Illustrious XL v0.1 · {:.2} / {:.2} GB",
                                got as f64 / 1e9,
                                total as f64 / 1e9
                            ),
                        );
                    }
                }
                Err(e) => {
                    ctx.send(Ev::Log(format!("download interrupted: {e}")));
                    break false;
                }
            }
        };
        drop(f);
        if ok && (total == 0 || got >= total) {
            complete = true;
            break;
        }
    }
    if !complete {
        return Err("Download failed after several attempts; press Start to resume it.".into());
    }
    std::fs::rename(&part, dst).map_err(|e| format!("download incomplete: {e}"))?;
    Ok(())
}
