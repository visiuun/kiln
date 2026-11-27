use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::time::{Duration, Instant};

use eframe::egui::{self, Color32, CornerRadius, RichText, Sense, Stroke, TextureHandle, pos2, vec2};
use serde::{Deserialize, Serialize};

use crate::paths::{self, Checkpoint as Ckpt};
use crate::pipeline::{self, Ev, Project, Request, Stage};
use crate::proc::Cancel;
use crate::train::{self, Settings};

const BG: Color32 = Color32::BLACK;
const DIM: Color32 = Color32::from_gray(110);
const FAINT: Color32 = Color32::from_gray(38);
const LINE: Color32 = Color32::from_gray(22);
const TEXT: Color32 = Color32::from_gray(225);
const RED: Color32 = Color32::from_rgb(255, 95, 95);

pub fn run(autostart: bool, shutdown: Option<bool>) {
    let icon = egui::IconData {
        rgba: crate::icon::icon_rgba(64),
        width: 64,
        height: 64,
    };
    let opts = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("kiln")
            .with_icon(icon)
            .with_inner_size([1120.0, 780.0])
            .with_min_inner_size([860.0, 560.0])
            .with_decorations(false),
        ..Default::default()
    };
    let _ = eframe::run_native(
        "kiln",
        opts,
        Box::new(move |cc| {
            let mut app = App::new(&cc.egui_ctx);
            if let Some(s) = shutdown {
                app.form.shutdown = s;
            }
            if autostart {
                app.start(&cc.egui_ctx);
            }
            Ok(Box::new(app))
        }),
    );
}

/// What the form remembers between launches.
#[derive(Serialize, Deserialize, Default)]
#[serde(default)]
struct Saved {
    src: Option<PathBuf>,
    trigger: String,
    name: String,
    base: Option<PathBuf>,
    settings: Settings,
    /// Shut the PC down when a run ends (finished or failed, not when stopped).
    shutdown: bool,
}

fn saved_path() -> PathBuf {
    paths::workspace().join("ui.json")
}

#[derive(Clone, Copy, PartialEq)]
enum St {
    Pending,
    Active,
    Done,
    Failed,
}

struct Thumb {
    tex: TextureHandle,
    size: [usize; 2],
}

/// A decoded image coming back from a loader thread: RGBA pixels and size.
type Loaded = (PathBuf, Option<(Vec<u8>, [usize; 2])>);

struct App {
    form: Saved,
    found: Option<usize>,
    sm: Option<PathBuf>,
    models: Vec<Ckpt>,
    gpu: String,
    vram: Option<u32>,
    show_adv: bool,

    rx: Option<Receiver<Ev>>,
    cancel: Cancel,
    stages: HashMap<u8, (St, String)>,
    progress: (f32, String),
    step: Option<(u32, u32, String, String)>,
    losses: Vec<(u32, f32)>,
    log: Vec<String>,
    show_log: bool,
    result: Option<Result<String, String>>,
    warning: Option<String>,
    shutdown_at: Option<Instant>,
    started: Option<Instant>,

    run_dir: Option<PathBuf>,
    cks: Vec<pipeline::Checkpoint>,
    baseline: Vec<PathBuf>,
    last_scan: Instant,
    thumbs: HashMap<PathBuf, Option<Thumb>>,
    thumb_tx: Sender<Loaded>,
    thumb_rx: Receiver<Loaded>,
    big: Option<PathBuf>,
    big_tex: Option<(PathBuf, Thumb)>,
    toast: Option<(String, Instant)>,
}

fn stage_key(s: Stage) -> u8 {
    s as u8
}

impl App {
    fn new(ctx: &egui::Context) -> Self {
        style(ctx);
        let form: Saved = std::fs::read_to_string(saved_path())
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or_default();
        let sm = paths::stability_matrix();
        let models = paths::checkpoints(sm.as_deref());
        let vram = train::vram_mib();
        let gpu = train::gpu_name().unwrap_or_else(|| "No NVIDIA GPU found".into());
        let (thumb_tx, thumb_rx) = channel();
        let mut app = Self {
            found: form.src.as_ref().map(|s| crate::dataset::scan(s).len()),
            form,
            sm,
            models,
            gpu,
            vram,
            show_adv: false,
            rx: None,
            cancel: Cancel::default(),
            stages: HashMap::new(),
            progress: (0.0, String::new()),
            step: None,
            losses: Vec::new(),
            log: Vec::new(),
            show_log: false,
            result: None,
            warning: None,
            shutdown_at: None,
            started: None,
            run_dir: None,
            cks: Vec::new(),
            baseline: Vec::new(),
            last_scan: Instant::now() - Duration::from_secs(60),
            thumbs: HashMap::new(),
            thumb_tx,
            thumb_rx,
            big: None,
            big_tex: None,
            toast: None,
        };
        if app.form.base.is_none() {
            app.form.base = Some(paths::base_model_path(app.sm.as_deref()));
        }
        app.load_previous_run();
        app
    }

    /// New dataset folder: count its images and guess the trigger from its name.
    fn set_src(&mut self, dir: PathBuf) {
        self.found = Some(crate::dataset::scan(&dir).len());
        if self.form.trigger.trim().is_empty() || self.form.src.is_some() {
            let t = dir.file_name().map(|n| n.to_string_lossy().to_lowercase()).unwrap_or_default();
            self.form.trigger = guess_trigger(&t);
            self.form.name = format!("{}_kiln", paths::slug(&self.form.trigger));
        }
        self.form.src = Some(dir);
        self.save();
    }

    fn running(&self) -> bool {
        self.rx.is_some()
    }

    fn save(&self) {
        let _ = std::fs::create_dir_all(paths::workspace());
        let _ = std::fs::write(saved_path(), serde_json::to_string_pretty(&self.form).unwrap_or_default());
    }

    fn load_previous_run(&mut self) {
        if self.form.name.trim().is_empty() {
            return;
        }
        if let Some(run) = Project::new(&self.form.name).latest_run() {
            self.run_dir = Some(run);
            self.rescan();
            if self.cks.iter().any(|c| c.step == u32::MAX) {
                for s in Stage::ALL {
                    self.stages.insert(stage_key(s), (St::Done, String::new()));
                }
            }
        }
    }

    fn rescan(&mut self) {
        self.last_scan = Instant::now();
        if let Some(run) = &self.run_dir {
            let (cks, base) = pipeline::checkpoints(run);
            self.cks = cks;
            self.baseline = base;
            if self.losses.is_empty()
                && let Ok(log) = std::fs::read_to_string(run.join("train.log"))
            {
                for l in log.lines() {
                    if let train::Line::Step {
                        step, loss: Some(loss), ..
                    } = train::parse(l)
                        && self.losses.last().map(|x| x.0) != Some(step)
                    {
                        self.losses.push((step, loss));
                    }
                }
            }
        }
    }

    fn start(&mut self, ctx: &egui::Context) {
        let Some(src) = self.form.src.clone() else { return };
        let base = self.form.base.clone().unwrap_or_else(|| paths::base_model_path(self.sm.as_deref()));
        if self.form.name.trim().is_empty() {
            self.form.name = format!("{}_kiln", paths::slug(&self.form.trigger));
        }
        self.save();
        let req = Request {
            src,
            name: self.form.name.trim().to_string(),
            trigger: self.form.trigger.trim().to_lowercase(),
            base,
            settings: self.form.settings.clone(),
        };
        let (tx, rx) = channel();
        self.cancel = Cancel::default();
        let cancel = self.cancel.clone();
        let c = ctx.clone();
        std::thread::spawn(move || pipeline::run(req, tx, cancel, Box::new(move || c.request_repaint())));
        self.rx = Some(rx);
        self.stages.clear();
        self.progress = (0.0, String::new());
        self.step = None;
        self.losses.clear();
        self.log.clear();
        self.result = None;
        self.warning = None;
        self.started = Some(Instant::now());
        self.run_dir = None;
        self.cks.clear();
        self.baseline.clear();
    }

    fn tick(&mut self, ctx: &egui::Context) {
        let mut finished = false;
        let events: Vec<Ev> = self.rx.as_ref().map(|rx| rx.try_iter().collect()).unwrap_or_default();
        {
            for ev in events {
                match ev {
                    Ev::Begin(s) => {
                        self.stages.insert(stage_key(s), (St::Active, String::new()));
                        self.progress = (0.0, String::new());
                    }
                    Ev::Progress(f, t) => self.progress = (f, t),
                    Ev::Done(s, t) => {
                        self.stages.insert(stage_key(s), (St::Done, t));
                    }
                    Ev::Log(l) => {
                        self.log.push(l);
                        if self.log.len() > 400 {
                            self.log.drain(..100);
                        }
                    }
                    Ev::Warn(w) => self.warning = Some(w),
                    Ev::Step {
                        step,
                        total,
                        loss,
                        rate,
                        eta,
                    } => {
                        if let Some(l) = loss
                            && self.losses.last().map(|x| x.0) != Some(step)
                        {
                            self.losses.push((step, l));
                        }
                        self.progress = (step as f32 / total.max(1) as f32, String::new());
                        self.step = Some((step, total, rate, eta));
                    }
                    Ev::Run(p) => {
                        self.run_dir = Some(p);
                        self.rescan();
                    }
                    Ev::Finished(r) => {
                        if r.is_err() {
                            for st in self.stages.values_mut() {
                                if st.0 == St::Active {
                                    st.0 = St::Failed;
                                }
                            }
                        }
                        let stopped = matches!(&r, Err(e) if e == "Stopped");
                        if self.form.shutdown && !stopped {
                            let _ = crate::proc::command(Path::new("shutdown"))
                                .args(["/s", "/t", "120", "/c", "kiln finished training. The PC shuts down in 2 minutes."])
                                .spawn();
                            self.shutdown_at = Some(Instant::now() + Duration::from_secs(120));
                        }
                        self.result = Some(r);
                        finished = true;
                    }
                }
            }
        }
        if finished {
            self.rx = None;
            self.rescan();
        }
        if self.running() && self.last_scan.elapsed() > Duration::from_secs(4) {
            self.rescan();
        }
        while let Ok((p, img)) = self.thumb_rx.try_recv() {
            let t = img.map(|(rgba, size)| Thumb {
                tex: ctx.load_texture(
                    p.to_string_lossy(),
                    egui::ColorImage::from_rgba_unmultiplied(size, &rgba),
                    egui::TextureOptions::LINEAR,
                ),
                size,
            });
            match t {
                Some(t) if self.big.as_ref() == Some(&p) => self.big_tex = Some((p, t)),
                t => {
                    self.thumbs.insert(p, t);
                }
            }
        }
        if self.running() {
            ctx.request_repaint_after(Duration::from_millis(500));
        }
    }

    fn load_image(&self, p: &Path, max: u32, ctx: &egui::Context) {
        let tx = self.thumb_tx.clone();
        let p = p.to_path_buf();
        let c = ctx.clone();
        std::thread::spawn(move || {
            let img = image::open(&p).ok().map(|i| {
                let i = if i.width() > max || i.height() > max {
                    i.resize(max, max, image::imageops::FilterType::Triangle)
                } else {
                    i
                };
                let rgba = i.to_rgba8();
                let size = [rgba.width() as usize, rgba.height() as usize];
                (rgba.into_raw(), size)
            });
            let _ = tx.send((p, img));
            c.request_repaint();
        });
    }

    fn thumb(&mut self, ui: &mut egui::Ui, p: &Path, h: f32) -> Option<egui::Response> {
        match self.thumbs.get(p) {
            None => {
                self.thumbs.insert(p.to_path_buf(), None);
                self.load_image(p, 384, ui.ctx());
                ui.add_space(h * 0.7);
                None
            }
            Some(None) => {
                let (r, _) = ui.allocate_exact_size(vec2(h * 0.7, h), Sense::hover());
                ui.painter().rect_filled(r, 3.0, Color32::from_gray(10));
                None
            }
            Some(Some(t)) => {
                let w = h * t.size[0] as f32 / t.size[1] as f32;
                Some(
                    ui.add(
                        egui::Image::new(&t.tex)
                            .fit_to_exact_size(vec2(w, h))
                            .corner_radius(3)
                            .sense(Sense::click()),
                    ),
                )
            }
        }
    }
}

impl eframe::App for App {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        self.tick(&ctx);
        if !self.running() {
            // Folders can be dropped as well as picked.
            if let Some(p) = dropped(&ctx).into_iter().next() {
                let dir = if p.is_dir() { Some(p) } else { p.parent().map(Path::to_path_buf) };
                if let Some(d) = dir {
                    self.set_src(d);
                }
            }
            drop_overlay(&ctx, "Drop the artist's folder");
        }

        egui::Frame::new()
            .fill(BG)
            .stroke(Stroke::new(1.0, FAINT))
            .inner_margin(0.0)
            .show(ui, |ui| {
                ui.set_min_size(ui.available_size());
                self.title_bar(ui, &ctx);
                let rect = ui.available_rect_before_wrap();
                let left_w = 360.0;
                let left = egui::Rect::from_min_size(rect.min, vec2(left_w, rect.height()));
                let right = egui::Rect::from_min_max(pos2(rect.min.x + left_w + 1.0, rect.min.y), rect.max);
                ui.painter()
                    .line_segment([pos2(left.max.x, left.min.y), pos2(left.max.x, left.max.y)], Stroke::new(1.0, LINE));

                let mut lui = ui.new_child(egui::UiBuilder::new().max_rect(left.shrink2(vec2(20.0, 14.0))));
                egui::ScrollArea::vertical()
                    .id_salt("form")
                    .auto_shrink(false)
                    .show(&mut lui, |ui| self.form_ui(ui, &ctx));

                let mut rui = ui.new_child(egui::UiBuilder::new().max_rect(right.shrink2(vec2(22.0, 14.0))));
                self.status_ui(&mut rui, &ctx);
            });

        self.lightbox(&ctx);
    }
}

impl App {
    fn title_bar(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        let (rect, _) = ui.allocate_exact_size(vec2(ui.available_width(), 40.0), Sense::hover());
        let drag = ui.interact(rect, ui.scope_id().with("drag"), Sense::click_and_drag());
        if drag.drag_started() {
            ctx.send_viewport_cmd(egui::ViewportCommand::StartDrag);
        }
        if drag.double_clicked() {
            let max = ctx.input(|i| i.viewport().maximized.unwrap_or(false));
            ctx.send_viewport_cmd(egui::ViewportCommand::Maximized(!max));
        }
        let mut t = ui.new_child(
            egui::UiBuilder::new()
                .max_rect(rect.shrink2(vec2(20.0, 0.0)))
                .layout(egui::Layout::left_to_right(egui::Align::Center)),
        );
        t.label(RichText::new("kiln").size(17.0).strong());
        t.label(RichText::new("illustrious style lora").size(11.5).color(DIM));
        t.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if ui
                .add(egui::Button::new(RichText::new("×").size(17.0).color(DIM)).frame(false))
                .clicked()
            {
                if self.running() {
                    self.cancel.cancel();
                }
                ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            }
            if ui
                .add(egui::Button::new(RichText::new("–").size(15.0).color(DIM)).frame(false))
                .clicked()
            {
                ctx.send_viewport_cmd(egui::ViewportCommand::Minimized(true));
            }
            let vram = self.vram.map(|v| format!(" · {:.0} GB", v as f32 / 1024.0)).unwrap_or_default();
            ui.label(RichText::new(format!("{}{vram}", self.gpu)).size(11.5).color(DIM));
        });
        ui.painter()
            .line_segment([pos2(rect.min.x, rect.max.y), pos2(rect.max.x, rect.max.y)], Stroke::new(1.0, LINE));
    }

    fn form_ui(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        let busy = self.running();
        ui.add_enabled_ui(!busy, |ui| {
            heading(ui, "ARTIST IMAGES");
            let label = match &self.form.src {
                Some(p) => p
                    .file_name()
                    .map(|n| n.to_string_lossy().to_string())
                    .unwrap_or_else(|| p.display().to_string()),
                None => "Choose a folder…".into(),
            };
            if ui
                .add_sized([ui.available_width(), 34.0], egui::Button::new(RichText::new(label).size(14.0)))
                .clicked()
                && let Some(dir) = rfd::FileDialog::new().set_title("Folder of the artist's images").pick_folder()
            {
                self.set_src(dir);
            }
            if self.form.src.is_none() {
                ui.label(RichText::new("or drag the folder onto this window").size(11.5).color(DIM));
            }
            if let Some(n) = self.found {
                let sub = if n == 0 {
                    "no images in this folder (subfolders included)".to_string()
                } else {
                    format!("{n} images found, subfolders included")
                };
                ui.label(RichText::new(sub).size(11.5).color(if n == 0 { RED } else { DIM }));
            }

            heading(ui, "TRIGGER WORD");
            ui.add(
                egui::TextEdit::singleline(&mut self.form.trigger)
                    .desired_width(f32::INFINITY)
                    .hint_text(RichText::new("e.g. artistname").color(FAINT.gamma_multiply(2.2))),
            );
            heading(ui, "LORA FILE NAME");
            ui.add(
                egui::TextEdit::singleline(&mut self.form.name)
                    .desired_width(f32::INFINITY)
                    .hint_text(RichText::new("artistname_kiln").color(FAINT.gamma_multiply(2.2))),
            );

            heading(ui, "TRAIN ON");
            self.base_picker(ui);

            heading(ui, "PLAN");
            let n = self.found.unwrap_or(0);
            if n == 0 {
                ui.label(RichText::new("Pick a folder to see the plan.").size(12.0).color(DIM));
            }
            let p = train::plan(n.max(1), &self.form.settings, self.vram);
            if n > 0 {
                ui.label(
                    RichText::new(format!(
                        "{} steps · batch {}×{} · {} · {} checkpoints",
                        p.steps,
                        p.batch,
                        p.accum,
                        match (p.adam8, p.offload) {
                            (true, _) => "AdamW 8-bit",
                            (false, true) => "AdamW fp32 (states in RAM)",
                            (false, false) => "AdamW fp32",
                        },
                        self.form.settings.checkpoints
                    ))
                    .size(12.5),
                );
                ui.label(
                    RichText::new(format!(
                        "≈{:.1} passes over the cleaned set · rank {}/{} + conv {}/{}",
                        p.epochs_approx,
                        self.form.settings.dim,
                        self.form.settings.alpha,
                        self.form.settings.conv_dim,
                        self.form.settings.conv_alpha
                    ))
                    .size(11.5)
                    .color(DIM),
                );
                ui.label(
                    RichText::new("Estimated from images found; duplicates and tiny images are removed first.")
                        .size(11.0)
                        .color(DIM),
                );
            }

            ui.add_space(6.0);
            let arrow = if self.show_adv { "−" } else { "+" };
            if ui
                .add(egui::Button::new(RichText::new(format!("{arrow}  Advanced")).color(DIM)).frame(false))
                .clicked()
            {
                self.show_adv = !self.show_adv;
            }
            if self.show_adv {
                self.advanced(ui);
            }
        });

        ui.add_space(12.0);
        ui.add_enabled_ui(self.shutdown_at.is_none(), |ui| {
            if ui.checkbox(&mut self.form.shutdown, "Shut down the PC when finished").changed() {
                self.save();
            }
        });
        ui.add_space(4.0);
        let can_start = self.form.src.is_some() && !self.form.trigger.trim().is_empty() && self.found.unwrap_or(0) > 0;
        if busy {
            if ui
                .add_sized(
                    [ui.available_width(), 40.0],
                    egui::Button::new(RichText::new("Stop").size(15.0).color(RED)),
                )
                .clicked()
            {
                self.cancel.cancel();
            }
        } else {
            let b = egui::Button::new(
                RichText::new("Start")
                    .size(15.0)
                    .color(if can_start { Color32::BLACK } else { DIM }),
            )
            .fill(if can_start {
                Color32::from_gray(235)
            } else {
                Color32::from_gray(24)
            });
            let w = ui.available_width();
            let r = ui.add_enabled_ui(can_start, |ui| ui.add_sized([w, 40.0], b)).inner;
            if r.on_disabled_hover_text("Pick a folder and a trigger word").clicked() {
                self.start(ctx);
            }
        }
        ui.add_space(6.0);
        ui.label(
            RichText::new("First run installs a private Python + PyTorch (~6 GB) and the PixAI tagger. Nothing in Stability Matrix is changed except the finished LoRA landing in its Lora folder.")
                .size(11.0)
                .color(FAINT.gamma_multiply(2.4)),
        );
    }

    fn base_picker(&mut self, ui: &mut egui::Ui) {
        let base_default = paths::base_model_path(self.sm.as_deref());
        let current = self.form.base.clone().unwrap_or(base_default.clone());
        let label = |p: &Path| -> String {
            if p.file_name().and_then(|n| n.to_str()) == Some(paths::BASE_FILE) {
                if p.exists() {
                    "Illustrious XL v0.1 (base)".into()
                } else {
                    "Illustrious XL v0.1 (base) · 6.9 GB download".into()
                }
            } else {
                p.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_default()
            }
        };
        let mut pick: Option<PathBuf> = None;
        egui::ComboBox::from_id_salt("base")
            .width(ui.available_width())
            .selected_text(label(&current))
            .show_ui(ui, |ui| {
                if ui.selectable_label(current == base_default, label(&base_default)).clicked() {
                    pick = Some(base_default.clone());
                }
                for m in &self.models {
                    if m.path == base_default {
                        continue;
                    }
                    let fam = m.family.as_deref().map(|f| format!("  · {f}")).unwrap_or_default();
                    if ui.selectable_label(current == m.path, format!("{}{fam}", m.name)).clicked() {
                        pick = Some(m.path.clone());
                    }
                }
                if ui.selectable_label(false, "Browse…").clicked()
                    && let Some(f) = rfd::FileDialog::new().add_filter("SDXL checkpoint", &["safetensors"]).pick_file()
                {
                    pick = Some(f);
                }
            });
        if let Some(p) = pick {
            self.form.base = Some(p);
            self.save();
        }
        let hint = if current == base_default {
            "Best choice: LoRAs trained on the base work on every Illustrious model, including Nova Anime, WAI and the rest."
        } else {
            "Training on a finetune tunes the LoRA to that model; it may transfer less well to others."
        };
        ui.label(RichText::new(hint).size(11.0).color(DIM));
    }

    fn advanced(&mut self, ui: &mut egui::Ui) {
        let plan = train::plan(self.found.unwrap_or(0).max(1), &self.form.settings, self.vram);
        let s = &mut self.form.settings;
        let d = Settings::default();
        ui.label(
            RichText::new("Defaults are the highest quality that fits this GPU. \"auto\" shows what it resolves to.")
                .size(11.0)
                .color(DIM),
        );
        ui.add_space(4.0);
        egui::Grid::new("adv").num_columns(2).spacing(vec2(12.0, 8.0)).show(ui, |ui| {
            let lab = |ui: &mut egui::Ui, t: &str| ui.label(RichText::new(t).size(12.5).color(DIM));
            lab(ui, "Steps");
            ui.add(
                egui::DragValue::new(&mut s.steps)
                    .range(0..=60_000)
                    .speed(25)
                    .custom_formatter(|v, _| {
                        if v == 0.0 {
                            format!("auto · {}", plan.steps)
                        } else {
                            format!("{v:.0}")
                        }
                    }),
            );
            ui.end_row();
            lab(ui, "U-Net LR");
            ui.add(
                egui::DragValue::new(&mut s.unet_lr)
                    .range(1e-6..=1e-3)
                    .speed(1e-6)
                    .custom_formatter(|v, _| format!("{v:.1e}")),
            );
            ui.end_row();
            lab(ui, "Text encoder LR");
            ui.add(
                egui::DragValue::new(&mut s.te_lr)
                    .range(0.0..=1e-4)
                    .speed(1e-6)
                    .custom_formatter(|v, _| {
                        if v == 0.0 {
                            "off (best for style)".into()
                        } else {
                            format!("{v:.1e}")
                        }
                    }),
            );
            ui.end_row();
            lab(ui, "Rank / alpha");
            ui.horizontal(|ui| {
                ui.add(egui::DragValue::new(&mut s.dim).range(4..=128));
                ui.add(egui::DragValue::new(&mut s.alpha).range(1..=128));
            });
            ui.end_row();
            lab(ui, "Conv rank / alpha");
            ui.horizontal(|ui| {
                ui.add(egui::DragValue::new(&mut s.conv_dim).range(1..=64));
                ui.add(egui::DragValue::new(&mut s.conv_alpha).range(1..=64));
            });
            ui.end_row();
            lab(ui, "Batch");
            ui.add(egui::DragValue::new(&mut s.batch).range(0..=8).custom_formatter(|v, _| {
                if v == 0.0 {
                    format!("auto · {}×{}", plan.batch, plan.accum)
                } else {
                    format!("{v:.0}")
                }
            }));
            ui.end_row();
            lab(ui, "Checkpoints");
            ui.add(egui::DragValue::new(&mut s.checkpoints).range(1..=20));
            ui.end_row();
            lab(ui, "Tag threshold");
            ui.add(
                egui::DragValue::new(&mut s.tag_general)
                    .range(0.2..=0.8)
                    .speed(0.01)
                    .fixed_decimals(2),
            );
            ui.end_row();
            lab(ui, "Character threshold");
            ui.add(
                egui::DragValue::new(&mut s.tag_character)
                    .range(0.3..=0.99)
                    .speed(0.01)
                    .fixed_decimals(2),
            );
            ui.end_row();
        });
        ui.checkbox(&mut s.skip_comics, "Hold back comic / 4koma pages");
        ui.checkbox(&mut s.skip_empty, "Hold back images with no people (link placeholders, logos)");
        ui.checkbox(&mut s.flip, "Mirror images (only if the art has no text)");
        ui.checkbox(
            &mut s.adam8,
            "8-bit optimizer (lower precision; never used unless ticked)",
        );
        if ui
            .add(egui::Button::new(RichText::new("Reset to recommended").size(12.0).color(DIM)).frame(false))
            .clicked()
        {
            *s = d;
        }
    }

    fn status_ui(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        // Stage rail.
        ui.horizontal(|ui| {
            for s in Stage::ALL {
                let (st, _) = self.stages.get(&stage_key(s)).cloned().unwrap_or((St::Pending, String::new()));
                let (r, _) = ui.allocate_exact_size(vec2(8.0, 14.0), Sense::hover());
                let c = r.center();
                match st {
                    St::Pending => {
                        ui.painter().circle_stroke(c, 3.0, Stroke::new(1.0, FAINT.gamma_multiply(2.0)));
                    }
                    St::Active => {
                        let t = ui.input(|i| i.time) as f32;
                        let a = 0.55 + 0.45 * (t * 4.0).sin();
                        ui.painter().circle_filled(c, 3.5, Color32::WHITE.gamma_multiply(a));
                        ui.ctx().request_repaint_after(Duration::from_millis(60));
                    }
                    St::Done => {
                        ui.painter().circle_filled(c, 3.0, DIM);
                    }
                    St::Failed => {
                        ui.painter().circle_filled(c, 3.5, RED);
                    }
                }
                ui.label(RichText::new(s.label()).size(12.5).color(if st == St::Active { TEXT } else { DIM }));
                ui.add_space(8.0);
            }
        });
        // Stage details.
        for s in Stage::ALL {
            if let Some((St::Done, t)) = self.stages.get(&stage_key(s))
                && !t.is_empty()
            {
                ui.label(RichText::new(format!("{} · {t}", s.label())).size(11.5).color(DIM));
            }
        }

        if self.running() {
            ui.add_space(8.0);
            let (f, t) = self.progress.clone();
            bar(ui, f);
            if let Some((step, total, rate, eta)) = self.step.clone().filter(|_| t.is_empty()) {
                let loss = self.losses.last().map(|l| format!(" · loss {:.4}", l.1)).unwrap_or_default();
                ui.label(RichText::new(format!("step {step} / {total} · {rate} · {eta} left{loss}")).size(12.5));
            } else if !t.is_empty() {
                ui.label(RichText::new(t).size(12.5));
            }
            if let Some(s) = self.started {
                ui.label(RichText::new(format!("running {}", fmt_dur(s.elapsed()))).size(11.0).color(DIM));
            }
        }
        if let Some(at) = self.shutdown_at {
            let left = at.saturating_duration_since(Instant::now()).as_secs();
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new(format!("Shutting down in {left}s"))
                        .size(13.0)
                        .color(Color32::from_rgb(255, 190, 90)),
                );
                if ui.button("Cancel shutdown").clicked() {
                    let _ = crate::proc::command(Path::new("shutdown")).arg("/a").spawn();
                    self.shutdown_at = None;
                }
            });
            ctx.request_repaint_after(Duration::from_millis(500));
        }
        if let Some(w) = &self.warning {
            ui.add_space(4.0);
            ui.label(RichText::new(w).size(12.0).color(Color32::from_rgb(255, 190, 90)));
        }
        if let Some(r) = &self.result {
            ui.add_space(6.0);
            match r {
                Ok(m) => ui.label(RichText::new(format!("Done. {m}")).size(13.0)),
                Err(e) => ui.label(RichText::new(e).size(12.5).color(RED)),
            };
        }

        if self.losses.len() > 3 {
            ui.add_space(8.0);
            loss_chart(ui, &self.losses);
        }

        ui.add_space(10.0);
        ui.horizontal(|ui| {
            ui.label(RichText::new("CHECKPOINTS").size(10.5).color(DIM).extra_letter_spacing(1.6));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let log_label = if self.show_log { "hide log" } else { "log" };
                if ui
                    .add(egui::Button::new(RichText::new(log_label).size(11.5).color(DIM)).frame(false))
                    .clicked()
                {
                    self.show_log = !self.show_log;
                }
                if let Some(run) = self.run_dir.clone()
                    && ui
                        .add(egui::Button::new(RichText::new("open folder").size(11.5).color(DIM)).frame(false))
                        .clicked()
                {
                    let _ = std::process::Command::new("explorer").arg(&run).spawn();
                }
            });
        });
        ui.painter().line_segment(
            [
                pos2(ui.min_rect().min.x, ui.cursor().min.y),
                pos2(ui.max_rect().max.x, ui.cursor().min.y),
            ],
            Stroke::new(1.0, LINE),
        );
        ui.add_space(6.0);

        if self.show_log {
            egui::ScrollArea::vertical()
                .id_salt("log")
                .max_height(180.0)
                .stick_to_bottom(true)
                .auto_shrink([false, true])
                .show(ui, |ui| {
                    for l in &self.log {
                        ui.label(RichText::new(l).monospace().size(10.5).color(DIM));
                    }
                });
            ui.add_space(6.0);
        }

        let row_h = 150.0;
        let name = paths::slug(&self.form.name);
        egui::ScrollArea::vertical().id_salt("cks").auto_shrink(false).show(ui, |ui| {
            if self.cks.is_empty() && self.baseline.is_empty() {
                ui.add_space(30.0);
                ui.label(
                    RichText::new(
                        "Previews of each checkpoint appear here while it trains, next to the base model's output (step 0).\nPick the one that looks most like the artist and install it.",
                    )
                    .size(12.5)
                    .color(DIM),
                );
                return;
            }
            let baseline = self.baseline.clone();
            if !baseline.is_empty() {
                ui.label(RichText::new("before training").size(12.0).color(DIM));
                ui.horizontal(|ui| {
                    for p in &baseline {
                        if let Some(r) = self.thumb(ui, p, row_h)
                            && r.clicked()
                        {
                            self.open_big(p, ctx);
                        }
                    }
                });
                ui.add_space(10.0);
            }
            let cks: Vec<(PathBuf, u32, Vec<PathBuf>)> = self.cks.iter().rev().map(|c| (c.path.clone(), c.step, c.samples.clone())).collect();
            for (path, step, samples) in cks {
                ui.horizontal(|ui| {
                    let title = if step == u32::MAX { "final".to_string() } else { format!("step {step}") };
                    ui.label(RichText::new(title).size(12.5));
                    if ui.add(egui::Button::new(RichText::new("install").size(11.5)).small()).clicked() {
                        match pipeline::install(&path, &name) {
                            Ok(Some(p)) => self.toast = Some((format!("Installed as {}", p.file_name().unwrap().to_string_lossy()), Instant::now())),
                            Ok(None) => self.toast = Some(("Stability Matrix not found; use open folder".into(), Instant::now())),
                            Err(e) => self.toast = Some((format!("Install failed: {e}"), Instant::now())),
                        }
                    }
                });
                ui.horizontal(|ui| {
                    for p in &samples {
                        if let Some(r) = self.thumb(ui, p, row_h)
                            && r.clicked()
                        {
                            self.open_big(p, ctx);
                        }
                    }
                    if samples.is_empty() {
                        ui.label(RichText::new("no previews").size(11.5).color(FAINT.gamma_multiply(2.0)));
                    }
                });
                ui.add_space(10.0);
            }
        });

        if let Some((t, at)) = &self.toast {
            if at.elapsed() < Duration::from_secs(4) {
                let r = ctx.content_rect();
                egui::Area::new(egui::Id::unique("toast"))
                    .fixed_pos(pos2(r.center().x - 160.0, r.max.y - 60.0))
                    .show(ctx, |ui| {
                        egui::Frame::new()
                            .fill(Color32::from_gray(20))
                            .corner_radius(4)
                            .inner_margin(10.0)
                            .show(ui, |ui| {
                                ui.set_width(320.0);
                                ui.label(RichText::new(t).size(12.5));
                            });
                    });
                ctx.request_repaint_after(Duration::from_millis(300));
            } else {
                self.toast = None;
            }
        }
    }

    fn open_big(&mut self, p: &Path, ctx: &egui::Context) {
        self.big = Some(p.to_path_buf());
        self.big_tex = None;
        self.load_image(p, 2048, ctx);
    }

    fn lightbox(&mut self, ctx: &egui::Context) {
        let Some(p) = self.big.clone() else { return };
        let screen = ctx.content_rect();
        let mut close = ctx.input(|i| i.key_pressed(egui::Key::Escape));
        egui::Area::new(egui::Id::unique("lightbox"))
            .fixed_pos(screen.min)
            .order(egui::Order::Foreground)
            .show(ctx, |ui| {
                let (r, resp) = ui.allocate_exact_size(screen.size(), Sense::click());
                ui.painter().rect_filled(r, 0.0, Color32::from_black_alpha(245));
                if resp.clicked() {
                    close = true;
                }
                if let Some((bp, t)) = &self.big_tex
                    && *bp == p
                {
                    let avail = r.shrink(30.0);
                    let s = (avail.width() / t.size[0] as f32).min(avail.height() / t.size[1] as f32);
                    let size = vec2(t.size[0] as f32 * s, t.size[1] as f32 * s);
                    let img_rect = egui::Rect::from_center_size(avail.center(), size);
                    ui.put(img_rect, egui::Image::new(&t.tex).fit_to_exact_size(size));
                } else {
                    ui.painter().text(
                        r.center(),
                        egui::Align2::CENTER_CENTER,
                        "loading…",
                        egui::FontId::proportional(13.0),
                        DIM,
                    );
                }
            });
        if close {
            self.big = None;
            self.big_tex = None;
        }
    }
}

/// Dims the window and shows `text` while files are dragged over it.
fn drop_overlay(ctx: &egui::Context, text: &str) {
    if ctx.input(|i| i.raw.hovered_files.is_empty()) {
        return;
    }
    let r = ctx.content_rect();
    egui::Area::new(egui::Id::unique("drop"))
        .fixed_pos(r.min)
        .order(egui::Order::Foreground)
        .show(ctx, |ui| {
            let (rect, _) = ui.allocate_exact_size(r.size(), Sense::hover());
            ui.painter().rect_filled(rect, 0.0, Color32::from_black_alpha(225));
            ui.painter().rect_stroke(
                rect.shrink(14.0),
                8.0,
                Stroke::new(1.5, Color32::from_gray(120)),
                egui::StrokeKind::Inside,
            );
            ui.painter().text(
                rect.center(),
                egui::Align2::CENTER_CENTER,
                text,
                egui::FontId::proportional(18.0),
                Color32::WHITE,
            );
        });
}

/// Paths dropped onto the window this frame.
fn dropped(ctx: &egui::Context) -> Vec<PathBuf> {
    ctx.input(|i| {
        i.raw
            .dropped_files
            .iter()
            .map(|f| f.path().to_path_buf())
            .filter(|p| !p.as_os_str().is_empty())
            .collect()
    })
}

/// Artist name from a download folder name: `[artistname] - Artistname [patreon] 12345678` -> `artistname`.
fn guess_trigger(folder: &str) -> String {
    let mut plain = String::new();
    let mut depth = 0;
    for c in folder.chars() {
        match c {
            '[' | '(' => depth += 1,
            ']' | ')' => depth = (depth - 1).max(0),
            _ if depth == 0 => plain.push(c),
            _ => {}
        }
    }
    let words: Vec<&str> = plain
        .split(|c: char| c.is_whitespace() || c == '_' || c == '-')
        .filter(|w| !w.is_empty() && !w.chars().all(|c| c.is_ascii_digit()))
        .collect();
    if words.is_empty() {
        // Everything was bracketed: fall back to the first bracket's content.
        folder
            .trim_start_matches(['[', '('])
            .split([']', ')'])
            .next()
            .unwrap_or(folder)
            .trim()
            .to_string()
    } else {
        words.join(" ")
    }
}

fn fmt_dur(d: Duration) -> String {
    let s = d.as_secs();
    if s >= 3600 {
        format!("{}h {:02}m", s / 3600, (s / 60) % 60)
    } else {
        format!("{}m {:02}s", s / 60, s % 60)
    }
}

fn bar(ui: &mut egui::Ui, f: f32) {
    let (r, _) = ui.allocate_exact_size(vec2(ui.available_width(), 4.0), Sense::hover());
    ui.painter().rect_filled(r, 2.0, Color32::from_gray(26));
    let mut fill = r;
    fill.set_width(r.width() * f.clamp(0.0, 1.0));
    ui.painter().rect_filled(fill, 2.0, Color32::from_gray(235));
}

fn loss_chart(ui: &mut egui::Ui, pts: &[(u32, f32)]) {
    let (r, _) = ui.allocate_exact_size(vec2(ui.available_width(), 70.0), Sense::hover());
    let p = ui.painter_at(r);
    p.rect_filled(r, 3.0, Color32::from_gray(8));
    // avr_loss is already a running mean; trim outliers so the curve is readable.
    let mut sorted: Vec<f32> = pts.iter().map(|x| x.1).collect();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let lo = sorted[sorted.len() / 50];
    let hi = sorted[sorted.len() - 1 - sorted.len() / 50].max(lo + 1e-4);
    let max_step = pts.last().unwrap().0.max(1) as f32;
    let min_step = pts[0].0 as f32;
    let span = (max_step - min_step).max(1.0);
    let pts: Vec<_> = pts
        .iter()
        .map(|(s, l)| {
            let x = r.min.x + 6.0 + (r.width() - 12.0) * ((*s as f32 - min_step) / span);
            let y = r.max.y - 8.0 - (r.height() - 16.0) * ((l.clamp(lo, hi) - lo) / (hi - lo));
            pos2(x, y)
        })
        .collect();
    p.add(egui::Shape::line(pts, Stroke::new(1.3, Color32::from_gray(200))));
    p.text(
        r.min + vec2(8.0, 6.0),
        egui::Align2::LEFT_TOP,
        "loss",
        egui::FontId::proportional(10.5),
        DIM,
    );
}

fn heading(ui: &mut egui::Ui, text: &str) {
    ui.add_space(12.0);
    ui.label(RichText::new(text).size(10.5).color(DIM).extra_letter_spacing(1.6));
    ui.add_space(2.0);
}

fn style(ctx: &egui::Context) {
    let mut v = egui::Visuals::dark();
    v.panel_fill = BG;
    v.window_fill = Color32::from_gray(8);
    v.window_stroke = Stroke::new(1.0, FAINT);
    v.extreme_bg_color = Color32::from_gray(12);
    v.faint_bg_color = Color32::from_gray(8);
    v.override_text_color = Some(TEXT);
    v.selection.bg_fill = Color32::from_gray(70);
    v.selection.stroke = Stroke::new(1.0, Color32::WHITE);
    v.text_cursor.stroke = Stroke::new(1.5, Color32::WHITE);
    let r = CornerRadius::same(4);
    v.window_corner_radius = r;
    v.menu_corner_radius = r;
    for (w, fill, fg) in [
        (&mut v.widgets.noninteractive, BG, DIM),
        (&mut v.widgets.inactive, Color32::from_gray(20), TEXT),
        (&mut v.widgets.hovered, Color32::from_gray(36), Color32::WHITE),
        (&mut v.widgets.active, Color32::from_gray(56), Color32::WHITE),
        (&mut v.widgets.open, Color32::from_gray(20), TEXT),
    ] {
        w.bg_fill = fill;
        w.weak_bg_fill = fill;
        w.bg_stroke = Stroke::NONE;
        w.fg_stroke = Stroke::new(1.0, fg);
        w.corner_radius = r;
        w.expansion = 0.0;
    }
    v.widgets.noninteractive.bg_stroke = Stroke::new(1.0, FAINT);
    ctx.set_visuals(v);
    ctx.global_style_mut(|s| {
        s.spacing.item_spacing = vec2(8.0, 7.0);
        s.spacing.interact_size.y = 24.0;
        s.spacing.button_padding = vec2(10.0, 5.0);
        s.spacing.combo_height = 400.0;
    });
}

#[cfg(test)]
mod tests {
    #[test]
    fn trigger_from_folder() {
        assert_eq!(super::guess_trigger("[artistname] - artistname [patreon] 12345678"), "artistname");
        assert_eq!(super::guess_trigger("artistname [fanbox] 12345678"), "artistname");
        assert_eq!(super::guess_trigger("some_artist"), "some artist");
        assert_eq!(super::guess_trigger("[onlyname]"), "onlyname");
    }
}
