//! Additive desktop laboratory for real cognitive experiments and saved reports.
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, TryRecvError};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use crate::chart::{Chart, RefLine, Series, Unit};
use crate::theme::Theme;
use eframe::egui::{self, Align2, Color32, FontId, RichText, Sense, Stroke, Ui, pos2, vec2};
use tesseract_ludus::{credit, lab};

const MAX_REPORT_BYTES: u64 = 8 * 1024 * 1024;
static NEXT_FILE: AtomicU64 = AtomicU64::new(0);
const COLORS: [Color32; 4] = [
    Color32::from_rgb(128, 140, 159),
    Color32::from_rgb(215, 157, 72),
    Color32::from_rgb(36, 164, 151),
    Color32::from_rgb(129, 113, 219),
];

#[derive(Clone, Copy, PartialEq, Eq)]
enum Experiment {
    Credit,
    Algebra,
    Geometry,
}
impl Experiment {
    const ALL: [Self; 3] = [Self::Credit, Self::Algebra, Self::Geometry];
    const fn name(self) -> &'static str {
        match self {
            Self::Credit => "Neural credit",
            Self::Algebra => "Logos synthesis",
            Self::Geometry => "Sparse geometry",
        }
    }
    const fn description(self) -> &'static str {
        match self {
            Self::Credit => {
                "Compare four discrete learning rules on the same unseen patterns and computational budget."
            }
            Self::Algebra => {
                "Execute enumerated Logos procedures, check finite identities and inspect counterexamples."
            }
            Self::Geometry => {
                "Inspect actual D34 words, eight-dimensional coordinates and stable arena references."
            }
        }
    }
}
#[derive(Clone)]
enum Event {
    Credit(credit::Progress),
    Arm(credit::ArmResult),
    Algebra(usize, usize),
    Done(Result<lab::Report, String>),
}
struct Job {
    stop: Arc<AtomicBool>,
    receiver: Receiver<Event>,
}

/// Separate view state; no mutations of the historical MonitorApp.
pub struct CognitiveLab {
    directory: PathBuf,
    files: Vec<PathBuf>,
    experiment: Experiment,
    config: credit::Config,
    algebra_gates: u8,
    job: Option<Job>,
    report: Option<lab::Report>,
    report_path: Option<PathBuf>,
    message: Option<String>,
    progress: String,
    curves: [Vec<credit::Point>; 4],
    partial: Vec<credit::ArmResult>,
    selected_arm: usize,
    selected_candidate: usize,
    only_valid: bool,
    axes: [usize; 2],
}
impl Drop for CognitiveLab {
    fn drop(&mut self) {
        if let Some(job) = &self.job {
            job.stop.store(true, Ordering::Relaxed);
        }
    }
}

fn save_report(dir: &Path, report: &lab::Report) -> Result<PathBuf, String> {
    report.validate().map_err(|e| e.to_string())?;
    fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    let ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(|e| e.to_string())?
        .as_millis();
    let id = NEXT_FILE.fetch_add(1, Ordering::Relaxed);
    let stem = format!("lab-{ms}-{}-{id}", std::process::id());
    let dest = dir.join(format!("{stem}.json"));
    let tmp = dir.join(format!("{stem}.tmp"));
    let data = serde_json::to_vec_pretty(report).map_err(|e| e.to_string())?;
    if data.len() as u64 > MAX_REPORT_BYTES {
        return Err("report too large".into());
    }
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&tmp)
        .map_err(|e| e.to_string())?;
    let written = file.write_all(&data).and_then(|_| file.sync_all());
    drop(file);
    let result = written.and_then(|_| {
        // Never intentionally replace another report.
        if dest.exists() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::AlreadyExists,
                "report exists",
            ));
        }
        fs::rename(&tmp, &dest)
    });
    if let Err(e) = result {
        let _ = fs::remove_file(&tmp);
        return Err(e.to_string());
    }
    Ok(dest)
}
fn read_report(path: &Path) -> Result<lab::Report, String> {
    let mut bytes = Vec::new();
    File::open(path)
        .map_err(|e| e.to_string())?
        .take(MAX_REPORT_BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(|e| e.to_string())?;
    if bytes.len() as u64 > MAX_REPORT_BYTES {
        return Err("report too large".into());
    }
    let r: lab::Report = serde_json::from_slice(&bytes).map_err(|e| e.to_string())?;
    r.validate().map_err(|e| e.to_string())?;
    Ok(r)
}
fn arm_index(method: credit::Method) -> usize {
    match method {
        credit::Method::Frozen => 0,
        credit::Method::Random => 1,
        credit::Method::Counterfactual => 2,
        credit::Method::Coordinated => 3,
    }
}
fn fraction(n: u32, d: u32) -> f32 {
    if d == 0 { 0.0 } else { n as f32 / d as f32 }
}
fn short_name(method: credit::Method) -> &'static str {
    match method {
        credit::Method::Frozen => "Frozen",
        credit::Method::Random => "Random",
        credit::Method::Counterfactual => "CF",
        credit::Method::Coordinated => "Joint",
    }
}

impl CognitiveLab {
    /// Keep cognitive reports separate from historical run folders.
    pub fn new(runs_dir: PathBuf) -> Self {
        Self::from_directory(runs_dir.join("cognitive-lab"))
    }
    /// Open an explicit report directory (for example a validation cohort).
    pub fn from_directory(directory: PathBuf) -> Self {
        let mut s = Self {
            directory,
            files: Vec::new(),
            experiment: Experiment::Credit,
            config: credit::Config::default(),
            algebra_gates: 2,
            job: None,
            report: None,
            report_path: None,
            message: None,
            progress: String::new(),
            curves: std::array::from_fn(|_| Vec::new()),
            partial: Vec::new(),
            selected_arm: 2,
            selected_candidate: 0,
            only_valid: true,
            axes: [0, 1],
        };
        s.rescan();
        s
    }
    /// True while the worker is active (including cancellation in progress).
    pub fn is_running(&self) -> bool {
        self.job.is_some()
    }
    fn rescan(&mut self) {
        let mut files: Vec<_> = fs::read_dir(&self.directory)
            .into_iter()
            .flatten()
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|x| x == "json") && p.is_file())
            .collect();
        files.sort_by(|a, b| b.cmp(a));
        files.truncate(1000);
        self.files = files;
    }
    /// Start a real experiment on a worker; no rendering code is in the engine.
    pub fn start(&mut self, wake: impl Fn() + Send + 'static) {
        if self.is_running() {
            return;
        }
        let (sender, receiver) = mpsc::channel();
        let stop = Arc::new(AtomicBool::new(false));
        let thread_stop = stop.clone();
        let experiment = self.experiment;
        let cfg = self.config;
        let gates = self.algebra_gates;
        let spawn = std::thread::Builder::new()
            .name("tesseract-cognitive-lab".into())
            .spawn(move || {
                let clock = Instant::now();
                let data = match experiment {
                    Experiment::Credit => credit::run(
                        cfg,
                        &thread_stop,
                        |p| {
                            let _ = sender.send(Event::Credit(p));
                            wake();
                        },
                        |a| {
                            let _ = sender.send(Event::Arm(a.clone()));
                            wake();
                        },
                    )
                    .map(lab::Data::Credit),
                    Experiment::Algebra => lab::algebra(gates, &thread_stop, |n, total| {
                        let _ = sender.send(Event::Algebra(n, total));
                        wake();
                    })
                    .map(lab::Data::Algebra),
                    Experiment::Geometry => lab::geometry(&thread_stop).map(lab::Data::Geometry),
                };
                let result = data
                    .map(|data| {
                        lab::Report::new(
                            data,
                            clock.elapsed().as_millis().min(u128::from(u64::MAX)) as u64,
                        )
                    })
                    .map_err(|e| e.to_string());
                let _ = sender.send(Event::Done(result));
                wake();
            });
        match spawn {
            Ok(_) => {
                self.job = Some(Job { stop, receiver });
                self.report = None;
                self.report_path = None;
                self.message = None;
                self.progress = "Starting experiment".into();
                self.partial.clear();
                for c in &mut self.curves {
                    c.clear();
                }
            }
            Err(e) => self.message = Some(format!("Cannot start worker: {e}")),
        }
    }
    /// Stop request checked by every counted forward pass or Logos instruction.
    pub fn stop(&mut self) {
        if let Some(job) = &self.job {
            job.stop.store(true, Ordering::Relaxed);
            self.progress = "Stop requested".into();
        }
    }
    /// Drain observations and save complete results. Partial runs are not promoted.
    pub fn poll(&mut self) {
        let mut finished = None;
        if let Some(job) = &self.job {
            loop {
                match job.receiver.try_recv() {
                    Ok(Event::Credit(p)) => {
                        self.progress = format!(
                            "{} | round {} | {} / {} forwards",
                            p.method.name(),
                            p.point.round,
                            p.point.work,
                            self.config.max_work
                        );
                        self.curves[arm_index(p.method)].push(p.point);
                    }
                    Ok(Event::Arm(a)) => {
                        self.curves[arm_index(a.method)] = a.curve.clone();
                        self.partial.push(a);
                    }
                    Ok(Event::Algebra(n, total)) => {
                        self.progress = format!("Logos candidates {n} / {total}")
                    }
                    Ok(Event::Done(result)) => {
                        finished = Some(result);
                        break;
                    }
                    Err(TryRecvError::Empty) => break,
                    Err(TryRecvError::Disconnected) => {
                        finished = Some(Err("Worker ended without a complete report".into()));
                        break;
                    }
                }
            }
        }
        if let Some(result) = finished {
            self.job = None;
            match result {
                Ok(report) => {
                    match save_report(&self.directory, &report) {
                        Ok(path) => {
                            self.report_path = Some(path);
                            self.message = Some(
                                "Report saved. Candidate result, not a promoted algorithm.".into(),
                            );
                        }
                        Err(e) => {
                            self.message = Some(format!("Report is in memory; save failed: {e}"))
                        }
                    }
                    self.report = Some(report);
                    self.progress = "Completed".into();
                    self.rescan();
                }
                Err(e) => {
                    self.message = Some(format!("Experiment not completed: {e}"));
                    self.progress = "Incomplete â€” no complete report saved".into();
                }
            }
        }
    }
    /// Load a persisted candidate report without changing any engine state.
    pub fn open(&mut self, path: &Path) {
        if self.is_running() {
            return;
        }
        match read_report(path) {
            Ok(report) => {
                self.experiment = match &report.data {
                    lab::Data::Credit(r) => {
                        self.config = r.config;
                        Experiment::Credit
                    }
                    lab::Data::Algebra(r) => {
                        self.algebra_gates = r.gates;
                        Experiment::Algebra
                    }
                    lab::Data::Geometry(_) => Experiment::Geometry,
                };
                self.selected_candidate = 0;
                self.report = Some(report);
                self.report_path = Some(path.to_path_buf());
                self.message = Some("Saved report (replay, not live).".into());
                self.progress.clear();
                self.partial.clear();
                for c in &mut self.curves {
                    c.clear();
                }
            }
            Err(e) => self.message = Some(format!("Cannot open report: {e}")),
        }
    }
    /// Draw the cognitive laboratory, preserving the existing monitor as another mode.
    pub fn ui(&mut self, ui: &mut Ui) {
        self.poll();
        let theme = Theme::of(ui.visuals().dark_mode);
        egui::Panel::left("cognitive-navigation")
            .default_size(286.0)
            .min_size(240.0)
            .show(ui, |ui| self.sidebar(ui));
        egui::CentralPanel::default_margins().show(ui,|ui|{
            egui::ScrollArea::vertical().id_salt("cognitive-results").auto_shrink([false,false]).show(ui,|ui|{
                ui.label(RichText::new("TESSERACT / COGNITIVE LAB").small().strong().color(theme.text_secondary));
                ui.heading(self.experiment.name());ui.label(self.experiment.description());ui.add_space(12.0);
                if self.is_running(){ui.horizontal(|ui|{ui.spinner();ui.label(&self.progress);});}
                else if !self.progress.is_empty(){ui.label(&self.progress);}
                if let Some(message)=&self.message{ui.label(message);}
                ui.separator();ui.add_space(8.0);
                // Report is immutable while drawing. Only selection state changes.
                if let Some(report)=self.report.as_ref(){
                    ui.label(RichText::new(format!("Measured elapsed: {} ms | {}",report.elapsed_ms,report.implementation)).small().color(theme.text_secondary));
                    match &report.data {
                        lab::Data::Credit(r)=>credit_view(ui,&theme,r,&mut self.selected_arm),
                        lab::Data::Algebra(r)=>algebra_view(ui,r,&mut self.selected_candidate,&mut self.only_valid),
                        lab::Data::Geometry(r)=>geometry_view(ui,&theme,r,&mut self.axes),
                    }
                } else if self.experiment==Experiment::Credit && (self.is_running()||!self.partial.is_empty()) {
                    curve_view(ui,&theme,&self.curves,self.config.max_work);
                    ui.label("Completed controls (partial experiment; no scientific verdict):");
                    scores(ui,&self.partial);
                } else {ui.label("No measured report yet. Start an experiment or open a saved report.");}
                ui.add_space(16.0);ui.separator();
                ui.label(RichText::new("Research status").strong());
                ui.label("These are bounded experimental controls. Autonomous goals, GEN effects, learned dimension fusion/splitting, Somnium, and complete mind checkpoints are not implemented by this tranche.");
            });
        });
    }
    fn sidebar(&mut self, ui: &mut Ui) {
        ui.add_space(6.0);
        ui.heading("Experiments");
        ui.label("Candidate â€¢ Tranche 02");
        ui.separator();
        let running = self.is_running();
        ui.add_enabled_ui(!running, |ui| {
            for exp in Experiment::ALL {
                if ui
                    .selectable_label(self.experiment == exp, exp.name())
                    .clicked()
                    && self.experiment != exp
                {
                    self.experiment = exp;
                    self.report = None;
                    self.report_path = None;
                    self.partial.clear();
                    self.message = None;
                    self.progress.clear();
                    for c in &mut self.curves {
                        c.clear();
                    }
                }
            }
            ui.add_space(8.0);
            match self.experiment {
                Experiment::Credit => {
                    ui.label("Task");
                    egui::ComboBox::from_id_salt("credit-task")
                        .selected_text(self.config.task.name())
                        .show_ui(ui, |ui| {
                            for task in [credit::Task::Parity, credit::Task::Composed] {
                                ui.selectable_value(&mut self.config.task, task, task.name());
                            }
                        });
                    ui.label("Network depth (including output)");
                    ui.horizontal(|ui| {
                        for d in [2, 4, 8] {
                            ui.selectable_value(&mut self.config.depth, d, d.to_string());
                        }
                    });
                    ui.label("Seed");
                    ui.add(egui::DragValue::new(&mut self.config.seed));
                    ui.label("Forward-pass cap per control");
                    ui.add(
                        egui::DragValue::new(&mut self.config.max_work)
                            .range(512..=200_000)
                            .speed(512),
                    );
                    ui.label("Train 128 â€¢ Validation 64 â€¢ Test 64");
                }
                Experiment::Algebra => {
                    ui.label("Expression depth (gates)");
                    ui.horizontal(|ui| {
                        for n in [2, 3] {
                            ui.selectable_value(&mut self.algebra_gates, n, n.to_string());
                        }
                    });
                    ui.label("Width 4 â€¢ 256 binary / 6561 ternary pairs");
                }
                Experiment::Geometry => {
                    ui.label("Rank 8 â€¢ sparse arena â€¢ D34 word inspection");
                }
            }
        });
        ui.add_space(8.0);
        ui.horizontal(|ui| {
            if ui
                .add_enabled(!running, egui::Button::new("Start experiment"))
                .clicked()
            {
                let ctx = ui.ctx().clone();
                self.start(move || ctx.request_repaint());
            }
            if ui.add_enabled(running, egui::Button::new("Stop")).clicked() {
                self.stop();
            }
        });
        ui.separator();
        ui.horizontal(|ui| {
            ui.label(RichText::new("Saved reports").strong());
            if ui
                .add_enabled(!running, egui::Button::new("Refresh"))
                .clicked()
            {
                self.rescan();
            }
        });
        let mut open = None;
        egui::ScrollArea::vertical()
            .id_salt("cognitive-history")
            .max_height(380.0)
            .show(ui, |ui| {
                if self.files.is_empty() {
                    ui.label("None yet.");
                }
                for path in &self.files {
                    let selected = self.report_path.as_ref() == Some(path);
                    let name = path
                        .file_stem()
                        .map(|n| n.to_string_lossy())
                        .unwrap_or_default();
                    if ui
                        .add_enabled_ui(!running, |ui| ui.selectable_label(selected, name.as_ref()))
                        .inner
                        .clicked()
                    {
                        open = Some(path.clone());
                    }
                }
            });
        if let Some(path) = open {
            self.open(&path);
        }
        ui.label(RichText::new(format!("Report folder: {}", self.directory.display())).small());
    }
}

fn curve_view(ui: &mut Ui, theme: &Theme, curves: &[Vec<credit::Point>; 4], cap: u64) {
    let series = credit::Method::ALL
        .iter()
        .enumerate()
        .filter(|(i, _)| !curves[*i].is_empty())
        .map(|(i, m)| Series {
            name: short_name(*m).into(),
            color: COLORS[i],
            points: curves[i]
                .iter()
                .map(|p| [p.work as f64, f64::from(fraction(p.correct, p.total))])
                .collect(),
        })
        .collect();
    Chart {
        title: "Validation by compute".into(),
        x_label: "forward passes".into(),
        series,
        ref_lines: vec![RefLine {
            label: "chance".into(),
            y: 0.5,
        }],
        unit: Unit::Percent,
        x_max: Some(cap as f64),
        height: 245.0,
    }
    .show(ui, theme);
}
fn scores(ui: &mut Ui, arms: &[credit::ArmResult]) {
    egui::Grid::new("credit-scores")
        .striped(true)
        .min_col_width(65.0)
        .show(ui, |ui| {
            for h in [
                "Method",
                "Train",
                "Validation",
                "Sealed test",
                "Forwards",
                "Updates",
            ] {
                ui.label(RichText::new(h).strong());
            }
            ui.end_row();
            for a in arms {
                ui.label(RichText::new(a.method.name()).color(COLORS[arm_index(a.method)]));
                for (n, d) in [
                    (a.train_correct, a.train_total),
                    (a.validation_correct, a.validation_total),
                    (a.test_correct, a.test_total),
                ] {
                    ui.label(format!("{:.1}% ({n}/{d})", 100.0 * fraction(n, d)));
                }
                ui.label(a.work.to_string());
                ui.label(format!("{} / {} joint", a.accepted, a.joint_accepted));
                ui.end_row();
            }
        });
}
fn credit_view(ui: &mut Ui, theme: &Theme, r: &credit::Report, selected: &mut usize) {
    ui.horizontal_wrapped(|ui| {
        ui.label(RichText::new(r.config.task.name()).strong());
        ui.label(format!(
            "Depth {} | Seed {} | Cap {}",
            r.config.depth, r.config.seed, r.config.max_work
        ));
    });
    ui.label("Sealed test: score computed only after checkpoint selection. Forward-pass cap includes all measured training and scoring passes; CPU time is separate.");
    ui.add_space(6.0);
    for a in &r.arms {
        ui.horizontal(|ui| {
            ui.label(a.method.name());
            ui.add(
                egui::ProgressBar::new(fraction(a.test_correct, a.test_total))
                    .desired_width(260.0)
                    .text(format!(
                        "{}/{} â€” {:.1}%",
                        a.test_correct,
                        a.test_total,
                        100.0 * fraction(a.test_correct, a.test_total)
                    )),
            );
        });
    }
    ui.label(format!(
        "Train-majority control: {}/{} on the sealed test",
        r.majority_correct, r.test_total
    ));
    ui.add_space(8.0);
    scores(ui, &r.arms);
    ui.add_space(8.0);
    let curves = std::array::from_fn(|i| r.arms.get(i).map_or_else(Vec::new, |a| a.curve.clone()));
    curve_view(ui, theme, &curves, r.config.max_work);
    ui.add_space(8.0);
    ui.heading("Learned gate inspection");
    ui.horizontal_wrapped(|ui| {
        for (i, a) in r.arms.iter().enumerate() {
            ui.selectable_value(selected, i, a.method.name());
        }
    });
    if let Some(a) = r.arms.get(*selected) {
        let changed: u32 = a.gates.iter().map(|g| g.changed_rows).sum();
        ui.label(format!(
            "Selected round {} / {} | Changed truth-table rows {} | Gate evaluations {}",
            a.selected_round, a.rounds, changed, a.gate_evaluations
        ));
        egui::Grid::new("gate-state").striped(true).show(ui, |ui| {
            for h in [
                "Layer",
                "Gate",
                "Parent slots",
                "Initial",
                "Selected",
                "Changed rows",
            ] {
                ui.label(RichText::new(h).strong());
            }
            ui.end_row();
            for g in &a.gates {
                ui.label(g.layer.to_string());
                ui.label(g.id.to_string());
                ui.monospace(format!("{:?}", g.parents));
                ui.monospace(format!("0x{:04X}", g.initial_table));
                ui.monospace(format!("0x{:04X}", g.selected_table));
                ui.label(g.changed_rows.to_string());
                ui.end_row();
            }
        });
    }
    ui.label("L04 pilot only: this is a Boolean truth-table network, not the historical ternary stack. A full multi-seed scientific gate is still required.");
}
fn algebra_view(ui: &mut Ui, r: &lab::AlgebraReport, selected: &mut usize, only_valid: &mut bool) {
    let bin = r.candidates.iter().filter(|c| c.binary_valid).count();
    let tern = r.candidates.iter().filter(|c| c.ternary_valid).count();
    ui.heading(format!("{} procedures executed", r.candidates.len()));
    ui.label(format!(
        "Finite binary identities: {bin} | Ternary identities: {tern} | Interpreter fuel: {}",
        r.fuel
    ));
    ui.label("Goal: return X. Width 4; finite verification, not a universal proof. The expression grammar and goal are authored.");
    ui.checkbox(only_valid, "Show binary-valid candidates only");
    if *only_valid && !r.candidates.get(*selected).is_some_and(|c| c.binary_valid) {
        if let Some(i) = r.candidates.iter().position(|c| c.binary_valid) {
            *selected = i;
        }
    }
    egui::Grid::new("algebra-candidates")
        .striped(true)
        .show(ui, |ui| {
            for h in ["Procedure", "Binary", "Ternary"] {
                ui.label(RichText::new(h).strong());
            }
            ui.end_row();
            for (i, c) in r.candidates.iter().enumerate() {
                if *only_valid && !c.binary_valid {
                    continue;
                }
                if ui.selectable_label(*selected == i, &c.expression).clicked() {
                    *selected = i;
                }
                ui.label(if c.binary_valid {
                    "Verified finite"
                } else {
                    "Refuted"
                });
                ui.label(if c.ternary_valid {
                    "Verified finite"
                } else if c.ternary_cases == 0 {
                    "Not run"
                } else {
                    "Refuted"
                });
                ui.end_row();
            }
        });
    ui.separator();
    if let Some(c) = r.candidates.get(*selected) {
        ui.heading("Procedure evidence");
        ui.monospace(&c.expression);
        ui.label(format!("Binary pairs evaluated: {} / 256", c.binary_cases));
        if let Some(w) = &c.binary_witness {
            ui.monospace(w);
        }
        ui.label(format!(
            "Ternary pairs evaluated: {} / 6561",
            c.ternary_cases
        ));
        if let Some(w) = &c.ternary_witness {
            ui.monospace(w);
        }
        for (i, w) in c.words.iter().enumerate() {
            ui.monospace(format!("Word {i}: {}", hex(w)));
        }
        ui.label("D34 instruction words only; operand pool is external.");
    }
}
fn hex(bytes: &[u8]) -> String {
    bytes
        .iter()
        .map(|b| format!("{b:02X}"))
        .collect::<Vec<_>>()
        .join(" ")
}
fn geometry_view(ui: &mut Ui, theme: &Theme, r: &lab::GeometryReport, axes: &mut [usize; 2]) {
    ui.heading(format!("{} allocated nodes | Rank {}", r.allocated, r.rank));
    ui.label(format!(
        "Relocation preserves reference: {} | Collision refused: {}",
        r.relocation_ok, r.collision_refused
    ));
    ui.label("Actual sparse arena experiment; no dense 8^8 allocation.");
    ui.horizontal(|ui| {
        for (j, label) in ["Horizontal", "Vertical"].iter().enumerate() {
            ui.label(*label);
            egui::ComboBox::from_id_salt(("axis", j))
                .selected_text(format!("D{}", axes[j]))
                .show_ui(ui, |ui| {
                    for i in 0..8 {
                        ui.selectable_value(&mut axes[j], i, format!("D{i}"));
                    }
                });
        }
    });
    let (response, painter) = ui.allocate_painter(
        vec2(ui.available_width().clamp(240.0, 500.0), 260.0),
        Sense::hover(),
    );
    let plot = response.rect.shrink(30.0);
    painter.rect_filled(response.rect, 6.0, theme.surface);
    let screen = |x: u8, y: u8| {
        pos2(
            plot.left() + f32::from(x) / 7.0 * plot.width(),
            plot.bottom() - f32::from(y) / 7.0 * plot.height(),
        )
    };
    for i in 0..8u8 {
        let a = screen(i, 0);
        let b = screen(0, i);
        painter.line_segment([a, screen(i, 7)], Stroke::new(1.0, theme.grid));
        painter.line_segment([b, screen(7, i)], Stroke::new(1.0, theme.grid));
        painter.text(
            a + vec2(0.0, 8.0),
            Align2::CENTER_TOP,
            i.to_string(),
            FontId::proportional(10.0),
            theme.text_secondary,
        );
    }
    for n in &r.nodes {
        let old = screen(n.before[axes[0]], n.before[axes[1]]);
        let new = screen(n.after[axes[0]], n.after[axes[1]]);
        painter.line_segment([old, new], Stroke::new(1.5, COLORS[0]));
        painter.circle_filled(new, 5.0, COLORS[2]);
        painter.text(
            new + vec2(7.0, -7.0),
            Align2::LEFT_BOTTOM,
            format!("#{} r{}", n.id, n.recursion),
            FontId::proportional(11.0),
            theme.text,
        );
    }
    ui.label("Line: original to final coordinate. Dot: final coordinate. Projections may overlap.");
    egui::Grid::new("geometry-nodes")
        .striped(true)
        .show(ui, |ui| {
            for h in ["Node", "r", "Before (8D)", "After (8D)", "Children"] {
                ui.label(RichText::new(h).strong());
            }
            ui.end_row();
            for n in &r.nodes {
                ui.label(n.id.to_string());
                ui.label(n.recursion.to_string());
                ui.monospace(format!("{:?}", n.before));
                ui.monospace(format!("{:?}", n.after));
                ui.monospace(format!("{:?}", n.children));
                ui.end_row();
            }
        });
    for n in &r.nodes {
        if let Some(w) = n.word {
            ui.monospace(format!("Node {} D34: {}", n.id, hex(&w)));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn saved_report_roundtrip_and_headless_view() {
        let dir = tempfile::tempdir().unwrap();
        let mut app = CognitiveLab::new(dir.path().to_path_buf());
        let r = lab::Report::new(
            lab::Data::Geometry(lab::geometry(&AtomicBool::new(false)).unwrap()),
            0,
        );
        let path = save_report(&app.directory, &r).unwrap();
        assert_eq!(read_report(&path).unwrap(), r);
        app.open(&path);
        let ctx = egui::Context::default();
        let mut output = ctx.run_ui(
            egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    vec2(1360.0, 900.0),
                )),
                ..Default::default()
            },
            |ui| app.ui(ui),
        );
        output.textures_delta.clear();
        assert!(!output.shapes.is_empty());
    }
    #[test]
    fn worker_produces_and_saves_real_geometry() {
        let dir = tempfile::tempdir().unwrap();
        let mut app = CognitiveLab::new(dir.path().to_path_buf());
        app.experiment = Experiment::Geometry;
        app.start(|| {});
        let deadline = Instant::now() + std::time::Duration::from_secs(10);
        while app.is_running() {
            app.poll();
            assert!(Instant::now() < deadline);
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert!(app.report_path.is_some());
        assert!(app.report.is_some());
    }
}
