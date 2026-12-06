//! L04 pilot: discrete counterfactual credit on small feed-forward truth-table gates.
//! This is an independent experimental model, not an update to historical UnitModel.
//! No target information is present in the learner other than training labels.
use crate::{Error, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};

const INPUTS: usize = 8;
const WIDTH: usize = 4;
const MAX_GATES: usize = 29; // seven hidden layers of four gates plus the output
const MAX_WORK: u64 = 200_000;
const BATCH: usize = 16;
const MAX_ROUNDS: usize = 1024;

/// Separate random streams for splits, initialization, minibatches and search.
#[derive(Clone, Copy)]
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }
    fn pick(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
    fn shuffle<T>(&mut self, items: &mut [T]) {
        for i in (1..items.len()).rev() {
            items.swap(i, self.pick(i + 1));
        }
    }
}

/// Label generators, not supplied to the learning algorithm.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum Task {
    /// Eight-bit parity, not linearly separable.
    Parity,
    /// XOR of four distinct pairwise Boolean functions.
    Composed,
}
impl Task {
    /// Human-readable name.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Parity => "Parity (8 bits)",
            Self::Composed => "Composed Boolean function",
        }
    }
    fn label(self, x: u8) -> bool {
        match self {
            Self::Parity => x.count_ones() & 1 != 0,
            Self::Composed => {
                let a = |i: u32| x & (1u8 << i) != 0;
                (a(0) & a(1)) ^ (a(2) | a(3)) ^ (a(4) ^ a(5)) ^ !(a(6) ^ a(7))
            }
        }
    }
}

/// Training controls, sharing topology, initial parameters, split and budget.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum Method {
    /// Output truth table is trainable; all hidden tables remain frozen.
    Frozen,
    /// Random one-row parameter perturbations, accepted only on improvement.
    Random,
    /// Credit from single activation interventions.
    Counterfactual,
    /// Single interventions plus bounded joint hidden-gate interventions.
    Coordinated,
}
impl Method {
    /// All preregistered controls.
    pub const ALL: [Self; 4] = [
        Self::Frozen,
        Self::Random,
        Self::Counterfactual,
        Self::Coordinated,
    ];
    /// Label used in reports and the monitor.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Frozen => "Hidden frozen",
            Self::Random => "Random mutation",
            Self::Counterfactual => "Counterfactual",
            Self::Coordinated => "Coordinated",
        }
    }
}

/// Preregistered run configuration. Work is full-network forward equivalents.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct Config {
    /// Independent split and initialization seed.
    pub seed: u64,
    /// Depth including output layer (2, 4 or 8).
    pub depth: u8,
    /// Label generator.
    pub task: Task,
    /// Forward-pass cap for each arm, including validation and final scoring.
    pub max_work: u64,
}
impl Default for Config {
    fn default() -> Self {
        Self {
            seed: 11,
            depth: 2,
            task: Task::Parity,
            max_work: 60_000,
        }
    }
}
impl Config {
    fn validate(self) -> Result<()> {
        if ![2, 4, 8].contains(&self.depth) || !(512..=MAX_WORK).contains(&self.max_work) {
            return Err(Error::InvalidType);
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct Example {
    input: u8,
    target: bool,
}
fn split(seed: u64, task: Task) -> (Vec<Example>, Vec<Example>, Vec<Example>) {
    // Stratified and disjoint by exact input pattern, no copied examples.
    // Neither split nor parameter initialization depends on a method.
    let mut groups = [Vec::new(), Vec::new()];
    for input in 0..=u8::MAX {
        let target = task.label(input);
        groups[usize::from(target)].push(Example { input, target });
    }
    let mut rng = Rng(seed ^ 0x0d13_aa71_0271_8841);
    let (mut train, mut validation, mut test) = (Vec::new(), Vec::new(), Vec::new());
    for group in &mut groups {
        rng.shuffle(group);
        let half = group.len() / 2;
        let quarter = group.len() / 4;
        train.extend_from_slice(&group[..half]);
        validation.extend_from_slice(&group[half..half + quarter]);
        test.extend_from_slice(&group[half + quarter..]);
    }
    rng.shuffle(&mut train);
    rng.shuffle(&mut validation);
    rng.shuffle(&mut test);
    (train, validation, test)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct Gate {
    parents: [usize; 4],
    arity: u8,
    table: u16,
}
#[derive(Clone, Debug, Eq, PartialEq)]
struct Network {
    gates: Vec<Gate>,
}
#[derive(Clone, Copy)]
struct Trace {
    output: bool,
    rows: [u8; MAX_GATES],
    values: [bool; INPUTS + MAX_GATES],
}
impl Network {
    fn new(depth: u8, seed: u64) -> Self {
        let mut rng = Rng(seed ^ 0x19e4_d87a_3416_70af);
        let mut gates = Vec::new();
        for layer in 0..usize::from(depth - 1) {
            for k in 0..WIDTH {
                let parents = if layer == 0 {
                    [2 * k, 2 * k + 1, 0, 0]
                } else {
                    let base = INPUTS + (layer - 1) * WIDTH;
                    [base + k, base + (k + 1) % WIDTH, 0, 0]
                };
                gates.push(Gate {
                    parents,
                    arity: 2,
                    table: (rng.next() & 15) as u16,
                });
            }
        }
        let base = INPUTS + (usize::from(depth) - 2) * WIDTH;
        gates.push(Gate {
            parents: [base, base + 1, base + 2, base + 3],
            arity: 4,
            table: rng.next() as u16,
        });
        Self { gates }
    }
    fn forward(&self, x: u8, overrides: &[(usize, bool)]) -> Trace {
        let mut values = [false; INPUTS + MAX_GATES];
        let mut rows = [0; MAX_GATES];
        for (i, v) in values[..INPUTS].iter_mut().enumerate() {
            *v = x & (1u8 << i) != 0;
        }
        for (i, g) in self.gates.iter().enumerate() {
            let mut row = 0u8;
            for j in 0..usize::from(g.arity) {
                row |= u8::from(values[g.parents[j]]) << j;
            }
            rows[i] = row;
            let actual = g.table & (1u16 << row) != 0;
            values[INPUTS + i] = overrides
                .iter()
                .find(|(id, _)| *id == i)
                .map_or(actual, |(_, v)| *v);
        }
        Trace {
            output: values[INPUTS + self.gates.len() - 1],
            rows,
            values,
        }
    }
    fn changed(&self, changes: &[(usize, u8)]) -> Self {
        let mut next = self.clone();
        for &(gate, row) in changes {
            next.gates[gate].table ^= 1u16 << row;
        }
        next
    }
}

struct Meter<'a> {
    used: u64,
    cap: u64,
    stop: &'a AtomicBool,
}
impl Meter<'_> {
    fn check(&self) -> Result<()> {
        if self.stop.load(Ordering::Relaxed) {
            Err(Error::Cancelled)
        } else {
            Ok(())
        }
    }
    fn run(&mut self, model: &Network, x: u8, overrides: &[(usize, bool)]) -> Result<Trace> {
        self.check()?;
        if self.used >= self.cap {
            return Err(Error::Budget);
        }
        self.used += 1;
        Ok(model.forward(x, overrides))
    }
    fn score(&mut self, model: &Network, examples: &[Example]) -> Result<u32> {
        let mut correct = 0;
        for e in examples {
            correct += u32::from(self.run(model, e.input, &[])?.output == e.target);
        }
        Ok(correct)
    }
}

/// Measured validation checkpoint; no test-set feedback.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct Point {
    /// Completed training rounds.
    pub round: u32,
    /// Cumulative forward equivalents at this checkpoint.
    pub work: u64,
    /// Correct validation answers.
    pub correct: u32,
    /// Validation set size.
    pub total: u32,
}
/// A gate in the selected frozen model; bits are actual learned parameters.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct GateState {
    /// Zero-based gate identifier.
    pub id: usize,
    /// Layer number starting at one.
    pub layer: u8,
    /// Parent slots (0–7 inputs, 8+ gate outputs).
    pub parents: Vec<usize>,
    /// Initial Boolean truth table, least significant bit is input row zero.
    pub initial_table: u16,
    /// Selected truth table.
    pub selected_table: u16,
    /// Number of actually changed table rows in the selected model.
    pub changed_rows: u32,
}
/// Result for one training control, including negative outcomes.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct ArmResult {
    /// Algorithm.
    pub method: Method,
    /// Selected checkpoint, chosen on validation only.
    pub selected_round: u32,
    /// Total completed training rounds.
    pub rounds: u32,
    /// Initial validation correct.
    pub initial_validation: u32,
    /// Selected validation correct.
    pub validation_correct: u32,
    /// Training correct, measured after selection.
    pub train_correct: u32,
    /// Sealed test correct, measured once after selection.
    pub test_correct: u32,
    /// Train denominator.
    pub train_total: u32,
    /// Validation denominator.
    pub validation_total: u32,
    /// Sealed test denominator.
    pub test_total: u32,
    /// All counted full-network evaluations (training, validation, final).
    pub work: u64,
    /// Number of gates evaluated, not CPU instructions or time.
    pub gate_evaluations: u64,
    /// Accepted local mutations before checkpoint selection.
    pub accepted: u32,
    /// Accepted mutations involving two parameter rows.
    pub joint_accepted: u32,
    /// Parameter inspection for the selected checkpoint.
    pub gates: Vec<GateState>,
    /// Actual measured validation trajectory.
    pub curve: Vec<Point>,
}
/// One matched cohort member. It is not a general L04 validation.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct Report {
    /// Configuration shared by all arms.
    pub config: Config,
    /// Train-majority baseline, evaluated on the same sealed test set.
    pub majority_correct: u32,
    /// Denominator for the majority baseline.
    pub test_total: u32,
    /// Per-arm results.
    pub arms: Vec<ArmResult>,
}
/// Live measured progress, emitted at validation checkpoints and completion.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Progress {
    /// Currently evaluated control.
    pub method: Method,
    /// Actual checkpoint.
    pub point: Point,
}

type Change = (usize, u8);
fn best<K: Copy + Ord>(counts: &BTreeMap<K, u32>) -> Option<K> {
    // Stable tie-break: earlier (smaller) key wins.
    counts
        .iter()
        .max_by(|(ka, va), (kb, vb)| va.cmp(vb).then_with(|| kb.cmp(ka)))
        .map(|(k, _)| *k)
}
fn propose(
    model: &Network,
    batch: &[Example],
    traces: &[Trace],
    method: Method,
    meter: &mut Meter<'_>,
    rng: &mut Rng,
) -> Result<Vec<Vec<Change>>> {
    let last = model.gates.len() - 1;
    if matches!(method, Method::Frozen | Method::Random) {
        let gate = if method == Method::Frozen {
            last
        } else {
            rng.pick(model.gates.len())
        };
        // Sample an actually observed row, without inspecting target labels.
        return Ok(vec![vec![(
            gate,
            traces[rng.pick(traces.len())].rows[gate],
        )]]);
    }
    let mut singles = BTreeMap::<Change, u32>::new();
    let mut pairs = BTreeMap::<(Change, Change), u32>::new();
    for (e, t) in batch.iter().zip(traces) {
        if t.output == e.target {
            continue;
        }
        let start = rng.pick(model.gates.len());
        let mut hidden_credit = false;
        for offset in 0..model.gates.len().min(8) {
            let gate = (start + offset) % model.gates.len();
            let intervention = [(gate, !t.values[INPUTS + gate])];
            if meter.run(model, e.input, &intervention)?.output == e.target {
                *singles.entry((gate, t.rows[gate])).or_default() += 1;
                hidden_credit |= gate != last;
            }
        }
        if method == Method::Coordinated && !hidden_credit {
            // Joint credit is evaluated jointly, not obtained by summing single credits.
            for _ in 0..2 {
                let a = rng.pick(last);
                let b = (a + 1 + rng.pick(last - 1)) % last;
                let intervention = [(a, !t.values[INPUTS + a]), (b, !t.values[INPUTS + b])];
                if meter.run(model, e.input, &intervention)?.output == e.target {
                    let (p, q) = ((a, t.rows[a]), (b, t.rows[b]));
                    *pairs
                        .entry(if p < q { (p, q) } else { (q, p) })
                        .or_default() += 1;
                }
            }
        }
    }
    let mut choices = Vec::new();
    if let Some(s) = best(&singles) {
        choices.push(vec![s]);
    }
    if let Some((a, b)) = best(&pairs) {
        choices.push(vec![a, b]);
    }
    Ok(choices)
}

fn train_arm(
    config: Config,
    method: Method,
    initial: &Network,
    train: &[Example],
    validation: &[Example],
    test: &[Example],
    stop: &AtomicBool,
    progress: &mut impl FnMut(Progress),
) -> Result<ArmResult> {
    // Reserve final scoring; sealed test is never consulted while selecting a checkpoint.
    let reserved = (train.len() + test.len()) as u64;
    let mut meter = Meter {
        used: 0,
        cap: config.max_work.checked_sub(reserved).ok_or(Error::Budget)?,
        stop,
    };
    let mut model = initial.clone();
    let initial_validation = meter.score(&model, validation)?;
    let mut selected = model.clone();
    let mut selected_correct = initial_validation;
    let mut selected_round = 0;
    let mut accepted = 0;
    let mut joint_accepted = 0;
    let mut rounds = 0u32;
    let point = Point {
        round: 0,
        work: meter.used,
        correct: initial_validation,
        total: validation.len() as u32,
    };
    progress(Progress {
        method,
        point: point.clone(),
    });
    let mut curve = vec![point];
    let mut batches = Rng(config.seed ^ 0xbbc5_08de_64a2_03ed);
    let mut search = Rng(config.seed ^ 0x17fa_48d5_05ef_a663);
    for _ in 0..MAX_ROUNDS {
        meter.check()?;
        // Worst case for one atomic round. Do not start a round that cannot finish.
        // 16 baseline + 16*(8 singles+2 joint) + two 16-case trials + 64 validation.
        let cost = match method {
            Method::Frozen | Method::Random => 2 * BATCH,
            Method::Counterfactual => 10 * BATCH,
            Method::Coordinated => 13 * BATCH,
        } as u64
            + validation.len() as u64;
        if meter.cap - meter.used < cost {
            break;
        }
        let mut indices: Vec<_> = (0..train.len()).collect();
        batches.shuffle(&mut indices);
        let batch: Vec<_> = indices[..BATCH].iter().map(|&i| train[i]).collect();
        let traces = batch
            .iter()
            .map(|e| meter.run(&model, e.input, &[]))
            .collect::<Result<Vec<_>>>()?;
        let base = batch
            .iter()
            .zip(&traces)
            .filter(|(e, t)| e.target == t.output)
            .count() as u32;
        let choices = propose(&model, &batch, &traces, method, &mut meter, &mut search)?;
        let mut winner = None;
        let mut winning_score = base;
        for changes in choices {
            let candidate = model.changed(&changes);
            let score = meter.score(&candidate, &batch)?;
            if score > winning_score {
                winning_score = score;
                winner = Some((candidate, changes.len()));
            }
        }
        if let Some((candidate, n)) = winner {
            model = candidate;
            accepted += 1;
            joint_accepted += u32::from(n == 2);
        }
        rounds += 1;
        // Validation on every completed round; use only to select the frozen checkpoint.
        let score = meter.score(&model, validation)?;
        if score > selected_correct {
            selected_correct = score;
            selected = model.clone();
            selected_round = rounds;
        }
        let point = Point {
            round: rounds,
            work: meter.used,
            correct: score,
            total: validation.len() as u32,
        };
        // Retain every measured point; throttle live messages deterministically.
        if rounds % 8 == 0 {
            progress(Progress {
                method,
                point: point.clone(),
            });
        }
        curve.push(point);
    }
    meter.cap = config.max_work;
    let train_correct = meter.score(&selected, train)?;
    let test_correct = meter.score(&selected, test)?;
    let gates = selected
        .gates
        .iter()
        .zip(&initial.gates)
        .enumerate()
        .map(|(i, (g, old))| GateState {
            id: i,
            layer: if i + 1 == selected.gates.len() {
                config.depth
            } else {
                (i / WIDTH + 1) as u8
            },
            parents: g.parents[..usize::from(g.arity)].to_vec(),
            initial_table: old.table,
            selected_table: g.table,
            changed_rows: (g.table ^ old.table).count_ones(),
        })
        .collect();
    Ok(ArmResult {
        method,
        selected_round,
        rounds,
        initial_validation,
        validation_correct: selected_correct,
        train_correct,
        test_correct,
        train_total: train.len() as u32,
        validation_total: validation.len() as u32,
        test_total: test.len() as u32,
        work: meter.used,
        gate_evaluations: meter.used * initial.gates.len() as u64,
        accepted,
        joint_accepted,
        gates,
        curve,
    })
}

/// Run all paired controls. The GUI callback is a read-only observation.
/// No claim about deeper historical UnitModel credit is made by this pilot.
pub fn run(
    config: Config,
    stop: &AtomicBool,
    mut progress: impl FnMut(Progress),
    mut completed: impl FnMut(&ArmResult),
) -> Result<Report> {
    config.validate()?;
    let (train, validation, test) = split(config.seed, config.task);
    let initial = Network::new(config.depth, config.seed);
    let majority = train.iter().filter(|e| e.target).count() * 2 > train.len();
    let majority_correct = test.iter().filter(|e| e.target == majority).count() as u32;
    let mut arms = Vec::new();
    for method in Method::ALL {
        let arm = train_arm(
            config,
            method,
            &initial,
            &train,
            &validation,
            &test,
            stop,
            &mut progress,
        )?;
        completed(&arm);
        arms.push(arm);
    }
    Ok(Report {
        config,
        majority_correct,
        test_total: test.len() as u32,
        arms,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn splits_are_disjoint_and_balanced() {
        for task in [Task::Parity, Task::Composed] {
            let (a, b, c) = split(11, task);
            assert_eq!((a.len(), b.len(), c.len()), (128, 64, 64));
            let set: std::collections::BTreeSet<_> =
                a.iter().chain(&b).chain(&c).map(|e| e.input).collect();
            assert_eq!(set.len(), 256);
            for s in [&a, &b, &c] {
                assert_eq!(s.iter().filter(|e| e.target).count() * 2, s.len());
            }
        }
    }
    #[test]
    fn both_tasks_are_expressible_at_every_depth() {
        for task in [Task::Parity, Task::Composed] {
            for depth in [2, 4, 8] {
                let mut n = Network::new(depth, 11);
                let last = n.gates.len() - 1;
                for (i, g) in n.gates.iter_mut().enumerate() {
                    g.table = if i < WIDTH {
                        if task == Task::Parity {
                            0b0110
                        } else {
                            [0b1000, 0b1110, 0b0110, 0b1001][i]
                        }
                    } else if i == last {
                        (0u16..16).fold(0, |t, r| t | ((r.count_ones() as u16 & 1) << r))
                    } else {
                        0b1010
                    };
                }
                for x in 0..=u8::MAX {
                    assert_eq!(n.forward(x, &[]).output, task.label(x));
                }
            }
        }
    }
    #[test]
    fn overrides_do_not_modify_the_network() {
        let n = Network::new(4, 11);
        let trace = n.forward(12, &[]);
        let last = n.gates.len() - 1;
        assert_ne!(n.forward(12, &[(last, !trace.output)]).output, trace.output);
        assert_eq!(n.forward(12, &[]).output, trace.output);
    }
    #[test]
    fn paired_run_is_deterministic_and_bounded() {
        let stop = AtomicBool::new(false);
        let cfg = Config {
            max_work: 3000,
            ..Config::default()
        };
        let a = run(cfg, &stop, |_| {}, |_| {}).unwrap();
        let b = run(cfg, &stop, |_| {}, |_| {}).unwrap();
        assert_eq!(a, b);
        assert_eq!(a.arms.len(), 4);
        for arm in &a.arms {
            assert!(arm.work <= cfg.max_work);
            assert_eq!(arm.test_total, 64);
            assert_eq!(arm.gate_evaluations, arm.work * 5);
        }
        assert!(
            a.arms[0]
                .gates
                .iter()
                .filter(|g| g.layer < cfg.depth)
                .all(|g| g.changed_rows == 0)
        );
    }
    #[test]
    fn cancellation_and_bad_config_are_explicit() {
        let stop = AtomicBool::new(true);
        assert_eq!(
            run(Config::default(), &stop, |_| {}, |_| {}),
            Err(Error::Cancelled)
        );
        assert_eq!(
            run(
                Config {
                    depth: 9,
                    ..Config::default()
                },
                &stop,
                |_| {},
                |_| {}
            ),
            Err(Error::InvalidType)
        );
    }
}
