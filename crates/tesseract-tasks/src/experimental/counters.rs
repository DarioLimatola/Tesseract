//! T3: learn the polarity of a binary relay from its observed input and output.
//! A group routes eight lanes through a common link. One lane in each group is
//! never trained. New payloads test retrieval, and unseen lanes test transfer.
//! Counter policies see identical data, order, noise and epoch budgets.

use serde::Serialize;
use std::mem::{size_of, size_of_val};
use std::time::Instant;
use tesseract_core::counters::{Automaton, accumulate, grow};
use tesseract_core::entity::{BITS, Entity};
use tesseract_core::rng::Rng;

const GROUP: usize = 8;
const EPOCHS: usize = 16;
const NOISE_PER_MILLE: u32 = 100;

/// Counts of correct predictions and examples. Held-out lanes have no training observations.
#[derive(Clone, Debug, Default, Serialize, PartialEq, Eq)]
pub struct Score {
    /// Correct predictions on new payloads at previously observed lanes.
    pub seen_correct: usize,
    /// Number of examples at previously observed lanes.
    pub seen_total: usize,
    /// Correct predictions on lanes never observed in training.
    pub novel_correct: usize,
    /// Number of examples at novel lanes.
    pub novel_total: usize,
}

/// Disjoint categories of changes made during training.
#[derive(Clone, Debug, Default, Serialize, PartialEq, Eq)]
pub struct Changes {
    /// Writes that changed evidence, including first allocation.
    pub evidence_updates: usize,
    /// Changes to connection activation or polarity.
    pub plastic_link_changes: usize,
    /// Flips of exception bits in the local representation.
    pub representation_mutations: usize,
    /// Promotions of a counter to a wider physical storage type.
    pub width_promotions: usize,
    /// Structural changes. All variants use a fixed module topology.
    pub topology_changes: usize,
}

/// Results for one model on one task.
#[derive(Debug, Serialize)]
pub struct Trial {
    /// Shared or heterogeneous ground-truth polarity.
    pub task: &'static str,
    /// Counter representation and policy.
    pub model: &'static str,
    /// Validation scores after epochs 1, 2, 4, 8 and 16.
    pub validation_curve: Vec<(usize, Score)>,
    /// Untouched holdout, scored once after the final epoch.
    pub holdout: Score,
    /// Training changes.
    pub changes: Changes,
    /// Bytes in the concrete model plus owned heap capacity, including padding
    /// and container headers. Excludes allocator overhead, harness and process RSS.
    pub model_bytes: usize,
    /// Width of the global counter at the end, for global variants.
    pub global_width_bits: Option<u8>,
    /// Wall time of all update loops, in nanoseconds, excluding validation.
    pub train_ns: u64,
    /// Wall time of the final holdout prediction/scoring loop, in nanoseconds.
    pub holdout_ns: u64,
}

/// Results from a paired synthetic experiment for one seed.
#[derive(Debug, Serialize)]
pub struct CounterReport {
    /// Generator seed.
    pub seed: u64,
    /// Number of bit positions in a model.
    pub lanes: usize,
    /// Number of lanes sharing a link.
    pub lanes_per_link: usize,
    /// Number of complete training epochs.
    pub epochs: usize,
    /// Training observations per epoch, presented to every model.
    pub examples_per_epoch: usize,
    /// Probability of corrupting a training label in thousandths.
    pub noise_per_mille: u32,
    /// All paired runs on both polarity rules.
    pub trials: Vec<Trial>,
}

#[derive(Clone, Copy)]
struct Example {
    lane: usize,
    payload: u64,
    target: bool,
}

impl Example {
    fn input(self) -> bool {
        self.payload >> (self.lane % 64) & 1 != 0
    }

    fn inversion(self) -> bool {
        self.target ^ self.input()
    }
}

struct Data {
    train: Vec<Example>,
    validation: Vec<Example>,
    test: Vec<Example>,
}

// Multiplication by an odd number, rotation and xor are bijections on u64.
// Serial numbers are never reused across the three splits.
fn example(serial: usize, key: u64, lane: usize, inversion: bool) -> Example {
    let payload = (serial as u64 ^ key)
        .wrapping_mul(0x9e37_79b9_7f4a_7c15)
        .rotate_left(29);
    let mut sample = Example {
        lane,
        payload,
        target: false,
    };
    sample.target = sample.input() ^ inversion;
    sample
}

fn data(seed: u64, mixed: bool) -> Data {
    let rng = Rng::new(seed);
    let mut rules = rng.fork(1);
    let mut noise = rng.fork(2);
    let mut order = rng.fork(3);
    let key = rng.fork(4).next_u64();
    let mut groups: Vec<_> = (0..BITS / GROUP).map(|i| i % 2 == 0).collect();
    rules.shuffle(&mut groups);
    let mut polarity = vec![true; BITS];
    if mixed {
        for (lanes, group) in polarity.chunks_exact_mut(GROUP).zip(groups) {
            lanes.fill(group);
            lanes[rules.below(GROUP as u64) as usize] = !group;
        }
    }
    let mut serial = 0;
    let mut assemble = |lane, noisy| {
        let flip = noisy && noise.chance_per_mille(NOISE_PER_MILLE);
        let row = example(serial, key, lane, polarity[lane] ^ flip);
        serial += 1;
        row
    };
    let mut train = Vec::with_capacity(EPOCHS * (BITS - BITS / GROUP));
    for _ in 0..EPOCHS {
        let start = train.len();
        for lane in (0..BITS).filter(|i| i % GROUP != GROUP - 1) {
            train.push(assemble(lane, true));
        }
        order.shuffle(&mut train[start..]);
    }
    let validation = (0..BITS).map(|p| assemble(p, false)).collect();
    let test = (0..BITS).map(|p| assemble(p, false)).collect();
    Data {
        train,
        validation,
        test,
    }
}

trait Relay {
    fn inversion(&self, lane: usize) -> bool;
    fn train(&mut self, sample: Example, changes: &mut Changes);
    fn heap_bytes(&self) -> usize {
        0
    }
    fn width(&self) -> Option<u8> {
        None
    }
}

struct Frozen;
impl Relay for Frozen {
    fn inversion(&self, _: usize) -> bool {
        false
    }
    fn train(&mut self, _: Example, _: &mut Changes) {}
}

// Drive the historical i16 automaton with observed single-lane evidence.
// An inactive connection passes its bit through unchanged.
struct Dense {
    counters: Vec<i16>,
    sign: Entity,
    mask: Entity,
    protected: Entity,
}

impl Dense {
    fn new() -> Self {
        Self {
            counters: vec![0; BITS],
            sign: Entity::ZERO,
            mask: Entity::ZERO,
            protected: Entity::ZERO,
        }
    }
}

impl Relay for Dense {
    fn inversion(&self, lane: usize) -> bool {
        self.mask.get(lane) && self.sign.get(lane)
    }
    fn train(&mut self, s: Example, changes: &mut Changes) {
        const PARAMS: Automaton = Automaton {
            live_at: 2,
            dormant_below: 1,
            protect_at: 101,
            limit: 100,
            signed: true,
        };
        let touched = Entity::bit_mask(s.lane);
        let (plus, minus) = if s.inversion() {
            (&touched, &Entity::ZERO)
        } else {
            (&Entity::ZERO, &touched)
        };
        let old = self.counters[s.lane];
        accumulate(&mut self.counters, plus, minus, PARAMS.limit);
        changes.evidence_updates += usize::from(self.counters[s.lane] != old);
        let g = grow(
            &self.counters,
            &mut self.sign,
            &mut self.mask,
            &mut self.protected,
            &touched,
            &PARAMS,
        );
        changes.plastic_link_changes += g.changes() as usize;
    }
    fn heap_bytes(&self) -> usize {
        self.counters.capacity() * size_of::<i16>()
    }
}

// Actual allocations have the selected width. "Absent" and allocated zero are
// distinguishable. A saturating i64 also defines the terminal overflow policy.
enum Evidence {
    Absent,
    Narrow(Box<i16>),
    Medium(Box<i32>),
    Wide(Box<i64>),
}

impl Evidence {
    fn value(&self) -> i64 {
        match self {
            Self::Absent => 0,
            Self::Narrow(v) => i64::from(**v),
            Self::Medium(v) => i64::from(**v),
            Self::Wide(v) => **v,
        }
    }
    fn bits(&self) -> u8 {
        match self {
            Self::Absent => 0,
            Self::Narrow(_) => 16,
            Self::Medium(_) => 32,
            Self::Wide(_) => 64,
        }
    }
    fn add(&mut self, delta: i16, widen: bool) {
        match self {
            Self::Absent => *self = Self::Narrow(Box::new(delta)),
            Self::Narrow(v) => match v.checked_add(delta) {
                Some(next) => **v = next,
                None if widen => *self = Self::Medium(Box::new(i32::from(**v) + i32::from(delta))),
                None => **v = v.saturating_add(delta),
            },
            Self::Medium(v) => match v.checked_add(i32::from(delta)) {
                Some(next) => **v = next,
                None => *self = Self::Wide(Box::new(i64::from(**v) + i64::from(delta))),
            },
            Self::Wide(v) => **v = v.saturating_add(i64::from(delta)),
        }
    }
}

struct Global {
    evidence: Evidence,
    widen: bool,
}

impl Relay for Global {
    fn inversion(&self, _: usize) -> bool {
        self.evidence.value() > 0
    }
    fn train(&mut self, s: Example, changes: &mut Changes) {
        let old = self.evidence.value();
        let bits = self.evidence.bits();
        self.evidence
            .add(if s.inversion() { 1 } else { -1 }, self.widen);
        let next = self.evidence.value();
        changes.evidence_updates += usize::from(next != old);
        changes.plastic_link_changes += usize::from((next > 0) != (old > 0));
        changes.width_promotions += usize::from(bits > 0 && self.evidence.bits() > bits);
    }
    fn width(&self) -> Option<u8> {
        Some(self.evidence.bits())
    }
    fn heap_bytes(&self) -> usize {
        usize::from(self.evidence.bits()) / 8
    }
}

// The correction storage is allocated only by the variant that uses it.
// Sorted sparse entries hold absolute lane evidence that overrides the link
// once its magnitude reaches two. The sparse index is counted as model data.
enum Detail {
    None,
    Bits(Box<Entity>),
    Conflicts(Vec<(usize, i16)>),
}

struct Links {
    evidence: Vec<i16>,
    detail: Detail,
}

impl Links {
    fn new(detail: Detail) -> Self {
        Self {
            evidence: vec![0; BITS / GROUP],
            detail,
        }
    }
}

impl Relay for Links {
    fn inversion(&self, lane: usize) -> bool {
        let group = self.evidence[lane / GROUP] > 0;
        match &self.detail {
            Detail::None => group,
            Detail::Bits(bits) => group ^ bits.get(lane),
            Detail::Conflicts(v) => match v.binary_search_by_key(&lane, |e| e.0) {
                Ok(i) if v[i].1.unsigned_abs() >= 2 => v[i].1 > 0,
                _ => group,
            },
        }
    }
    fn train(&mut self, s: Example, changes: &mut Changes) {
        let target = s.inversion();
        let delta: i16 = if target { 1 } else { -1 };
        let evidence = &mut self.evidence[s.lane / GROUP];
        let old = *evidence;
        *evidence = evidence.saturating_add(delta);
        changes.evidence_updates += usize::from(*evidence != old);
        let group = *evidence > 0;
        changes.plastic_link_changes += usize::from((old > 0) != group);
        match &mut self.detail {
            Detail::None => {}
            Detail::Bits(bits) => {
                let correction = target ^ group;
                if bits.get(s.lane) != correction {
                    bits.set(s.lane, correction);
                    changes.representation_mutations += 1;
                }
            }
            Detail::Conflicts(v) => match v.binary_search_by_key(&s.lane, |e| e.0) {
                Ok(i) => {
                    let old = v[i].1;
                    let next = old.saturating_add(delta);
                    v[i].1 = next;
                    changes.evidence_updates += usize::from(next != old);
                    // Activating/deactivating an override, or changing its sign.
                    let route = |n: i16| if n.unsigned_abs() >= 2 { n.signum() } else { 0 };
                    changes.plastic_link_changes += usize::from(route(old) != route(next));
                }
                Err(i) if group != target && evidence.unsigned_abs() >= 3 => {
                    v.insert(i, (s.lane, delta));
                    changes.evidence_updates += 1;
                }
                Err(_) => {}
            },
        }
    }
    fn heap_bytes(&self) -> usize {
        self.evidence.capacity() * size_of::<i16>()
            + match &self.detail {
                Detail::None => 0,
                Detail::Bits(_) => size_of::<Entity>(),
                Detail::Conflicts(v) => v.capacity() * size_of::<(usize, i16)>(),
            }
    }
}

fn score(model: &impl Relay, data: &[Example]) -> Score {
    let mut score = Score::default();
    for s in data {
        let correct = usize::from((s.input() ^ model.inversion(s.lane)) == s.target);
        if s.lane % GROUP == GROUP - 1 {
            score.novel_total += 1;
            score.novel_correct += correct;
        } else {
            score.seen_total += 1;
            score.seen_correct += correct;
        }
    }
    score
}

fn trial(task: &'static str, name: &'static str, mut model: impl Relay, data: &Data) -> Trial {
    let mut changes = Changes::default();
    let mut validation_curve = Vec::new();
    let mut train_ns = 0;
    for (i, epoch) in data.train.chunks_exact(BITS - BITS / GROUP).enumerate() {
        let start = Instant::now();
        for sample in epoch {
            model.train(*sample, &mut changes);
        }
        train_ns += start.elapsed().as_nanos() as u64;
        let n = i + 1;
        if n.is_power_of_two() {
            validation_curve.push((n, score(&model, &data.validation)));
        }
    }
    let start = Instant::now();
    let holdout = score(&model, &data.test);
    let holdout_ns = start.elapsed().as_nanos() as u64;
    Trial {
        task,
        model: name,
        validation_curve,
        holdout,
        changes,
        train_ns,
        holdout_ns,
        model_bytes: size_of_val(&model) + model.heap_bytes(),
        global_width_bits: model.width(),
    }
}

/// Run every paired variant on fixed splits. Timing is observational. No test
/// label or validation score is passed to a model update.
pub fn run(seed: u64) -> CounterReport {
    let mut trials = Vec::new();
    for (task, mixed) in [
        ("shared_polarity", false),
        ("opposed_links_with_exceptions", true),
    ] {
        let data = data(seed, mixed);
        trials.push(trial(task, "frozen_identity", Frozen, &data));
        trials.push(trial(task, "historical_synaptic_i16", Dense::new(), &data));
        for (name, widen) in [
            ("global_saturating_i16", false),
            ("global_adaptive_i16_i32_i64", true),
        ] {
            trials.push(trial(
                task,
                name,
                Global {
                    evidence: Evidence::Absent,
                    widen,
                },
                &data,
            ));
        }
        for (name, detail) in [
            ("link_only", Detail::None),
            (
                "link_local_bit_mutation",
                Detail::Bits(Box::new(Entity::ZERO)),
            ),
            (
                "link_sparse_conflict_evidence",
                Detail::Conflicts(Vec::new()),
            ),
        ] {
            trials.push(trial(task, name, Links::new(detail), &data));
        }
    }
    CounterReport {
        seed,
        lanes: BITS,
        lanes_per_link: GROUP,
        epochs: EPOCHS,
        examples_per_epoch: BITS - BITS / GROUP,
        noise_per_mille: NOISE_PER_MILLE,
        trials,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn widening_preserves_sign_and_terminal_bounds() {
        let mut v = Evidence::Absent;
        assert_eq!((v.value(), v.bits()), (0, 0));
        v.add(1, true);
        v.add(-1, true);
        assert_eq!((v.value(), v.bits()), (0, 16));
        for delta in [-1i16, 1] {
            let bound = if delta < 0 { i16::MIN } else { i16::MAX };
            let mut v = Evidence::Narrow(Box::new(bound));
            v.add(delta, false);
            assert_eq!(v.value(), i64::from(bound));
            v.add(delta, true);
            assert_eq!(
                (v.value(), v.bits()),
                (i64::from(bound) + i64::from(delta), 32)
            );
            let bound = if delta < 0 { i32::MIN } else { i32::MAX };
            let mut v = Evidence::Medium(Box::new(bound));
            v.add(delta, true);
            assert_eq!(
                (v.value(), v.bits()),
                (i64::from(bound) + i64::from(delta), 64)
            );
        }
        let mut max = Evidence::Wide(Box::new(i64::MAX));
        max.add(1, true);
        assert_eq!(max.value(), i64::MAX);
        let mut min = Evidence::Wide(Box::new(i64::MIN));
        min.add(-1, true);
        assert_eq!(min.value(), i64::MIN);
    }

    #[test]
    fn conflicting_observations_can_change_one_lane_without_rewiring_its_group() {
        let mut links = Links::new(Detail::Conflicts(Vec::new()));
        let mut changes = Changes::default();
        for serial in 0..8 {
            links.train(example(serial, 0, 0, true), &mut changes);
        }
        assert!(links.inversion(0) && links.inversion(1));
        for serial in 8..10 {
            links.train(example(serial, 0, 1, false), &mut changes);
        }
        assert!(!links.inversion(1));
        assert!(links.inversion(0) && links.inversion(2));
        assert_eq!(changes.plastic_link_changes, 2);
        assert_eq!(changes.representation_mutations, 0);
        assert_eq!(changes.topology_changes, 0);
    }

    #[test]
    fn splits_are_disjoint_and_novel_lanes_receive_no_updates() {
        let data = data(7, true);
        let mut payloads = std::collections::HashSet::new();
        for s in data.train.iter().chain(&data.validation).chain(&data.test) {
            assert!(payloads.insert(s.payload));
        }
        assert!(data.train.iter().all(|s| s.lane % GROUP != GROUP - 1));
    }

    #[test]
    fn global_counter_cannot_recover_opposed_lane_polarities() {
        let result = run(7);
        let find = |task, model| {
            result
                .trials
                .iter()
                .find(|r| r.task == task && r.model == model)
                .unwrap()
        };
        let global = "global_adaptive_i16_i32_i64";
        let shared = find("shared_polarity", global);
        assert_eq!(shared.holdout.seen_correct, shared.holdout.seen_total);
        let mixed = "opposed_links_with_exceptions";
        let g = &find(mixed, global).holdout;
        assert_eq!((g.seen_correct + g.novel_correct) * 2, BITS);
        let dense = &find(mixed, "historical_synaptic_i16").holdout;
        assert!(dense.seen_correct * 100 >= dense.seen_total * 95);
        assert!(
            find(mixed, "link_local_bit_mutation")
                .changes
                .representation_mutations
                > 0
        );
        assert_eq!(find(mixed, "frozen_identity").changes, Changes::default());
    }
}
