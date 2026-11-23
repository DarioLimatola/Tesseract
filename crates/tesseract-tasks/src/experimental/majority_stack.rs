//! Two historical ternary units learn a composition of signed majorities.
//! The wiring exposes the division between content and context; the learner
//! sees only the final label. Both signs and the identity of two irrelevant
//! hidden inputs must be learned from data.

use serde::Serialize;
use tesseract_core::{Automaton, Entity, Rng, Unit, UnitParams};

const EPOCHS: usize = 12;
const FEATURES: usize = 9;
// 0..5: content; 5..7: context; 7..9: distractors.
const HIDDEN_LINK: usize = 9;
const PARAMS: UnitParams = UnitParams {
    automaton: Automaton {
        live_at: 2,
        dormant_below: 1,
        protect_at: 65,
        limit: 64,
        signed: true,
    },
    bias_step: 8,
    margin: 0,
};

struct Sample {
    x: Entity,
    label: bool,
}

fn data(seed: u64) -> [Vec<Sample>; 3] {
    let root = Rng::new(seed);
    let signs = root.fork(1).next_u64() as usize;
    let mut causal: Vec<_> = (0usize..128).collect();
    root.fork(2).shuffle(&mut causal);
    let mut splits = [Vec::new(), Vec::new(), Vec::new()];
    for (i, bits) in causal.into_iter().enumerate() {
        let signed = bits ^ signs;
        let hidden = (signed & 31).count_ones() >= 3;
        let label = ((signed >> 5) & 3).count_ones() + u32::from(hidden) >= 2;
        let split = if i < 64 {
            0
        } else if i < 96 {
            1
        } else {
            2
        };
        for distractors in 0..4 {
            let mut x = Entity::ZERO;
            x.0[0] = (bits | distractors << 7) as u64;
            splits[split].push(Sample { x, label });
        }
    }
    splits
}

fn unit(positions: &[usize]) -> Unit {
    let mut u = Unit::empty();
    u.allowed = Entity::ZERO;
    for &p in positions {
        u.allowed.set(p, true);
    }
    u
}

struct Stack {
    hidden: Unit,
    output: Unit,
    hidden_changes: u32,
    output_changes: u32,
}

impl Stack {
    fn new() -> Self {
        let hidden = unit(&[0, 1, 2, 3, 4, 7, 8]);
        let mut output = unit(&[5, 6, HIDDEN_LINK]);
        // A live wire makes the initial hidden bit observable downstream.
        output.mask.set(HIDDEN_LINK, true);
        output.sign.set(HIDDEN_LINK, true);
        output.live = 1;
        output.counters[HIDDEN_LINK] = PARAMS.automaton.live_at;
        Self {
            hidden,
            output,
            hidden_changes: 0,
            output_changes: 0,
        }
    }

    fn context(x: &Entity, hidden: bool) -> Entity {
        let mut state = *x;
        state.set(HIDDEN_LINK, hidden);
        state
    }

    fn predict(&self, x: &Entity) -> bool {
        self.output.output(&Self::context(x, self.hidden.output(x)))
    }

    fn learn(&mut self, sample: &Sample, credit: bool) {
        let h = self.hidden.output(&sample.x);
        let context = Self::context(&sample.x, h);
        let error = self.output.output(&context) != sample.label;
        if error && credit && self.output.sensitivity(&context).get(HIDDEN_LINK) {
            let update = self.hidden.learn(&sample.x, !h, &PARAMS);
            self.hidden_changes += update.growth.changes() + u32::from(update.bias_moved);
        }
        let update = self.output.learn(&context, sample.label, &PARAMS);
        self.output_changes += update.growth.changes() + u32::from(update.bias_moved);
    }
}

#[derive(Default)]
struct Perceptron {
    weights: [i32; FEATURES],
    bias: i32,
}

impl Perceptron {
    fn predict(&self, x: &Entity) -> bool {
        self.weights
            .iter()
            .enumerate()
            .fold(self.bias, |sum, (i, &w)| {
                sum + if x.get(i) { w } else { -w }
            })
            >= 0
    }
    fn learn(&mut self, sample: &Sample) {
        if self.predict(&sample.x) != sample.label {
            let delta = if sample.label { 1 } else { -1 };
            self.bias += delta;
            for (i, w) in self.weights.iter_mut().enumerate() {
                *w += if sample.x.get(i) { delta } else { -delta };
            }
        }
    }
}

fn correct(split: &[Sample], f: impl Fn(&Entity) -> bool) -> usize {
    split.iter().filter(|s| f(&s.x) == s.label).count()
}

/// Counts refer to unique physical examples. Each causal pattern occurs
/// four times with distinct distractors and belongs to exactly one split.
#[derive(Debug, Serialize, PartialEq)]
pub struct StackReport {
    /// Generator seed.
    pub seed: u64,
    /// Train, validation and holdout sizes.
    pub split_sizes: [usize; 3],
    /// Correct counts on train and validation at each completed epoch, starting at zero.
    pub train_validation_curve: Vec<[usize; 2]>,
    /// Correct final holdout predictions by the two-unit learner.
    pub holdout_correct: usize,
    /// Correct holdout predictions with the hidden unit frozen throughout learning.
    pub frozen_hidden_correct: usize,
    /// Holdout predictions correct at initialization.
    pub no_learning_correct: usize,
    /// Holdout predictions correct with hidden output forced to zero.
    pub ablate_hidden_correct: usize,
    /// Holdout predictions correct when the output unit is bypassed.
    pub ablate_output_correct: usize,
    /// Correct predictions by a single ternary unit trained on all inputs.
    pub shallow_ternary_correct: usize,
    /// Correct predictions by a weighted integer perceptron trained on all inputs.
    pub shallow_weighted_correct: usize,
    /// Connection activations, sign changes and bias moves by layer.
    pub hidden_output_changes: [u32; 2],
    /// At least 90% correct, over ten points ahead of frozen, both layers changed.
    pub gate_passed: bool,
}

/// Run a fixed-budget counterfactual with the same initial state and examples.
pub fn run(seed: u64) -> StackReport {
    let [mut train, val, test] = data(seed);
    let mut rng = Rng::new(seed).fork(3);
    let mut model = Stack::new();
    let mut frozen = Stack::new();
    let initial = Stack::new();
    let mut shallow = unit(&[0, 1, 2, 3, 4, 5, 6, 7, 8]);
    let mut perceptron = Perceptron::default();
    let mut curve = Vec::new();
    for epoch in 0..=EPOCHS {
        if epoch > 0 {
            rng.shuffle(&mut train);
            for s in &train {
                model.learn(s, true);
                frozen.learn(s, false);
                shallow.learn(&s.x, s.label, &PARAMS);
                perceptron.learn(s);
            }
        }
        curve.push([
            correct(&train, |x| model.predict(x)),
            correct(&val, |x| model.predict(x)),
        ]);
    }
    let holdout_correct = correct(&test, |x| model.predict(x));
    let frozen_hidden_correct = correct(&test, |x| frozen.predict(x));
    StackReport {
        seed,
        split_sizes: [train.len(), val.len(), test.len()],
        train_validation_curve: curve,
        holdout_correct,
        frozen_hidden_correct,
        no_learning_correct: correct(&test, |x| initial.predict(x)),
        ablate_hidden_correct: correct(&test, |x| model.output.output(&Stack::context(x, false))),
        ablate_output_correct: correct(&test, |x| model.hidden.output(x)),
        shallow_ternary_correct: correct(&test, |x| shallow.output(x)),
        shallow_weighted_correct: correct(&test, |x| perceptron.predict(x)),
        hidden_output_changes: [model.hidden_changes, model.output_changes],
        gate_passed: holdout_correct * 100 >= test.len() * 90
            && holdout_correct * 100 > frozen_hidden_correct * 100 + test.len() * 10
            && model.hidden_changes > 0
            && model.output_changes > 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn causal_patterns_are_disjoint_across_splits() {
        let mut owner = [None; 128];
        for (split, samples) in data(11).iter().enumerate() {
            for sample in samples {
                let id = (sample.x.0[0] & 127) as usize;
                assert_eq!(*owner[id].get_or_insert(split), split);
            }
        }
        assert!(owner.iter().all(Option::is_some));
    }
    #[test]
    fn credit_requires_a_sensitive_output_and_freezing_blocks_it() {
        let mut model = Stack::new();
        let mut frozen = Stack::new();
        let s = Sample {
            x: Entity::ZERO,
            label: false,
        };
        model.learn(&s, true);
        frozen.learn(&s, false);
        assert_ne!(model.hidden.counters, frozen.hidden.counters);
        assert!(frozen.hidden.counters.iter().all(|c| *c == 0));
        let mut insensitive = Stack::new();
        insensitive.output.bias = -2;
        assert!(insensitive.predict(&s.x));
        insensitive.learn(&s, true);
        assert!(insensitive.hidden.counters.iter().all(|c| *c == 0));
    }
}
