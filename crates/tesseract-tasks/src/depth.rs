//! N1 candidate: learn a hidden binary code and context-conditioned inversion
//! from final labels on pairs of categorical primitives. The test withholds
//! whole pairs. All primitives occur in training.
//!
//! This family also admits a shallow exact solver over GF(2). Matching it
//! demonstrates credit flow for an invertible task, not a computational
//! advantage of depth or a general solution for credit assignment.

use serde::Serialize;
use tesseract_core::experimental::depth::{BinaryComposition, CreditStep, Terms};
use tesseract_core::rng::Rng;

const ALPHABET: usize = 16;
const EPOCHS: usize = 2 * ALPHABET;

/// Seeds fixed before evaluating the candidate.
pub const DEPTH_SEEDS: [u64; 5] = [11, 29, 47, 71, 101];

#[derive(Clone, Copy)]
struct Pair {
    a: usize,
    b: usize,
    target: bool,
}

struct Splits {
    train: Vec<Pair>,
    validation: Vec<Pair>,
    holdout: Vec<Pair>,
}

fn balanced_bits(rng: &mut Rng) -> [bool; ALPHABET] {
    let mut bits = std::array::from_fn(|i| i < ALPHABET / 2);
    rng.shuffle(&mut bits);
    bits
}

fn data(seed: u64) -> Splits {
    let root = Rng::new(seed);
    let mut teacher = root.fork(1);
    let hidden = balanced_bits(&mut teacher);
    let invert = balanced_bits(&mut teacher);
    let mut split_rng = root.fork(2);
    let mut rows: [usize; ALPHABET] = std::array::from_fn(|i| i);
    let mut columns = rows;
    split_rng.shuffle(&mut rows);
    split_rng.shuffle(&mut columns);
    let mut splits = Splits {
        train: Vec::new(),
        validation: Vec::new(),
        holdout: Vec::new(),
    };
    // Each offset covers both alphabets. Offsets 0 and 1 together connect
    // the training graph. Assignment to splits never inspects target bits.
    for offset in 0..ALPHABET {
        let split = match offset {
            0..8 => &mut splits.train,
            8..12 => &mut splits.validation,
            _ => &mut splits.holdout,
        };
        for (row, &a) in rows.iter().enumerate() {
            let b = columns[(row + offset) % ALPHABET];
            split.push(Pair {
                a,
                b,
                target: hidden[a] ^ invert[b],
            });
        }
    }
    root.fork(3).shuffle(&mut splits.train);
    splits
}

fn correct(data: &[Pair], mut predict: impl FnMut(&Pair) -> bool) -> u32 {
    data.iter().filter(|p| predict(p) == p.target).count() as u32
}

fn terms(model: &BinaryComposition<ALPHABET>, pair: &Pair) -> Terms {
    model
        .forward(pair.a, pair.b)
        .expect("generated pair in bounds")
}

/// Number of correct predictions on training and validation before learning
/// (epoch zero) and after each training pass.
#[derive(Debug, PartialEq, Eq, Serialize)]
pub struct EpochScore {
    /// Completed training passes.
    pub epoch: usize,
    /// Correct of `train_cases`.
    pub train_correct: u32,
    /// Correct of `validation_cases`.
    pub validation_correct: u32,
}

/// Per-seed scores. Holdout is scored only after the fixed training budget.
#[derive(Debug, PartialEq, Eq, Serialize)]
pub struct DepthReport {
    /// Seed of independent teacher, split, ordering and random-control streams.
    pub seed: u64,
    /// Number of distinct training pairs.
    pub train_cases: u32,
    /// Number of distinct validation pairs.
    pub validation_cases: u32,
    /// Number of distinct final holdout pairs.
    pub holdout_cases: u32,
    /// Accuracy curve in exact counts.
    pub curve: Vec<EpochScore>,
    /// Hidden entries grounded by a final target and known output transform.
    pub hidden_entries_grounded: u32,
    /// Output entries grounded by a final target and known hidden bit.
    pub output_entries_grounded: u32,
    /// Hidden bits actually changed from zero.
    pub hidden_bit_changes: u32,
    /// Output bits actually changed from zero.
    pub output_bit_changes: u32,
    /// Number of inconsistent training observations in the candidate.
    pub conflicts: u32,
    /// Correct holdout predictions by the trained candidate.
    pub holdout_correct: u32,
    /// Same learner and budget, hidden table clamped throughout training.
    pub frozen_hidden_correct: u32,
    /// Initial untrained model on the same holdout.
    pub no_learning_correct: u32,
    /// Trained candidate with hidden output clamped to zero at inference.
    pub ablate_hidden_correct: u32,
    /// Trained candidate with the output block bypassed at inference.
    pub ablate_output_correct: u32,
    /// Train-fitted majority by output context alone.
    pub shallow_context_correct: u32,
    /// Exact shallow linear solver over GF(2), trained from scratch.
    pub gf2_reference_correct: u32,
    /// Independent fixed random guesses.
    pub random_correct: u32,
    /// Meets the predeclared per-seed candidate criterion.
    pub gate_passed: bool,
}

// The reference fits linear equations for the 32 one-hot feature weights
// directly, without hidden targets or layer-wise updates. Row reduction
// predicts queries whose feature vector lies in the training row space.
const VARIABLES: usize = 2 * ALPHABET;
const RHS: u64 = 1 << VARIABLES;

fn row(p: &Pair) -> u64 {
    (1 << p.a) | (1 << (ALPHABET + p.b))
}

fn reduce(mut bits: u64, basis: &[u64; VARIABLES]) -> u64 {
    for (pivot, &equation) in basis.iter().enumerate() {
        if bits & (1 << pivot) != 0 {
            bits ^= equation;
        }
    }
    bits
}

fn fit_gf2(train: &[Pair]) -> [u64; VARIABLES] {
    let mut basis = [0; VARIABLES];
    for example in train {
        let reduced = reduce(
            row(example) | (u64::from(example.target) << VARIABLES),
            &basis,
        );
        let coefficients = reduced & (RHS - 1);
        if coefficients != 0 {
            basis[coefficients.trailing_zeros() as usize] = reduced;
        } else {
            debug_assert_eq!(reduced, 0, "inconsistent parity teacher");
        }
    }
    basis
}

fn score_epoch(model: &BinaryComposition<ALPHABET>, data: &Splits, epoch: usize) -> EpochScore {
    EpochScore {
        epoch,
        train_correct: correct(&data.train, |p| terms(model, p).output()),
        validation_correct: correct(&data.validation, |p| terms(model, p).output()),
    }
}

/// Runs N1 using no hidden teacher labels. The per-seed gate requires 90%
/// held-out accuracy, at least 20 percentage points over the frozen model
/// and each inference ablation, and bit changes in both blocks. All five
/// preregistered seeds must pass. GF(2) is reported as an exact comparator.
pub fn run_depth(seed: u64) -> DepthReport {
    let splits = data(seed);
    let mut model = BinaryComposition::<ALPHABET>::new(false);
    let initial = model.clone();
    let mut frozen = BinaryComposition::<ALPHABET>::new(true);
    let mut curve = vec![score_epoch(&model, &splits, 0)];
    let mut hidden_entries_grounded = 0;
    let mut output_entries_grounded = 0;
    let mut hidden_bit_changes = 0;
    let mut output_bit_changes = 0;
    let mut conflicts = 0;
    for epoch in 1..=EPOCHS {
        for p in &splits.train {
            match model
                .learn(p.a, p.b, p.target)
                .expect("generated pair in bounds")
            {
                CreditStep::Hidden(bit) => {
                    hidden_entries_grounded += 1;
                    hidden_bit_changes += u32::from(bit);
                }
                CreditStep::Output(bit) => {
                    output_entries_grounded += 1;
                    output_bit_changes += u32::from(bit);
                }
                CreditStep::Conflict => conflicts += 1,
                CreditStep::Deferred | CreditStep::Consistent => {}
            }
            frozen.learn(p.a, p.b, p.target);
        }
        curve.push(score_epoch(&model, &splits, epoch));
    }
    let mut votes = [0i32; ALPHABET];
    for p in &splits.train {
        votes[p.b] += if p.target { 1 } else { -1 };
    }
    let basis = fit_gf2(&splits.train);
    let mut random = Rng::new(seed).fork(4);
    let holdout = &splits.holdout;
    let holdout_cases = holdout.len() as u32;
    let holdout_correct = correct(holdout, |p| terms(&model, p).output());
    let frozen_hidden_correct = correct(holdout, |p| terms(&frozen, p).output());
    let ablate_hidden_correct = correct(holdout, |p| terms(&model, p).invert);
    let ablate_output_correct = correct(holdout, |p| terms(&model, p).hidden);
    let gate_passed = holdout_correct * 100 >= holdout_cases * 90
        && [
            frozen_hidden_correct,
            ablate_hidden_correct,
            ablate_output_correct,
        ]
        .into_iter()
        .all(|baseline| holdout_correct * 100 >= baseline * 100 + holdout_cases * 20)
        && hidden_bit_changes > 0
        && output_bit_changes > 0
        && conflicts == 0;
    DepthReport {
        seed,
        train_cases: splits.train.len() as u32,
        validation_cases: splits.validation.len() as u32,
        holdout_cases,
        curve,
        hidden_entries_grounded,
        output_entries_grounded,
        hidden_bit_changes,
        output_bit_changes,
        conflicts,
        holdout_correct,
        frozen_hidden_correct,
        no_learning_correct: correct(holdout, |p| terms(&initial, p).output()),
        ablate_hidden_correct,
        ablate_output_correct,
        shallow_context_correct: correct(holdout, |p| votes[p.b] > 0),
        gf2_reference_correct: correct(holdout, |p| reduce(row(p), &basis) == RHS),
        random_correct: correct(holdout, |_| random.below(2) == 1),
        gate_passed,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn splits_partition_pairs_and_cover_all_primitives() {
        for seed in DEPTH_SEEDS {
            let splits = data(seed);
            let mut pairs = HashSet::new();
            for split in [&splits.train, &splits.validation, &splits.holdout] {
                assert_eq!(
                    split.iter().map(|p| p.a).collect::<HashSet<_>>().len(),
                    ALPHABET
                );
                assert_eq!(
                    split.iter().map(|p| p.b).collect::<HashSet<_>>().len(),
                    ALPHABET
                );
                for p in split {
                    assert!(pairs.insert((p.a, p.b)));
                }
            }
            assert_eq!(pairs.len(), ALPHABET * ALPHABET);
        }
    }

    #[test]
    fn complementing_only_training_labels_reverses_holdout_predictions() {
        let mut splits = data(DEPTH_SEEDS[0]);
        for p in &mut splits.train {
            p.target = !p.target;
        }
        let mut model = BinaryComposition::<ALPHABET>::new(false);
        for _ in 0..EPOCHS {
            for p in &splits.train {
                model.learn(p.a, p.b, p.target).unwrap();
            }
        }
        let basis = fit_gf2(&splits.train);
        assert_eq!(correct(&splits.holdout, |p| terms(&model, p).output()), 0);
        assert_eq!(
            correct(&splits.holdout, |p| reduce(row(p), &basis) == RHS),
            0
        );
    }

    #[test]
    fn reproducible_finite_composition_passes_its_controls() {
        for seed in DEPTH_SEEDS {
            let report = run_depth(seed);
            assert_eq!(report, run_depth(seed));
            assert!(report.gate_passed, "{report:?}");
            assert_eq!(report.gf2_reference_correct, report.holdout_cases);
            assert_eq!(report.hidden_entries_grounded, ALPHABET as u32);
            assert_eq!(report.output_entries_grounded, ALPHABET as u32 - 1);
        }
    }
}
