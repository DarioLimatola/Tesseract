//! Experimental top-down credit for two invertible, binary lookup blocks.
//!
//! A hidden lookup emits one bit. The output context selects identity or
//! negation of that bit. For a known output transformation, a final target
//! uniquely determines the required hidden bit. The two truth tables are
//! jointly identifiable only up to complement, so output context zero starts
//! as identity. This arbitrary convention reveals no teacher parameter.
//!
//! This prototype assumes stationary, noiseless relations. Unknown entries
//! predict zero until grounded. Conflicting evidence is reported to the
//! caller and never silently overwrites an established entry.

/// What happened after one labelled pair.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CreditStep {
    /// A hidden entry became known, with the indicated bit.
    Hidden(bool),
    /// An output-context entry became known, with the indicated bit.
    Output(bool),
    /// Both entries remain unknown.
    Deferred,
    /// Known entries agree with the target.
    Consistent,
    /// Known entries contradict the target.
    Conflict,
}

/// Read-only terms of one forward pass, also used for block ablations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Terms {
    /// Bit emitted by the hidden lookup.
    pub hidden: bool,
    /// Whether the output context inverts the hidden bit.
    pub invert: bool,
}

impl Terms {
    /// Applies the second block to the first block's output.
    pub fn output(self) -> bool {
        self.hidden ^ self.invert
    }
}

/// Two trainable tables over equally sized finite alphabets.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BinaryComposition<const N: usize> {
    hidden: [Option<bool>; N],
    output: [Option<bool>; N],
}

impl<const N: usize> BinaryComposition<N> {
    /// Starts with a fixed coordinate convention in output context zero.
    /// Freezing the hidden table clamps its emitted bits to the initial zero.
    pub fn new(freeze_hidden: bool) -> Self {
        let mut output = [None; N];
        if let Some(anchor) = output.first_mut() {
            *anchor = Some(false);
        }
        Self {
            hidden: [if freeze_hidden { Some(false) } else { None }; N],
            output,
        }
    }

    /// Reads both terms. Invalid indices return `None`.
    pub fn forward(&self, a: usize, b: usize) -> Option<Terms> {
        Some(Terms {
            hidden: self.hidden.get(a)?.unwrap_or(false),
            invert: self.output.get(b)?.unwrap_or(false),
        })
    }

    /// Uses only the observed pair and its final target. An established
    /// hidden bit teaches the output; a known output operation propagates
    /// the required hidden bit back. Invalid indices leave all state intact.
    pub fn learn(&mut self, a: usize, b: usize, target: bool) -> Option<CreditStep> {
        let hidden = self.hidden.get_mut(a)?;
        let output = self.output.get_mut(b)?;
        Some(match (*hidden, *output) {
            (None, None) => CreditStep::Deferred,
            (None, Some(invert)) => {
                let bit = target ^ invert;
                *hidden = Some(bit);
                CreditStep::Hidden(bit)
            }
            (Some(bit), None) => {
                let invert = target ^ bit;
                *output = Some(invert);
                CreditStep::Output(invert)
            }
            (Some(bit), Some(invert)) if bit ^ invert == target => CreditStep::Consistent,
            _ => CreditStep::Conflict,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn propagates_credit_only_from_grounded_terms() {
        let mut model = BinaryComposition::<3>::new(false);
        assert_eq!(model.learn(2, 2, true), Some(CreditStep::Deferred));
        assert_eq!(model.learn(1, 0, true), Some(CreditStep::Hidden(true)));
        assert_eq!(model.learn(1, 2, false), Some(CreditStep::Output(true)));
        assert_eq!(model.learn(2, 2, true), Some(CreditStep::Hidden(false)));
        let learned = model.clone();
        assert_eq!(model.learn(2, 2, false), Some(CreditStep::Conflict));
        assert_eq!(model.learn(2, 3, true), None);
        assert_eq!(model, learned);
        assert!(model.forward(2, 2).unwrap().output());
    }

    #[test]
    fn frozen_hidden_does_not_receive_credit() {
        let mut model = BinaryComposition::<2>::new(true);
        assert_eq!(model.learn(1, 0, true), Some(CreditStep::Conflict));
        assert_eq!(model.learn(1, 1, true), Some(CreditStep::Output(true)));
        assert!(!model.forward(1, 1).unwrap().hidden);
    }
}
