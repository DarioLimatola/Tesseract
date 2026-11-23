//! Version 1 of the read-only interchange with Monade. Words are in increasing
//! bit-position order, bit 0 is the least significant bit of word 0, and
//! `Word::to_bytes` gives the portable little-endian representation.
//! A tensor axis is a logical coordinate, independent of physical Monade size.

use crate::{BITS, Entity, SIDE, Token, WORDS};
use monade_core::size::{Size, SizeError};
use monade_core::word::Word;
use std::fmt;

/// Interchange version, separate from the historical runner snapshot format.
pub const SCHEMA_VERSION: u16 = 1;

/// A failure to interpret an external layout.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AdapterError {
    /// The token layout is from another version.
    UnsupportedVersion(u16),
    /// A whole Monade value has a different bit length from this build's entity.
    IncompatibleSize(Size),
    /// The declared size and number of words disagree.
    WordCount {
        /// Length declared by the size tag.
        expected: usize,
        /// Number of words supplied by the caller.
        actual: usize,
    },
    /// Too few words remain after the requested starting bit.
    SpanOutOfBounds,
    /// A dense tensor requires at least one named, nonempty axis.
    InvalidAxis,
    /// The product of the extents exceeds the addressable bit range.
    ShapeOverflow,
}

impl fmt::Display for AdapterError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedVersion(v) => write!(f, "unsupported token layout version {v}"),
            Self::IncompatibleSize(size) => {
                write!(f, "expected {BITS} bits, found {}", size.bits())
            }
            Self::WordCount { expected, actual } => {
                write!(f, "expected {expected} words, found {actual}")
            }
            Self::SpanOutOfBounds => write!(f, "entity extends beyond word span"),
            Self::InvalidAxis => write!(f, "expected nonempty tensor axes with names"),
            Self::ShapeOverflow => write!(f, "tensor bit length overflow"),
        }
    }
}

impl std::error::Error for AdapterError {}

/// Exact Monade size of one entity when this geometry has a physical counterpart.
/// Other geometries can still travel as bit spans.
pub fn entity_size() -> Result<Size, SizeError> {
    Size::from_bits(BITS as u64)
}

/// Converts numerical words without aliasing, padding or host-endian byte casts.
pub fn entity_to_words(entity: &Entity) -> [Word; WORDS] {
    entity.0.map(Word::new)
}

/// Reads one entity at any bit offset in an immutable span of packed words.
pub fn entity_from_span(words: &[Word], start_bit: usize) -> Result<Entity, AdapterError> {
    let first = start_bit / 64;
    let shift = start_bit % 64;
    let count = WORDS + usize::from(shift != 0);
    let source = words
        .get(first..)
        .and_then(|tail| tail.get(..count))
        .ok_or(AdapterError::SpanOutOfBounds)?;
    Ok(Entity(std::array::from_fn(|i| {
        if shift == 0 {
            source[i].bits()
        } else {
            (source[i].bits() >> shift) | (source[i + 1].bits() << (64 - shift))
        }
    })))
}

/// Imports one whole physical Monade value. A bit span can be used when a
/// slice is intentionally selected from a larger value.
///
/// # Example
///
/// ```
/// use monade_core::space::Space;
/// use tesseract_core::adapter::{entity_from_words, entity_size, entity_to_words};
///
/// if let Ok(size) = entity_size() {
///     let source = Space::genesis().generate(42, size);
///     let entity = entity_from_words(size, &source).unwrap();
///     assert_eq!(entity_to_words(&entity).as_slice(), source.as_slice());
/// }
/// ```
pub fn entity_from_words(size: Size, words: &[Word]) -> Result<Entity, AdapterError> {
    if size.bits() != BITS as u64 {
        return Err(AdapterError::IncompatibleSize(size));
    }
    if words.len() != size.words() {
        return Err(AdapterError::WordCount {
            expected: size.words(),
            actual: words.len(),
        });
    }
    entity_from_span(words, 0)
}

/// Independent packed planes of a token. Unknown bits can carry raw payload;
/// their validity is determined exclusively by the known plane.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TokenPlanes {
    /// Layout identity.
    pub schema_version: u16,
    /// Raw values, including values at unknown positions.
    pub value: [Word; WORDS],
    /// Validity bitmap, where 1 means known.
    pub known: [Word; WORDS],
}

impl From<&Token> for TokenPlanes {
    fn from(token: &Token) -> Self {
        Self {
            schema_version: SCHEMA_VERSION,
            value: entity_to_words(&token.bits),
            known: entity_to_words(&token.known),
        }
    }
}

impl TryFrom<&TokenPlanes> for Token {
    type Error = AdapterError;

    fn try_from(planes: &TokenPlanes) -> Result<Self, Self::Error> {
        if planes.schema_version != SCHEMA_VERSION {
            return Err(AdapterError::UnsupportedVersion(planes.schema_version));
        }
        Ok(Token {
            bits: entity_from_span(&planes.value, 0)?,
            known: entity_from_span(&planes.known, 0)?,
        })
    }
}

/// One named logical axis of a tensor.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorAxis {
    /// Coordinate meaning assigned by the producer.
    pub role: String,
    /// Number of coordinates on this axis.
    pub extent: usize,
    /// Distance in bits between adjacent coordinates on this axis.
    pub stride_bits: usize,
}

/// A dense tensor, ordered innermost axis first. Accessors keep shape and
/// strides consistent. The layout does not depend on a monitor projection.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorDescriptor {
    axes: Vec<TensorAxis>,
    bits: usize,
}

impl TensorDescriptor {
    /// Constructs a descriptor at any rank; the first axis has stride one.
    pub fn dense(shape: &[(&str, usize)]) -> Result<Self, AdapterError> {
        let mut axes = Vec::with_capacity(shape.len());
        let mut bits = 1usize;
        if shape.is_empty() {
            return Err(AdapterError::InvalidAxis);
        }
        for &(role, extent) in shape {
            if extent == 0 || role.is_empty() {
                return Err(AdapterError::InvalidAxis);
            }
            axes.push(TensorAxis {
                role: role.into(),
                extent,
                stride_bits: bits,
            });
            bits = bits
                .checked_mul(extent)
                .ok_or(AdapterError::ShapeOverflow)?;
        }
        Ok(Self { axes, bits })
    }

    /// Describes the compiled Tesseract axes with the same digits and strides
    /// as `Entity`. Names identify physical axes; task roles are declared in
    /// the task-specific descriptor.
    pub fn entity() -> Self {
        let axes = crate::Axis::ALL
            .into_iter()
            .map(|axis| TensorAxis {
                role: format!("axis-{}", axis.0),
                extent: SIDE,
                stride_bits: axis.stride(),
            })
            .collect();
        Self { axes, bits: BITS }
    }

    /// Named axes in coordinate order. Their count is the rank.
    pub fn axes(&self) -> &[TensorAxis] {
        &self.axes
    }

    /// Number of valid packed bits.
    pub fn bits(&self) -> usize {
        self.bits
    }

    /// Resolves one full coordinate; rejects mismatched rank or extent.
    pub fn offset(&self, coordinates: &[usize]) -> Option<usize> {
        if coordinates.len() != self.axes.len() {
            return None;
        }
        coordinates
            .iter()
            .zip(&self.axes)
            .try_fold(0, |sum, (&c, axis)| {
                (c < axis.extent).then(|| sum + c * axis.stride_bits)
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_boundaries_are_little_endian() {
        let mut entity = Entity::ZERO;
        for pos in [0, 63, 64, BITS - 1] {
            entity.set(pos, true);
        }
        let words = entity_to_words(&entity);
        assert_eq!(words[0].to_bytes(), [1, 0, 0, 0, 0, 0, 0, 128]);
        assert_eq!(words[1].to_bytes()[0], 1);
        assert_eq!(words[WORDS - 1].to_bytes()[7], 128);
        assert_eq!(entity_from_span(&words, 0), Ok(entity));
        if let Ok(size) = entity_size() {
            assert_eq!(entity_from_words(size, &words), Ok(entity));
            assert!(matches!(
                entity_from_words(size, &words[1..]),
                Err(AdapterError::WordCount { .. })
            ));
        }
        assert_eq!(
            entity_from_words(Size::WORD, &words),
            Err(AdapterError::IncompatibleSize(Size::WORD))
        );
    }

    proptest::proptest! {
        #[test]
        fn unaligned_span_matches_independent_bit_reader(seed: u64, offset in 0..=BITS) {
            let mut rng = crate::Rng::new(seed);
            let mut words = entity_to_words(&rng.entity()).to_vec();
            words.extend(entity_to_words(&rng.entity()));
            let expected = Entity::from_fn(|p| {
                let bit = offset + p;
                words[bit / 64].bits() & (1 << (bit % 64)) != 0
            });
            proptest::prop_assert_eq!(entity_from_span(&words, offset), Ok(expected));
        }
    }

    #[test]
    fn out_of_range_span_is_rejected() {
        let words = [Word::ZERO; WORDS];
        for offset in [1, 63, 64, BITS, usize::MAX] {
            assert_eq!(
                entity_from_span(&words, offset),
                Err(AdapterError::SpanOutOfBounds)
            );
        }
    }

    #[test]
    fn both_token_planes_survive_replay_including_unknown_payload() {
        let mut rng = crate::Rng::new(501);
        let token = Token {
            bits: rng.entity(),
            known: rng.entity(),
        };
        assert!(!token.bits.and_not(&token.known).is_zero());
        let mut planes = TokenPlanes::from(&token);
        assert_eq!(Token::try_from(&planes), Ok(token));
        let replay = crate::State::from_token(&Token::try_from(&planes).unwrap(), 1);
        assert_eq!(replay, crate::State::from_token(&token, 1));
        planes.schema_version = 0;
        assert_eq!(
            Token::try_from(&planes),
            Err(AdapterError::UnsupportedVersion(0))
        );
    }

    #[test]
    fn descriptor_matches_the_historical_axis_digits() {
        let descriptor = TensorDescriptor::entity();
        assert_eq!(descriptor.bits(), BITS);
        assert_eq!(descriptor.axes().len(), crate::LEVELS);
        for position in 0..BITS {
            let coords = crate::Axis::ALL.map(|axis| axis.digit(position));
            assert_eq!(descriptor.offset(&coords), Some(position));
        }
        if SIDE == 8 && crate::LEVELS == 4 {
            assert_eq!(entity_size(), Ok(Size::SYMBOL));
        }
    }

    #[test]
    fn named_axes_are_independent_of_physical_size() {
        let d = TensorDescriptor::dense(&[("time", 3), ("channel", 2), ("trial", 5)]).unwrap();
        assert_eq!(d.bits(), 30);
        assert_eq!(d.offset(&[2, 1, 4]), Some(29));
        assert_eq!(d.axes()[1].role, "channel");
        assert_eq!(d.offset(&[2, 2, 0]), None);
        assert_eq!(d.offset(&[0, 1]), None);
        assert_eq!(
            TensorDescriptor::dense(&[("x", 0)]),
            Err(AdapterError::InvalidAxis)
        );
        assert_eq!(
            TensorDescriptor::dense(&[("x", usize::MAX), ("y", 2)]),
            Err(AdapterError::ShapeOverflow)
        );
    }
}
