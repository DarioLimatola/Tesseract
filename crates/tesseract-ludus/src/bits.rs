//! Small bit vectors for finite W1 experiments, with strong Kleene semantics.
//! The historical Token is reused through an explicit, low-lane adapter.
use crate::{Error, Result};
use tesseract_core::{Entity, Token};

/// A comparison result; no comparable bits is not equality.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MatchResult {
    /// Number of relevant positions.
    required: u32,
    /// Number of relevant positions known in both inputs.
    compared: u32,
    /// Number of compared positions that agree.
    agree: u32,
    /// Number of compared positions that disagree.
    disagree: u32,
}
impl MatchResult {
    /// Number of relevant positions.
    pub const fn required(self) -> u32 {
        self.required
    }
    /// Number of jointly known relevant positions.
    pub const fn compared(self) -> u32 {
        self.compared
    }
    /// Number of agreeing positions.
    pub const fn agree(self) -> u32 {
        self.agree
    }
    /// Number of disagreeing positions.
    pub const fn disagree(self) -> u32 {
        self.disagree
    }
    /// Three-valued equality over the relevant positions.
    pub fn equality(self) -> Option<bool> {
        if self.disagree != 0 {
            Some(false)
        } else if self.required != 0 && self.compared == self.required {
            Some(true)
        } else {
            None
        }
    }
}

/// Semantic bit vector. Unknown payload bits are canonicalized to zero.
/// This is deliberately not a lossless raw Token serialization format.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct Bits {
    width: u8,
    value: u64,
    known: u64,
}
impl Bits {
    /// Width mask with checked input.
    pub fn mask(width: u8) -> Result<u64> {
        match width {
            1..=63 => Ok((1u64 << width) - 1),
            64 => Ok(u64::MAX),
            _ => Err(Error::InvalidType),
        }
    }
    /// Create a vector; reject bits outside its width, canonicalize unknowns.
    pub fn new(width: u8, value: u64, known: u64) -> Result<Self> {
        let mask = Self::mask(width)?;
        if (value | known) & !mask != 0 {
            return Err(Error::InvalidEncoding);
        }
        Ok(Self {
            width,
            value: value & known,
            known,
        })
    }
    /// Fully known vector.
    pub fn full(width: u8, value: u64) -> Result<Self> {
        Self::new(width, value, Self::mask(width)?)
    }
    /// Width in bits.
    pub const fn width(self) -> u8 {
        self.width
    }
    /// Canonical value bits.
    pub const fn value(self) -> u64 {
        self.value
    }
    /// Known mask.
    pub const fn known(self) -> u64 {
        self.known
    }
    fn check(self, rhs: Self) -> Result<()> {
        if self.width != rhs.width {
            Err(Error::InvalidType)
        } else {
            Ok(())
        }
    }
    /// Strong Kleene AND.
    pub fn and(self, rhs: Self) -> Result<Self> {
        self.check(rhs)?;
        let yes = self.value & rhs.value;
        let no = (self.known & !self.value) | (rhs.known & !rhs.value);
        Self::new(self.width, yes, yes | no)
    }
    /// Strong Kleene OR.
    pub fn or(self, rhs: Self) -> Result<Self> {
        self.check(rhs)?;
        let yes = self.value | rhs.value;
        let no = (self.known & !self.value) & (rhs.known & !rhs.value);
        Self::new(self.width, yes, yes | no)
    }
    /// XOR only known when both operands are known.
    pub fn xor(self, rhs: Self) -> Result<Self> {
        self.check(rhs)?;
        let k = self.known & rhs.known;
        Self::new(self.width, (self.value ^ rhs.value) & k, k)
    }
    /// Negate known bits, leave unknown unknown.
    pub fn negate(self) -> Self {
        Self {
            value: !self.value & self.known,
            ..self
        }
    }
    /// Permute source lanes into destination order. Both planes move together.
    pub fn permute(self, order: &[u8]) -> Result<Self> {
        Self::verify_permutation(self.width, order)?;
        let (mut value, mut known) = (0, 0);
        for (i, &src) in order.iter().enumerate() {
            value |= ((self.value >> src) & 1) << i;
            known |= ((self.known >> src) & 1) << i;
        }
        Self::new(self.width, value, known)
    }
    /// Check that the lane mapping is a bijection.
    pub fn verify_permutation(width: u8, order: &[u8]) -> Result<()> {
        Self::mask(width)?;
        if order.len() != usize::from(width) {
            return Err(Error::InvalidType);
        }
        let mut seen = 0u64;
        for &s in order {
            if s >= width || seen & (1u64 << s) != 0 {
                return Err(Error::InvalidEncoding);
            }
            seen |= 1u64 << s;
        }
        Ok(())
    }
    /// Vote over one to eight homogeneous vectors; tie/empty evidence unknown.
    pub fn bundle(values: &[Self]) -> Result<Self> {
        let first = *values.first().ok_or(Error::InvalidType)?;
        if values.len() > 8 || values.iter().any(|v| v.width != first.width) {
            return Err(Error::InvalidType);
        }
        let (mut value, mut known) = (0, 0);
        for i in 0..first.width {
            let bit = 1u64 << i;
            let mut yes = 0;
            let mut no = 0;
            for v in values {
                if v.known & bit != 0 {
                    if v.value & bit != 0 {
                        yes += 1;
                    } else {
                        no += 1;
                    }
                }
            }
            if yes != no {
                known |= bit;
            }
            if yes > no {
                value |= bit;
            }
        }
        Self::new(first.width, value, known)
    }
    /// Compare only relevant bits known to both operands.
    pub fn compare(self, rhs: Self, relevant: u64) -> Result<MatchResult> {
        self.check(rhs)?;
        if relevant & !Self::mask(self.width)? != 0 {
            return Err(Error::InvalidEncoding);
        }
        let common = self.known & rhs.known & relevant;
        let disagree = ((self.value ^ rhs.value) & common).count_ones();
        let compared = common.count_ones();
        Ok(MatchResult {
            required: relevant.count_ones(),
            compared,
            agree: compared - disagree,
            disagree,
        })
    }
    /// Convert to a historical Token with only the first width lanes populated.
    pub fn to_token(self) -> Token {
        let mut bits = Entity::ZERO;
        let mut known = Entity::ZERO;
        bits.0[0] = self.value;
        known.0[0] = self.known;
        Token::partial(bits, known)
    }
    /// Read the low lanes of a historical Token; other lanes are not represented.
    pub fn from_token(width: u8, token: &Token) -> Result<Self> {
        let mask = Self::mask(width)?;
        Self::new(width, token.bits.0[0] & mask, token.known.0[0] & mask)
    }
}
