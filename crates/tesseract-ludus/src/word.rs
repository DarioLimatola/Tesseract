//! Versioned D34 wire format, not a Monade v1 binary decoder.
use crate::{Error, Result};

/// Eight independent local coordinates (each digit is 0..7).
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct Coord8([u8; 8]);
impl Coord8 {
    /// Origin within one coordinate namespace.
    pub const ZERO: Self = Self([0; 8]);
    /// Validate eight independent coordinates before constructing.
    pub fn new(digits: [u8; 8]) -> Result<Self> {
        if digits.iter().any(|&d| d > 7) {
            return Err(Error::InvalidEncoding);
        }
        Ok(Self(digits))
    }
    /// Read all coordinates.
    pub const fn digits(self) -> [u8; 8] {
        self.0
    }
    /// Pack into 24 bits, most significant octal digit first.
    pub fn packed(self) -> u32 {
        self.0.iter().fold(0, |acc, &d| (acc << 3) | u32::from(d))
    }
    /// Reject overflow rather than silently truncating.
    pub fn from_packed(n: u32) -> Result<Self> {
        if n >= (1 << 24) {
            return Err(Error::InvalidEncoding);
        }
        let mut d = [0; 8];
        for (i, v) in d.iter_mut().enumerate() {
            *v = ((n >> (3 * (7 - i))) & 7) as u8;
        }
        Ok(Self(d))
    }
}

/// Eight structural recursion levels; independent of geometric rank.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct Recursion(u8);
impl Recursion {
    /// Construct r=0..7.
    pub fn new(r: u8) -> Result<Self> {
        if r > 7 {
            Err(Error::InvalidEncoding)
        } else {
            Ok(Self(r))
        }
    }
    /// Numeric level.
    pub const fn get(self) -> u8 {
        self.0
    }
}

/// D34 raw word: r:3, F:5, coords:24, V:32, exactly eight bytes.
/// Raw validity is not semantic validity; object kind and schema are external.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct Word64([u8; 8]);
impl Word64 {
    /// Construct a validated raw word. V is a typed payload at a higher layer.
    pub fn new(r: Recursion, function: u8, coords: Coord8, value: u32) -> Result<Self> {
        if function > 31 {
            return Err(Error::InvalidEncoding);
        }
        let d = coords.packed().to_be_bytes();
        let v = value.to_le_bytes();
        Ok(Self([
            (r.get() << 5) | function,
            d[1],
            d[2],
            d[3],
            v[0],
            v[1],
            v[2],
            v[3],
        ]))
    }
    /// Every possible raw 64-bit pattern has a field-level decoding.
    pub const fn from_bytes(bytes: [u8; 8]) -> Self {
        Self(bytes)
    }
    /// Wire bytes, independent of host endianness.
    pub const fn to_bytes(self) -> [u8; 8] {
        self.0
    }
    /// Structural recursion.
    pub const fn recursion(self) -> Recursion {
        Recursion(self.0[0] >> 5)
    }
    /// Five-bit function field.
    pub const fn function(self) -> u8 {
        self.0[0] & 31
    }
    /// Eight local coordinates.
    pub fn coords(self) -> Coord8 {
        let n = u32::from_be_bytes([0, self.0[1], self.0[2], self.0[3]]);
        let mut d = [0; 8];
        for (i, v) in d.iter_mut().enumerate() {
            *v = ((n >> (3 * (7 - i))) & 7) as u8;
        }
        Coord8(d)
    }
    /// Typed 32-bit payload, little endian.
    pub const fn value(self) -> u32 {
        u32::from_le_bytes([self.0[4], self.0[5], self.0[6], self.0[7]])
    }
    /// Upper three function bits, meaningful for Logos instructions only.
    pub const fn opcode(self) -> u8 {
        self.function() >> 2
    }
    /// Lower two function bits, meaningful for Logos instructions only.
    pub const fn mode(self) -> u8 {
        self.function() & 3
    }
}
