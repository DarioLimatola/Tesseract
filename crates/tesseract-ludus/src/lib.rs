//! Candidate cognitive foundations. No changes to the historical engine.
//! All APIs here are experimental and subject to the L01–L03 gates.
#![forbid(unsafe_code)]

pub mod bits;
pub mod credit;
pub mod geometry;
pub mod lab;
pub mod logos;
pub mod word;

/// Errors from untrusted data and bounded execution; no panic-based validation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Error {
    /// A field or instruction is malformed.
    InvalidEncoding,
    /// Types, shapes or roles do not agree.
    InvalidType,
    /// A referenced object, procedure or slot is absent.
    InvalidRef,
    /// Instruction or effect is not implemented/allowed in this tranche.
    Unsupported,
    /// A call cycle or excessive call depth was found.
    Cycle,
    /// A configured resource or capacity limit was exhausted.
    Budget,
    /// The caller requested cancellation.
    Cancelled,
    /// A location already contains another object.
    Occupied,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}
impl std::error::Error for Error {}

/// Common result for experimental operations.
pub type Result<T> = std::result::Result<T, Error>;
