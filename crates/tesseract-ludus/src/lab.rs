//! Shared experimental runner: pure report data for CLI and desktop monitor.
//! No filesystem, graphical or external tool dependencies in the algorithms.
use crate::bits::Bits;
use crate::credit;
use crate::geometry::{Arena, AxisDesc, Location, Payload, SpaceId};
use crate::logos::{Budget, Operand, Primitive, Program, Target, Type, Value, verify};
use crate::word::{Coord8, Recursion, Word64};
use crate::{Error, Result};
use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicBool, Ordering};

/// The exact source commit to which this experimental tranche is applied.
pub const BASE_REVISION: &str = "2d1efe67c0cedfc690256380c288b5f59852fb3f";
/// Candidate implementation identifier, not a released engine version.
pub const IMPLEMENTATION: &str = "tranche02-credit-lab-v1";
/// Current report schema; independent of cognitive checkpoint formats.
pub const REPORT_SCHEMA: u16 = 1;
const ALGEBRA_FUEL: u64 = 20_000_000;

/// A finite-synthesis result for a single executed Logos procedure.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct Candidate {
    /// Readable expression generated from the same operands as the program.
    pub expression: String,
    /// Number of binary input pairs actually evaluated.
    pub binary_cases: u32,
    /// All 256 binary pairs verified.
    pub binary_valid: bool,
    /// First binary counterexample, if any.
    pub binary_witness: Option<String>,
    /// Number of ternary pairs actually evaluated, zero if binary refuted.
    pub ternary_cases: u32,
    /// All 6561 ternary pairs verified.
    pub ternary_valid: bool,
    /// First ternary counterexample, if any.
    pub ternary_witness: Option<String>,
    /// D34 encoded instruction bytes; operand pool is not included.
    pub words: Vec<[u8; 8]>,
}
/// Actual bounded synthesis report.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct AlgebraReport {
    /// Number of gates in the enumerated expression grammar (2 or 3).
    pub gates: u8,
    /// Finite domain, width four.
    pub candidates: Vec<Candidate>,
    /// Total interpreter fuel consumed, separate from verification overhead.
    pub fuel: u64,
}
fn op(code: usize, a: u16, b: u16) -> Operand {
    match code {
        0 => Operand::And(a, b),
        1 => Operand::Call {
            target: Target::Primitive(Primitive::Or),
            args: vec![a, b],
        },
        _ => Operand::Call {
            target: Target::Primitive(Primitive::Xor),
            args: vec![a, b],
        },
    }
}
fn trits(mut n: u32) -> Result<Bits> {
    let (mut value, mut known) = (0, 0);
    for i in 0..4 {
        let t = n % 3;
        n /= 3;
        if t != 0 {
            known |= 1 << i;
        }
        if t == 2 {
            value |= 1 << i;
        }
    }
    Bits::new(4, value, known)
}
fn evaluate(ops: Vec<Operand>, expression: String, budget: &mut Budget<'_>) -> Result<Candidate> {
    let result = 1 + ops.len() as u16;
    let p = Program::from_ops(1, 1, vec![Type::Bits(4); 2], Type::Bits(4), ops, result)?;
    let words = p.code.iter().map(|w| w.to_bytes()).collect();
    let lib = verify(&[p])?;
    let mut c = Candidate {
        expression,
        binary_cases: 0,
        binary_valid: false,
        binary_witness: None,
        ternary_cases: 0,
        ternary_valid: false,
        ternary_witness: None,
        words,
    };
    'binary: for x in 0..16 {
        for y in 0..16 {
            let a = Value::Bits(Bits::full(4, x)?);
            let b = Value::Bits(Bits::full(4, y)?);
            let actual = lib.execute(1, &[a.clone(), b], budget)?;
            c.binary_cases += 1;
            if actual != a {
                c.binary_witness = Some(format!("X={x:04b}, Y={y:04b}; output={actual:?}"));
                break 'binary;
            }
        }
    }
    c.binary_valid = c.binary_witness.is_none();
    if c.binary_valid {
        'ternary: for x in 0..81 {
            for y in 0..81 {
                let a = Value::Bits(trits(x)?);
                let b = Value::Bits(trits(y)?);
                let actual = lib.execute(1, &[a.clone(), b.clone()], budget)?;
                c.ternary_cases += 1;
                if actual != a {
                    c.ternary_witness = Some(format!("X={a:?}, Y={b:?}; output={actual:?}"));
                    break 'ternary;
                }
            }
        }
        c.ternary_valid = c.ternary_witness.is_none();
    }
    Ok(c)
}

/// Enumerate two- or three-gate chains and verify their identity on a finite domain.
/// The question and grammar are authored; this is not autonomous goal formation.
pub fn algebra(
    gates: u8,
    stop: &AtomicBool,
    mut progress: impl FnMut(usize, usize),
) -> Result<AlgebraReport> {
    if ![2, 3].contains(&gates) {
        return Err(Error::InvalidType);
    }
    let names = ["AND", "OR", "XOR"];
    let mut budget = Budget::new(ALGEBRA_FUEL, stop);
    let total = if gates == 2 { 18 } else { 162 };
    let mut candidates = Vec::with_capacity(total);
    for first in 0..3 {
        for second in 0..3 {
            for arg in 0..2u16 {
                let a = format!("{}(X,Y)", names[first]);
                let b = format!(
                    "{}({a},{})",
                    names[second],
                    if arg == 0 { "X" } else { "Y" }
                );
                if gates == 2 {
                    candidates.push(evaluate(
                        vec![op(first, 0, 1), op(second, 2, arg)],
                        b,
                        &mut budget,
                    )?);
                    progress(candidates.len(), total);
                } else {
                    for third in 0..3 {
                        for last_arg in 0..3u16 {
                            let other = match last_arg {
                                0 => "X",
                                1 => "Y",
                                _ => a.as_str(),
                            };
                            let expr = format!("{}({b},{other})", names[third]);
                            candidates.push(evaluate(
                                vec![op(first, 0, 1), op(second, 2, arg), op(third, 3, last_arg)],
                                expr,
                                &mut budget,
                            )?);
                            progress(candidates.len(), total);
                        }
                    }
                }
            }
        }
    }
    Ok(AlgebraReport {
        gates,
        candidates,
        fuel: ALGEBRA_FUEL - budget.remaining(),
    })
}

/// Real arena node observed before/after a candidate relocation.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct NodeReport {
    /// Persistent arena node ID.
    pub id: u64,
    /// Data recursion, independent of coordinates.
    pub recursion: u8,
    /// Original coordinates (all eight axes).
    pub before: [u8; 8],
    /// Final coordinates.
    pub after: [u8; 8],
    /// Child node IDs in slot order, zero denotes an empty slot.
    pub children: Vec<u64>,
    /// Actual word bytes if this is a D34 word.
    pub word: Option<[u8; 8]>,
}
/// Small deterministic sparse-arena experiment. Not a learned geometry task.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct GeometryReport {
    /// The schema has eight independent axes.
    pub rank: u8,
    /// Number of allocated nodes (not dense capacity).
    pub allocated: usize,
    /// A valid relocation preserved identity and child references.
    pub relocation_ok: bool,
    /// Collision was refused, with original node preserved.
    pub collision_refused: bool,
    /// Actual arena data after the operation.
    pub nodes: Vec<NodeReport>,
}
/// Create a real arena, compose a parent, test collision and move a word.
pub fn geometry(stop: &AtomicBool) -> Result<GeometryReport> {
    if stop.load(Ordering::Relaxed) {
        return Err(Error::Cancelled);
    }
    let mut arena = Arena::new(32, 4);
    let axes: Vec<_> = (0..8)
        .map(|i| AxisDesc {
            id: i,
            cardinality: 8,
        })
        .collect();
    let schema = arena.create_schema(&axes)?;
    let r1 = Recursion::new(1)?;
    let r2 = Recursion::new(2)?;
    let c1 = Coord8::new([1, 0, 3, 0, 2, 0, 7, 1])?;
    let c2 = Coord8::new([2, 4, 0, 6, 0, 5, 0, 2])?;
    let c3 = Coord8::new([7, 6, 5, 4, 3, 2, 1, 0])?;
    let l1 = Location {
        space: SpaceId(1),
        schema,
        coord: c1,
        r: r1,
    };
    let l2 = Location { coord: c2, ..l1 };
    let p1 = arena.insert(l1, Payload::Word(Word64::new(r1, 4, c1, 0x1234_abcd)?))?;
    let p2 = arena.insert(l2, Payload::Word(Word64::new(r1, 8, c2, 0x00ff_aa55)?))?;
    let mut children = [None; 8];
    children[0] = Some(p1);
    children[7] = Some(p2);
    let parent = arena.insert(
        Location {
            r: r2,
            coord: Coord8::ZERO,
            ..l1
        },
        Payload::Composite(children),
    )?;
    let collision_refused =
        arena.relocate(p1, c2) == Err(Error::Occupied) && arena.at(l1) == Some(p1);
    arena.relocate(p1, c3)?;
    let relocation_ok = arena.at(l1).is_none()
        && arena.at(Location { coord: c3, ..l1 }) == Some(p1)
        && arena.get(parent)?.payload() == &Payload::Composite(children);
    let mut nodes = Vec::new();
    for (id, before) in [(p1, c1), (p2, c2), (parent, Coord8::ZERO)] {
        let node = arena.get(id)?;
        let (children, word) = match node.payload() {
            Payload::Composite(cs) => (cs.iter().map(|x| x.map_or(0, |n| n.get())).collect(), None),
            Payload::Word(w) => (Vec::new(), Some(w.to_bytes())),
            Payload::Atom(_) => (Vec::new(), None),
        };
        nodes.push(NodeReport {
            id: id.get(),
            recursion: node.location().r.get(),
            before: before.digits(),
            after: node.location().coord.digits(),
            children,
            word,
        });
    }
    Ok(GeometryReport {
        rank: arena.axes(schema)?.len() as u8,
        allocated: arena.len(),
        relocation_ok,
        collision_refused,
        nodes,
    })
}

/// Disjoint experimental report kinds.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum Data {
    /// Paired discrete-learning experiment.
    Credit(credit::Report),
    /// Finite synthesis using the existing Logos interpreter.
    Algebra(AlgebraReport),
    /// Sparse-arena inspection and relocation.
    Geometry(GeometryReport),
}
/// Versioned persisted report. This is not a mind checkpoint.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct Report {
    /// Report schema.
    pub schema: u16,
    /// Source commit before the candidate patch.
    pub base_revision: String,
    /// Candidate algorithm version.
    pub implementation: String,
    /// Measured wall-clock milliseconds supplied by the runner.
    pub elapsed_ms: u64,
    /// Raw result.
    pub data: Data,
}
impl Report {
    /// Wrap real measured data in a versioned report.
    pub fn new(data: Data, elapsed_ms: u64) -> Self {
        Self {
            schema: REPORT_SCHEMA,
            base_revision: BASE_REVISION.into(),
            implementation: IMPLEMENTATION.into(),
            elapsed_ms,
            data,
        }
    }
    /// Validate bounded report shape before display; this does not prove authenticity.
    pub fn validate(&self) -> Result<()> {
        if self.schema != REPORT_SCHEMA
            || self.implementation != IMPLEMENTATION
            || self.base_revision != BASE_REVISION
        {
            return Err(Error::InvalidEncoding);
        }
        match &self.data {
            Data::Credit(r) => {
                if ![2, 4, 8].contains(&r.config.depth)
                    || !(512..=200_000).contains(&r.config.max_work)
                    || r.arms.len() != 4
                    || r.test_total != 64
                    || r.majority_correct > r.test_total
                {
                    return Err(Error::InvalidEncoding);
                }
                for (a, method) in r.arms.iter().zip(credit::Method::ALL) {
                    if a.method != method
                        || a.train_total != 128
                        || a.validation_total != 64
                        || a.test_total != 64
                        || a.train_correct > a.train_total
                        || a.validation_correct > a.validation_total
                        || a.test_correct > a.test_total
                        || a.work > r.config.max_work
                        || a.curve.is_empty()
                        || a.curve.len() > 1025
                        || a.gates.len() != usize::from(r.config.depth - 1) * 4 + 1
                        || a.gates.iter().any(|g| {
                            g.changed_rows > 16
                                || g.layer == 0
                                || g.layer > r.config.depth
                                || g.parents.len() > 4
                        })
                        || a.curve
                            .iter()
                            .any(|p| p.total != 64 || p.correct > 64 || p.work > a.work)
                    {
                        return Err(Error::InvalidEncoding);
                    }
                }
            }
            Data::Algebra(r) => {
                let n = match r.gates {
                    2 => 18,
                    3 => 162,
                    _ => return Err(Error::InvalidEncoding),
                };
                if r.candidates.len() != n
                    || r.fuel > ALGEBRA_FUEL
                    || r.candidates.iter().any(|c| {
                        c.words.len() != usize::from(r.gates)
                            || c.binary_cases > 256
                            || c.ternary_cases > 6561
                            || c.binary_valid
                                != (c.binary_cases == 256 && c.binary_witness.is_none())
                            || c.ternary_valid
                                != (c.ternary_cases == 6561 && c.ternary_witness.is_none())
                    })
                {
                    return Err(Error::InvalidEncoding);
                }
            }
            Data::Geometry(r) => {
                if r.rank != 8
                    || r.allocated != r.nodes.len()
                    || r.nodes.len() > 32
                    || r.nodes.iter().any(|n| {
                        n.recursion > 7
                            || n.before.iter().chain(&n.after).any(|&v| v > 7)
                            || n.children.len() > 8
                    })
                {
                    return Err(Error::InvalidEncoding);
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn original_synthesis_regression() {
        let r = algebra(2, &AtomicBool::new(false), |_, _| {}).unwrap();
        assert_eq!(r.candidates.len(), 18);
        assert_eq!(r.candidates.iter().filter(|c| c.binary_valid).count(), 3);
        assert_eq!(r.candidates.iter().filter(|c| c.ternary_valid).count(), 2);
        assert_eq!(r.fuel, 70_400);
    }
    #[test]
    fn expanded_synthesis_matches_independent_reference() {
        let r = algebra(3, &AtomicBool::new(false), |_, _| {}).unwrap();
        assert_eq!(r.candidates.len(), 162);
        assert_eq!(r.candidates.iter().filter(|c| c.binary_valid).count(), 21);
        assert_eq!(r.candidates.iter().filter(|c| c.ternary_valid).count(), 13);
        assert_eq!(r.fuel, 556_806);
    }
    #[test]
    fn geometry_reads_real_nodes_and_preserves_identity() {
        let r = geometry(&AtomicBool::new(false)).unwrap();
        assert!(r.relocation_ok && r.collision_refused);
        assert_eq!(r.allocated, 3);
        assert_eq!(r.nodes[2].children[0], r.nodes[0].id);
        assert_eq!(
            r.nodes[0].after,
            Word64::from_bytes(r.nodes[0].word.unwrap())
                .coords()
                .digits()
        );
    }
    #[test]
    fn report_roundtrip_and_schema_rejection() {
        let report = Report::new(
            Data::Geometry(geometry(&AtomicBool::new(false)).unwrap()),
            12,
        );
        let encoded = serde_json::to_string(&report).unwrap();
        let mut read: Report = serde_json::from_str(&encoded).unwrap();
        assert_eq!(report, read);
        assert!(read.validate().is_ok());
        read.schema += 1;
        assert!(read.validate().is_err());
    }
}
