//! Logos mode 0, pure bounded subset. Word64 encodes opcode and pool index.
//! No GEN, external LOAD, effectful primitive or indirect CALL in this slice.
use crate::bits::{Bits, MatchResult};
use crate::word::{Coord8, Recursion, Word64};
use crate::{Error, Result};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicBool, Ordering};

/// Maximum size of a procedure, signature, operand pool or slot vector.
pub const MAX_ITEMS: usize = 256;
/// Maximum number of procedures in one verified library.
pub const MAX_PROCS: usize = 64;
/// Max call frames; independent of data recursion.
pub const MAX_FRAMES: usize = 8;
/// Version of the protected primitive registry implemented here.
pub const REGISTRY_VERSION: u16 = 1;
/// Schema of this program format.
pub const PROGRAM_SCHEMA: u16 = 1;

/// Primitive calls cannot reference arbitrary host functions.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Primitive {
    /// Boolean OR.
    Or,
    /// Boolean XOR.
    Xor,
    /// Boolean NOT.
    Not,
}
/// Stable procedure identifier, with version checked separately.
pub type ProcId = u32;
/// A slot in SSA-like append-only execution.
pub type Slot = u16;
/// Runtime type; small vectors have explicit width.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Type {
    /// Vector of width 1..64.
    Bits(u8),
    /// Canonical role tuple (at most eight fields).
    Roles,
    /// Comparison counts.
    Match,
}
impl Type {
    fn validate(self) -> Result<()> {
        if let Self::Bits(w) = self {
            Bits::mask(w)?;
        }
        Ok(())
    }
}
/// Canonical exact role binding, not distributed XOR binding.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RoleTuple(BTreeMap<u32, Bits>);
impl RoleTuple {
    /// Empty tuple.
    pub fn empty() -> Self {
        Self(BTreeMap::new())
    }
    /// Retrieve a role without losing its identity.
    pub fn get(&self, role: u32) -> Option<Bits> {
        self.0.get(&role).copied()
    }
    fn bind(mut self, role: u32, bits: Bits) -> Result<Self> {
        if let Some(old) = self.get(role) {
            if old != bits {
                return Err(Error::InvalidType);
            }
        } else {
            if self.0.len() >= 8 {
                return Err(Error::Budget);
            }
            self.0.insert(role, bits);
        }
        Ok(self)
    }
}
/// Runtime data, never decoded as instructions.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Value {
    /// Semantic bits.
    Bits(Bits),
    /// Exact role binding.
    Roles(RoleTuple),
    /// Relevant comparison counts.
    Match(MatchResult),
}
impl Value {
    /// Runtime type.
    pub fn ty(&self) -> Type {
        match self {
            Self::Bits(b) => Type::Bits(b.width()),
            Self::Roles(_) => Type::Roles,
            Self::Match(_) => Type::Match,
        }
    }
}
/// Static CALL target; version must match exactly.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Target {
    /// Protected primitive.
    Primitive(Primitive),
    /// Learned or authored verified procedure.
    Procedure {
        /// ID.
        id: ProcId,
        /// Revision.
        revision: u32,
    },
}
/// Mode-0 operand records; each variant has exactly one opcode.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Operand {
    /// LOAD: copy a previously available slot.
    Load(Slot),
    /// BIND: insert a bit vector under a role, possibly extending a tuple.
    Bind {
        /// Existing tuple or new tuple.
        base: Option<Slot>,
        /// Role identity.
        role: u32,
        /// Bit-vector slot.
        value: Slot,
    },
    /// PERM: bijective lane permutation.
    Perm {
        /// Input vector.
        value: Slot,
        /// Source index per output lane.
        order: Vec<u8>,
    },
    /// BUNDLE: vote over up to eight homogeneous bit vectors.
    Bundle(Vec<Slot>),
    /// MATCH: explicit relevance mask.
    Match {
        /// Left slot.
        a: Slot,
        /// Right slot.
        b: Slot,
        /// Relevant positions.
        relevant: u64,
    },
    /// AND: strong Kleene bitwise operation.
    And(Slot, Slot),
    /// CALL: static protected or composed procedure.
    Call {
        /// Target and revision.
        target: Target,
        /// Argument slots.
        args: Vec<Slot>,
    },
}
impl Operand {
    /// Original Logos opcode. GEN (0) is reserved but not executable yet.
    pub const fn opcode(&self) -> u8 {
        match self {
            Self::Load(_) => 1,
            Self::Bind { .. } => 2,
            Self::Perm { .. } => 3,
            Self::Bundle(_) => 4,
            Self::Match { .. } => 5,
            Self::And(..) => 6,
            Self::Call { .. } => 7,
        }
    }
}
/// Pure procedure. Operand pool and code are untrusted until verified.
#[derive(Clone, Debug)]
pub struct Program {
    /// Schema version.
    pub schema: u16,
    /// Stable program ID.
    pub id: ProcId,
    /// Revision.
    pub revision: u32,
    /// Input slot types.
    pub params: Vec<Type>,
    /// Output type.
    pub output: Type,
    /// Immutable mode-0 operand pool.
    pub pool: Vec<Operand>,
    /// Serialized D34 instruction words.
    pub code: Vec<Word64>,
    /// Returned slot.
    pub result: Slot,
}
impl Program {
    /// Construct mode-0 words with one pool entry per instruction.
    /// Full signature/graph validation still requires `verify`.
    pub fn from_ops(
        id: ProcId,
        revision: u32,
        params: Vec<Type>,
        output: Type,
        pool: Vec<Operand>,
        result: Slot,
    ) -> Result<Self> {
        if pool.len() > MAX_ITEMS || params.len() > MAX_ITEMS {
            return Err(Error::Budget);
        }
        let code = pool
            .iter()
            .enumerate()
            .map(|(i, op)| {
                Word64::new(
                    Recursion::new(1)?,
                    op.opcode() << 2,
                    Coord8::from_packed(i as u32)?,
                    i as u32,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            schema: PROGRAM_SCHEMA,
            id,
            revision,
            params,
            output,
            pool,
            code,
            result,
        })
    }
}

/// Caller-owned fuel budget shared across nested procedure calls.
pub struct Budget<'a> {
    remaining: u64,
    stop: &'a AtomicBool,
}
impl<'a> Budget<'a> {
    /// Create a budget; one unit per instruction plus lane scans as specified.
    pub const fn new(fuel: u64, stop: &'a AtomicBool) -> Self {
        Self {
            remaining: fuel,
            stop,
        }
    }
    /// Fuel remaining (not wall-clock time or RAM).
    pub const fn remaining(&self) -> u64 {
        self.remaining
    }
    fn charge(&mut self, amount: u64) -> Result<()> {
        if self.stop.load(Ordering::Relaxed) {
            return Err(Error::Cancelled);
        }
        self.remaining = self.remaining.checked_sub(amount).ok_or(Error::Budget)?;
        Ok(())
    }
}
#[derive(Clone, Debug)]
struct Decoded {
    params: Vec<Type>,
    output: Type,
    ops: Vec<Operand>,
    result: Slot,
}
/// A library whose instructions, slots, signatures and call graph were verified.
/// The owned predecoded representation cannot be mutated by callers.
#[derive(Debug)]
pub struct VerifiedLibrary {
    programs: BTreeMap<ProcId, Decoded>,
}

fn slot(types: &[Type], s: Slot) -> Result<Type> {
    types.get(usize::from(s)).copied().ok_or(Error::InvalidRef)
}
fn bit_width(types: &[Type], s: Slot) -> Result<u8> {
    match slot(types, s)? {
        Type::Bits(w) => Ok(w),
        _ => Err(Error::InvalidType),
    }
}
fn equal_bits(types: &[Type], a: Slot, b: Slot) -> Result<u8> {
    let w = bit_width(types, a)?;
    if bit_width(types, b)? == w {
        Ok(w)
    } else {
        Err(Error::InvalidType)
    }
}
fn primitive_type(p: Primitive, args: &[Slot], types: &[Type]) -> Result<Type> {
    match (p, args) {
        (Primitive::Not, [a]) => Ok(Type::Bits(bit_width(types, *a)?)),
        (Primitive::Or | Primitive::Xor, [a, b]) => Ok(Type::Bits(equal_bits(types, *a, *b)?)),
        _ => Err(Error::InvalidType),
    }
}
fn operand_type(
    op: &Operand,
    types: &[Type],
    programs: &BTreeMap<ProcId, &Program>,
) -> Result<Type> {
    match op {
        Operand::Load(s) => slot(types, *s),
        Operand::Bind { base, value, .. } => {
            bit_width(types, *value)?;
            if let Some(b) = base {
                if slot(types, *b)? != Type::Roles {
                    return Err(Error::InvalidType);
                }
            }
            Ok(Type::Roles)
        }
        Operand::Perm { value, order } => {
            let w = bit_width(types, *value)?;
            Bits::verify_permutation(w, order)?;
            Ok(Type::Bits(w))
        }
        Operand::Bundle(args) => {
            if args.is_empty() || args.len() > 8 {
                return Err(Error::InvalidType);
            }
            let w = bit_width(types, args[0])?;
            for &a in args {
                if bit_width(types, a)? != w {
                    return Err(Error::InvalidType);
                }
            }
            Ok(Type::Bits(w))
        }
        Operand::Match { a, b, relevant } => {
            let w = equal_bits(types, *a, *b)?;
            if *relevant & !Bits::mask(w)? != 0 {
                return Err(Error::InvalidEncoding);
            }
            Ok(Type::Match)
        }
        Operand::And(a, b) => Ok(Type::Bits(equal_bits(types, *a, *b)?)),
        Operand::Call {
            target: Target::Primitive(p),
            args,
        } => primitive_type(*p, args, types),
        Operand::Call {
            target: Target::Procedure { id, revision },
            args,
        } => {
            let target = programs.get(id).ok_or(Error::InvalidRef)?;
            if target.revision != *revision {
                return Err(Error::InvalidRef);
            }
            if args.len() != target.params.len() {
                return Err(Error::InvalidType);
            }
            for (&a, &t) in args.iter().zip(&target.params) {
                if slot(types, a)? != t {
                    return Err(Error::InvalidType);
                }
            }
            Ok(target.output)
        }
    }
}
fn depth(
    id: ProcId,
    library: &BTreeMap<ProcId, Decoded>,
    visiting: &mut BTreeSet<ProcId>,
    memo: &mut BTreeMap<ProcId, usize>,
) -> Result<usize> {
    if let Some(&d) = memo.get(&id) {
        return Ok(d);
    }
    if visiting.len() >= MAX_FRAMES || !visiting.insert(id) {
        return Err(Error::Cycle);
    }
    let p = library.get(&id).ok_or(Error::InvalidRef)?;
    let mut d = 1;
    for op in &p.ops {
        if let Operand::Call {
            target: Target::Procedure { id: child, .. },
            ..
        } = op
        {
            d = d.max(1 + depth(*child, library, visiting, memo)?);
            if d > MAX_FRAMES {
                return Err(Error::Cycle);
            }
        }
    }
    visiting.remove(&id);
    memo.insert(id, d);
    Ok(d)
}
/// Verify and predecode all procedures. Unsupported modes/opcodes are rejected.
pub fn verify(programs: &[Program]) -> Result<VerifiedLibrary> {
    if programs.is_empty() || programs.len() > MAX_PROCS {
        return Err(Error::Budget);
    }
    let mut refs = BTreeMap::new();
    for p in programs {
        if p.schema != PROGRAM_SCHEMA || refs.insert(p.id, p).is_some() {
            return Err(Error::InvalidEncoding);
        }
        if p.params.len().saturating_add(p.code.len()) > MAX_ITEMS || p.pool.len() > MAX_ITEMS {
            return Err(Error::Budget);
        }
        for t in p.params.iter().copied().chain(std::iter::once(p.output)) {
            t.validate()?;
        }
        // Bound even unused records before any clone. No arbitrary-size pools.
        for record in &p.pool {
            let n = match record {
                Operand::Perm { order, .. } => order.len(),
                Operand::Bundle(args) | Operand::Call { args, .. } => args.len(),
                _ => 0,
            };
            if n > MAX_ITEMS {
                return Err(Error::Budget);
            }
        }
    }
    let mut compiled = BTreeMap::new();
    for p in programs {
        let mut types = p.params.clone();
        let mut ops = Vec::with_capacity(p.code.len());
        let mut locations = BTreeSet::new();
        for w in &p.code {
            if w.recursion().get() != 1 || !locations.insert(w.coords()) {
                return Err(Error::InvalidEncoding);
            }
            if w.mode() != 0 || w.opcode() == 0 {
                return Err(Error::Unsupported);
            }
            let op = p.pool.get(w.value() as usize).ok_or(Error::InvalidRef)?;
            if op.opcode() != w.opcode() {
                return Err(Error::InvalidEncoding);
            }
            let output_type = operand_type(op, &types, &refs)?;
            types.push(output_type);
            ops.push(op.clone());
        }
        if slot(&types, p.result)? != p.output {
            return Err(Error::InvalidType);
        }
        compiled.insert(
            p.id,
            Decoded {
                params: p.params.clone(),
                output: p.output,
                ops,
                result: p.result,
            },
        );
    }
    let mut memo = BTreeMap::new();
    for id in compiled.keys() {
        depth(*id, &compiled, &mut BTreeSet::new(), &mut memo)?;
    }
    Ok(VerifiedLibrary { programs: compiled })
}

fn read(values: &[Value], s: Slot) -> Result<&Value> {
    values.get(usize::from(s)).ok_or(Error::InvalidRef)
}
fn bits(values: &[Value], s: Slot) -> Result<Bits> {
    match read(values, s)? {
        Value::Bits(b) => Ok(*b),
        _ => Err(Error::InvalidType),
    }
}
impl VerifiedLibrary {
    /// Execute a pure verified procedure. Fuel and stop token apply to all calls.
    /// No state is committed, even when execution fails partway through.
    pub fn execute(&self, id: ProcId, args: &[Value], budget: &mut Budget<'_>) -> Result<Value> {
        self.run(id, args, budget, 1)
    }
    fn run(
        &self,
        id: ProcId,
        args: &[Value],
        budget: &mut Budget<'_>,
        frame: usize,
    ) -> Result<Value> {
        if frame > MAX_FRAMES {
            return Err(Error::Cycle);
        }
        let p = self.programs.get(&id).ok_or(Error::InvalidRef)?;
        if args.len() != p.params.len() || args.iter().zip(&p.params).any(|(v, t)| v.ty() != *t) {
            return Err(Error::InvalidType);
        }
        // Charge entry and argument copies before allocating the slot vector.
        budget.charge(1 + args.len() as u64)?;
        let mut values = Vec::with_capacity(args.len() + p.ops.len());
        values.extend_from_slice(args);
        for op in &p.ops {
            budget.charge(1)?;
            let value = match op {
                Operand::Load(s) => read(&values, *s)?.clone(),
                Operand::And(a, b) => Value::Bits(bits(&values, *a)?.and(bits(&values, *b)?)?),
                Operand::Bind { base, role, value } => {
                    let tuple = match base {
                        Some(s) => match read(&values, *s)? {
                            Value::Roles(t) => t.clone(),
                            _ => return Err(Error::InvalidType),
                        },
                        None => RoleTuple::empty(),
                    };
                    Value::Roles(tuple.bind(*role, bits(&values, *value)?)?)
                }
                Operand::Perm { value, order } => {
                    budget.charge(order.len() as u64)?;
                    Value::Bits(bits(&values, *value)?.permute(order)?)
                }
                Operand::Bundle(args) => {
                    let first = *args.first().ok_or(Error::InvalidType)?;
                    budget.charge(u64::from(bits(&values, first)?.width()) * args.len() as u64)?;
                    let data = args
                        .iter()
                        .map(|&s| bits(&values, s))
                        .collect::<Result<Vec<_>>>()?;
                    Value::Bits(Bits::bundle(&data)?)
                }
                Operand::Match { a, b, relevant } => {
                    Value::Match(bits(&values, *a)?.compare(bits(&values, *b)?, *relevant)?)
                }
                Operand::Call {
                    target: Target::Primitive(p),
                    args,
                } => {
                    let b = match (p, args.as_slice()) {
                        (Primitive::Not, [a]) => bits(&values, *a)?.negate(),
                        (Primitive::Or, [a, b]) => bits(&values, *a)?.or(bits(&values, *b)?)?,
                        (Primitive::Xor, [a, b]) => bits(&values, *a)?.xor(bits(&values, *b)?)?,
                        _ => return Err(Error::InvalidType),
                    };
                    Value::Bits(b)
                }
                Operand::Call {
                    target: Target::Procedure { id, .. },
                    args,
                } => {
                    budget.charge(args.len() as u64)?;
                    let arguments = args
                        .iter()
                        .map(|&s| read(&values, s).cloned())
                        .collect::<Result<Vec<_>>>()?;
                    self.run(*id, &arguments, budget, frame + 1)?
                }
            };
            values.push(value);
        }
        let value = read(&values, p.result)?.clone();
        if value.ty() != p.output {
            return Err(Error::InvalidType);
        }
        budget.charge(0)?;
        Ok(value)
    }
}
