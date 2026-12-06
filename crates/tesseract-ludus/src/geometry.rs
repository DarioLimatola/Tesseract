//! Bounded sparse composition arena. Semantic links and learned mutations are
//! future layers; relocating a node preserves its persistent identity.
use crate::word::{Coord8, Recursion, Word64};
use crate::{Error, Result};
use std::collections::{BTreeMap, BTreeSet};

/// Global identity within this arena; never reused.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct NodeId(u64);
impl NodeId {
    /// Numeric identity for tracing.
    pub const fn get(self) -> u64 {
        self.0
    }
}
/// Coordinate namespace; worlds can use identical local coordinates.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct SpaceId(pub u64);
/// Identity of one axis schema in this arena.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct SchemaId(u64);
/// Axis identity and local cardinality. A coordinate tile has at most 8 lanes.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct AxisDesc {
    /// Stable axis identity.
    pub id: u64,
    /// Allowed coordinate values are 0..cardinality.
    pub cardinality: u8,
}
/// Coordinate namespace and schema are external to D34's local coordinate.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd)]
pub struct Location {
    /// Scope of this structure.
    pub space: SpaceId,
    /// Schema defines rank and axis identities.
    pub schema: SchemaId,
    /// Local eight-axis coordinate.
    pub coord: Coord8,
    /// Structural recursion, independent of coordinates and rank.
    pub r: Recursion,
}
/// Payload kind is explicit; zero is legitimate data, not a missing child.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Payload {
    /// One atom at r=0.
    Atom(u8),
    /// One D34 word at r=1.
    Word(Word64),
    /// A sparse octal composition, with children in explicit slots.
    Composite([Option<NodeId>; 8]),
}
/// One persistent node, exposed read-only by the arena.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Node {
    location: Location,
    payload: Payload,
}
impl Node {
    /// Current position.
    pub const fn location(&self) -> Location {
        self.location
    }
    /// Immutable payload; composition references may be shared.
    pub const fn payload(&self) -> &Payload {
        &self.payload
    }
}
/// Sparse arena with bounded node and schema counts, deterministic indexing.
/// Limits are counts, not a measured RAM cap. No deletion in this first slice.
#[derive(Clone, Debug)]
pub struct Arena {
    nodes: BTreeMap<NodeId, Node>,
    locations: BTreeMap<Location, NodeId>,
    schemas: BTreeMap<SchemaId, Vec<AxisDesc>>,
    next_node: u64,
    next_schema: u64,
    max_nodes: usize,
    max_schemas: usize,
}
impl Arena {
    /// Empty arena with explicit capacity limits.
    pub fn new(max_nodes: usize, max_schemas: usize) -> Self {
        Self {
            nodes: BTreeMap::new(),
            locations: BTreeMap::new(),
            schemas: BTreeMap::new(),
            next_node: 1,
            next_schema: 1,
            max_nodes,
            max_schemas,
        }
    }
    /// Number of actually allocated nodes.
    pub fn len(&self) -> usize {
        self.nodes.len()
    }
    /// Whether no nodes are allocated.
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }
    /// Create a new immutable schema, rank 0..8, with unique axis identities.
    pub fn create_schema(&mut self, axes: &[AxisDesc]) -> Result<SchemaId> {
        if axes.len() > 8 || axes.iter().any(|a| !(1..=8).contains(&a.cardinality)) {
            return Err(Error::InvalidType);
        }
        let distinct: BTreeSet<_> = axes.iter().map(|a| a.id).collect();
        if distinct.len() != axes.len() {
            return Err(Error::InvalidType);
        }
        if self.schemas.len() >= self.max_schemas {
            return Err(Error::Budget);
        }
        let id = SchemaId(self.next_schema);
        self.next_schema = self.next_schema.checked_add(1).ok_or(Error::Budget)?;
        self.schemas.insert(id, axes.to_vec());
        Ok(id)
    }
    /// Read an axis schema.
    pub fn axes(&self, id: SchemaId) -> Result<&[AxisDesc]> {
        self.schemas
            .get(&id)
            .map(Vec::as_slice)
            .ok_or(Error::InvalidRef)
    }
    fn validate_location(&self, loc: Location) -> Result<()> {
        let axes = self.axes(loc.schema)?;
        for (i, d) in loc.coord.digits().into_iter().enumerate() {
            let cardinality = axes.get(i).map_or(1, |a| a.cardinality);
            if d >= cardinality {
                return Err(Error::InvalidEncoding);
            }
        }
        Ok(())
    }
    fn validate_payload(&self, loc: Location, payload: &Payload) -> Result<()> {
        match payload {
            Payload::Atom(_) if loc.r.get() == 0 => Ok(()),
            // A word's coordinate agrees with its node; relocation updates both.
            Payload::Word(w)
                if loc.r.get() == 1 && w.recursion() == loc.r && w.coords() == loc.coord =>
            {
                Ok(())
            }
            Payload::Composite(children) if loc.r.get() > 0 => {
                for id in children.iter().flatten() {
                    let child = self.get(*id)?;
                    if child.location.space != loc.space
                        || child.location.r.get() + 1 != loc.r.get()
                    {
                        return Err(Error::InvalidType);
                    }
                }
                Ok(())
            }
            _ => Err(Error::InvalidType),
        }
    }
    /// Insert atom, word or composition. Validate before mutating any index.
    pub fn insert(&mut self, loc: Location, payload: Payload) -> Result<NodeId> {
        self.validate_location(loc)?;
        self.validate_payload(loc, &payload)?;
        if self.locations.contains_key(&loc) {
            return Err(Error::Occupied);
        }
        if self.nodes.len() >= self.max_nodes {
            return Err(Error::Budget);
        }
        let id = NodeId(self.next_node);
        self.next_node = self.next_node.checked_add(1).ok_or(Error::Budget)?;
        self.nodes.insert(
            id,
            Node {
                location: loc,
                payload,
            },
        );
        self.locations.insert(loc, id);
        Ok(id)
    }
    /// Resolve a persistent node reference.
    pub fn get(&self, id: NodeId) -> Result<&Node> {
        self.nodes.get(&id).ok_or(Error::InvalidRef)
    }
    /// Resolve a location in a specific space, schema and recursion level.
    pub fn at(&self, loc: Location) -> Option<NodeId> {
        self.locations.get(&loc).copied()
    }
    /// Move a node within its space/schema/r, without redirecting its identity.
    /// Failed validation leaves the arena untouched. Full merge/split deferred.
    pub fn relocate(&mut self, id: NodeId, coord: Coord8) -> Result<()> {
        let node = self.get(id)?;
        let old = node.location;
        let new = Location { coord, ..old };
        if new == old {
            return Ok(());
        }
        self.validate_location(new)?;
        if self.locations.contains_key(&new) {
            return Err(Error::Occupied);
        }
        let new_payload = match &node.payload {
            Payload::Word(w) => Payload::Word(Word64::new(new.r, w.function(), coord, w.value())?),
            p => p.clone(),
        };
        self.validate_payload(new, &new_payload)?;
        let node = self.nodes.get_mut(&id).ok_or(Error::InvalidRef)?;
        node.location = new;
        node.payload = new_payload;
        self.locations.remove(&old);
        self.locations.insert(new, id);
        Ok(())
    }
}
