# Cognitive foundations — candidate 01

Status: source candidate only. Not compiled or benchmarked in the authoring
runtime. Do not mark the L00, L01, L02 or L03 gates as passed on this basis.
Baseline: `3aca7671bd0f926c339ac2132258294cc2da456a`, Tesseract main.

## Boundaries

The new crate `tesseract-ludus` depends on `tesseract-core` only. Existing
kernel, runner, monitor, task, adapter, CI and replay sources are unchanged.
The workspace/lockfile gain one local package, with no new external package.
The old Monade pin is unchanged. The new D34 representation is independent of
Monade's binary format and has no automatic migration. No float, unsafe code,
external model, file/process/network access or self-modification in the crate.

## Implemented candidate APIs

- `word`: D34 `Word64`, `Coord8`, `Recursion`; 3+5+24+32 bits, explicit wire
  order. Byte 0 = (r << 5) | F; bytes 1..3 = coordinate BE; bytes 4..7 = V LE.
  Function = opcode << 2 | mode. All raw words decode; program validity is
  checked separately. Local coordinates are not global identities.
- `geometry`: rank 0..8 schemas, bounded sparse arena, r=0..7, atom and word
  leaves, up to 8 ordered children at the immediately lower level. Children
  may be shared; cycles are impossible through composition because levels
  decrease. Space IDs separate coordinate namespaces. Stable IDs across
  relocation within one arena. Validation before insert/relocate changes
  indexes. Zero data is not a missing child. This is a count-bounded arena,
  not yet a full allocator/RAM budget or checkpointable mind. No deletion.
- `bits`: 1..64 bit semantic vectors, canonical unknown bits, relevance
  masks, strong Kleene AND/OR/NOT, conservative XOR, permutation, majority
  with unknown ties, comparison coverage; adapter to low lanes of the real
  historical `Token`. This adapter deliberately does not preserve payload
  under unknown or discarded high lanes. Do not use it as a raw serializer.
- `logos`: mode 0 only, append-only typed slots, immutable verified program
  library. LOAD (slot only), BIND (exact bounded role tuple), PERM (lane
  bijection), BUNDLE (homogeneous bit vote), MATCH, AND, CALL (protected OR,
  XOR, NOT, or statically named procedure with exact revision). D34 words
  refer to a bounded typed operand pool. Acyclic call graph, 8-frame bound,
  predecode, slot/type/width/operand checks, shared integer fuel and stop.
  GEN, effects, external LOAD, modes 1..3, indirect CALL, dynamic policies and
  persistent VM state are explicitly not implemented. Unsupported encoded
  instructions fail validation instead of silently behaving as no-ops.
- `examples/algebra.rs`: fixed enumeration of 18 two-gate expressions using
  AND/OR/XOR, both inputs present in the first gate, final gate consumes its
  result and X or Y. Authored target X, independent finite binary validation
  over 16x16 inputs, then ternary recheck over 81x81 inputs. No rewrite law or
  solution injected into the enumerator. Counterexamples printed. This is a
  deterministic reference synthesis task, not autonomous goal generation,
  learned search, a general proof, or evidence of neural cognition.

Program version 1 here is an in-memory schema, not a finished disk codec.
Procedure revisions are checked at static CALL sites; one revision per ID
per library. Arena node IDs have meaning within an arena only. Relocation
updates the coordinate stored in a Word payload; identity references remain
unchanged. No learned semantic equivalence, forward pointers, merge/split,
content interning, COW fork, learned dimensions, persistent metadata or
structural consolidation yet. All these are explicit later work.

## Validation and gate

Run historical baseline before applying the candidate. Keep `Cargo.lock`
locked. After applying, format only the new crate, then test the new crate
and re-run the whole workspace. Compare historical outputs, snapshots and
kernel timing on the same machine before marking L00 complete.

```
cargo fmt -p tesseract-ludus
cargo test --locked -p tesseract-ludus
cargo run --locked --release -p tesseract-ludus --example algebra
cargo test --workspace --locked --all-features
cargo fmt --all -- --check
```

The included integration tests cover D34 golden vectors, 16,384 single-axis
field combinations, 10,000 deterministic raw-word roundtrips, independent
rank and recursion, sparse composition, relocation collision rollback,
capacity, ternary truth tables, 6,561 pairs of four-trit vectors, coverage,
permutation, Token adaptation, CALL, invalid modes/slots/targets, cycle,
depth, fuel and cancellation. The scalar bit reference is not a second VM.
Full L01 needs A/B encoding and size/cost benchmarks; full L02 needs
transaction/fork/merge/split and seeded structural tests; full L03 needs
GEN, world memory, complete reference VM and differential VM tests, plus
serialization and corrupted container tests. Complete before claiming the
first tranche is delivered. The approved plan's ternary denominator 4,096
was an arithmetic typo: two 4-lane ternary vectors have 3^8 = 6,561 pairs.

Future work: close L00 first, then L01–L03; keep the neural credit experiments
and Somnium tracks separate. Do not promote anything to Monade until a
specific measured algorithm passes its preregistered scientific criteria.
