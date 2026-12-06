# Tesseract — Tranche 02: Cognitive Lab and discrete credit pilot

Status: experimental candidate, not a released or scientifically validated engine.
Base: `2d1efe67c0cedfc690256380c288b5f59852fb3f` (`ludus_foundation`, 2026-12-06).

## Decisions and scope

D1–D34 remain approved. This change starts the L04 investigation and extends the
L03 finite-synthesis harness, plus an additive observer of real experiments.
Historical `tesseract-core`, codecs, tasks, runner, MonitorApp and historical
chart sources are unchanged. The monitor shell gains a second page; the old
page remains the default. No Monade changes, checkpoint conversion or transfer.

The pilot is a different small binary truth-table network, **not** an extension
of the old ternary stack and **not** a solved D26. It intentionally isolates the
causal question before implementing credit in the historical UnitModel. The
experiment uses local integer evidence per batch and row flips; not the historic
per-link counter/hysteresis system. Full descendant-only cache, dormant neurons,
recurrence, delayed credit, neurogenesis, network growth, and abstraction are
not implemented here. Failed results are valuable and must be retained.

## Neural-credit preregistration (pilot, not full L04)

- Tasks: eight-input parity; XOR of pairwise AND, OR, XOR, XNOR. Both balanced
  and realizable at depths 2, 4 and 8. Representability witness is an oracle/test
  only; it is not supplied to the learner. Input pattern and binary target only.
- Architecture: four two-input gates per hidden layer, with deterministic
  pair wiring, one four-input output gate. Gate parameters are Boolean truth
  tables with 4 or 16 bits. Depth counts the output layer, independently of
  geometric rank and data recursion. The same topology/init is used by all arms.
- For every task/seed: exhaustive universe of 256 inputs, stratified split by
  exact input pattern, 128 train / 64 validation / 64 test. No repeated patterns
  across partitions. Separate RNG streams for split, initialization, batch and
  candidate proposal. Batch size 16. Test scored only after choosing the highest
  validation checkpoint (earlier on tie). Best-checkpoint validation is not
  evidence of transfer; sealed score is separate.
- Controls: (1) output-only with frozen hidden gates; (2) random one-row change;
  (3) counterfactual single-gate interventions on misclassified train cases;
  (4) same plus up to two joint interventions when no sampled hidden single
  intervention helps. At most eight single-gate trials per erroneous example.
  Local evidence is the original activated input row of the candidate gate.
  Joint evidence is not added from single effects. Actual parameter changes are
  separately evaluated on the batch and committed only on strict improvement.
  The program does not assume that a counterfactual activation can be reproduced
  by a parameter update. The batch-best candidate is selected by train score.
- Cap 60,000 full-network forwards per arm for default and cohort; range
  512–200,000, plus a shared safety ceiling of 1024 training rounds. All forward
  calls including counterfactuals, batch evaluation, validation and final train/
  test scoring are counted. Stop before a round that cannot finish at its maximum
  cost. The caps are equal, actual consumed work/rounds can differ; costs of
  proposal bookkeeping and report rendering are not gate evaluations. Same
  depth comparison only; gate evaluation count also reported. Total elapsed time
  is runner wall time, not CPU time. No RAM claim.
- Pilot cohort seeds: 11,29,47,71,101; both tasks and all three depths, four arms
  each (30 paired runs, 120 arms). Default script one seed across six cases.
- Predeclared signal worth pursuing: >=90% test and >=10 percentage points over
  frozen in >=4/5 seeds for a fixed task/depth, plus comparison with random at
  similar actual work and changes in hidden gates. This is not sufficient for
  L04: still need the old sensitivity method, weighted perceptron/solver,
  delayed credit, additional tasks and replication; a single pilot is not a gate.
- Negative results: report as-is; no threshold tuning, seed substitution or
  selection on test. Finite teacher tasks and topology are authored. A Boolean
  LUT reaching parity does not prove broad intelligence or deep credit.

## Logos and geometry observations

Two-gate grammar: original 18 expressions. Three-gate grammar: 162 expressions,
third gate can reference X, Y, or first intermediate. Each program is created
with `Program::from_ops`, verified and executed by the existing Logos interpreter.
All binary pairs (256) for width four; ternary pairs (6561) for binary survivors;
first counterexample stops that domain. Store actual instruction words (not the
external operand pool), witnesses, evaluated counts and interpreter fuel.
Independent Python oracle expects (3 binary, 2 ternary, 70400 fuel) and (21,13,
556806). These are expected results until actual Rust execution. This is
bounded synthesis of an authored goal, not autonomous curiosity or Somnium.

Geometry uses the existing real Arena: create an eight-axis schema, insert two
D34 words and a sparse parent, refuse a colliding relocation, move a word while
preserving NodeId and parent references. Report actual coordinates, child slots
and encoded words. This is a diagnostic of existing structure capabilities, not
learned dimension creation/fusion/splitting. GEN effects remain unsupported.

## Monitor and persistence

`Cognitive Lab` page has Neural credit, Logos synthesis and Sparse geometry.
Workers run the same pure functions as `examples/lab.rs`. The UI observes bounded
messages and measured data, renders validation vs counted forward work, held-out
scores and denominators, actual truth tables, procedure evidence and coordinate
projections. No synthetic scores or second engine. Stop uses AtomicBool; partial
runs are labelled and not saved as completed reports. Historic and cognitive
runs cannot be started concurrently through the two pages. No report metrics
write to a learned model. No claim of zero telemetry wall-clock overhead.

JSON reports are versioned, saved in a separate directory (`runs/cognitive-lab`
by default); explicit `--lab-reports` selects a directory of completed reports.
The report contains task/depth/seed/cap, per-arm scores/curves/parameter tables,
actual Logos evidence or arena nodes, base revision, implementation ID, elapsed
wall time. Complete reports can be replayed as observations. File reads are
bounded (8 MiB), parsed and shape-checked, not cryptographic authenticity checks.
Files use a unique time/process/counter name and temp-write/sync/rename. This is
report persistence, not persistent cognitive memory, atomic mind checkpoints or
neural training resume. No actual GUI screenshot or hardware benchmark has been
produced in the preparation environment.

## Commands (from workspace root)

```powershell
cargo fmt -p tesseract-ludus -p tesseract-monitor
cargo test --workspace --locked --all-features
cargo run --release --locked -p tesseract-ludus --example lab -- credit 11 4 parity 60000
cargo run --release --locked -p tesseract-ludus --example lab -- algebra 3
cargo run --release --locked -p tesseract-ludus --example lab -- geometry
cargo run --release --locked -p tesseract-monitor -- --cognitive
```

The script applies only to the exact base commit on a clean checkout, makes a
local experimental branch, formats, compiles, runs all workspace tests, checks
both Logos references and geometry, runs the credit pilot, and writes JSON/CSV.
`-Cohort` expands seeds; `-Legacy` repeats historical experiments; `-Kernels`
repeats microbenchmarks; `-OpenMonitor` opens the report directory. None of these
automatically promotes the candidate or pushes to GitHub. All dependencies used
by the new serialization code are already present in the existing lockfile.

## Further work

Resolve compilation/UI issues first, compare pilot controls, inspect hidden row
changes. If useful, adapt to the existing ternary UnitModel; if not, examine
credit/optimization failure and try a simpler candidate. GEN transactional world
semantics, real learned dimension split/merge, stable archive/checkpoints, general
Ludus goal generation, neural ranking, Somnium and Reflectio remain open.
