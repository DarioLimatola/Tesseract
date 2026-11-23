# Neural laboratory, first tranche

## Reproduce

Start from the workspace root. Cargo resolves Monade 0.6.5 from Git revision
`d6e1b8a99b408a288529d059c81551a9135a5ffc`. The Tesseract preservation
point is `7347342eda38a50bc97d9cf57b889f616b00e78a` on upstream main.
The repository license is MIT. The first build requires Git/network access.

```sh
cargo test --workspace --locked --all-features
cargo bench --locked -p tesseract-core
cargo run --release --locked -p tesseract-run --features experimental -- experiment majority-stack
cargo run --release --locked -p tesseract-run --features experimental -- experiment depth
cargo run --release --locked -p tesseract-run --features experimental -- experiment counters
cargo run --release --locked -p tesseract-monitor
```

A successful experimental CLI invocation means the report was generated.
Each depth report separately records its scientific pass/fail criterion.
Scores and model updates are deterministic. Timings and process memory
depend on the build and machine. The monitor opens the original run folders
and TSNP replay files. The new experiments emit JSON from the CLI.

## Interchange and historical compatibility

The engine converts Entity to increasing 64-bit Monade words. Bit zero is
the least significant bit in the first word. Import checks both the physical
Size tag and the slice length. A separate span operation handles geometries
that have no exact Size and supports non-word-aligned reads. Copies through
public Word methods avoid pointer and host-byte-order assumptions. Both
token planes survive exchange, including payload underneath an unknown bit.
Tensor descriptors record named axes, lengths and bit strides. Offsets use
the declared innermost-first coordinate order. There is no mapping from
physical size to neural depth. No Monade arena or generator is modified.

The baseline workspace passed 80 tests. The delivered workspace passed 99
tests with all features enabled, including native monitor headless coverage.
Formatting and Clippy with warnings denied also passed.

The adapter passed six tests at each of the six supported geometries
(2⁷, 4⁴, 8³, 8⁴, 16³ and 8⁵). The two smallest travel as spans.
A separate sweep checked all physical size tags and an example of public
Monade genesis-word exchange. TSNP v1 replay reproduced the same native
monitor frame at 1360 × 900 on the baseline and the candidate.

The original and candidate CLI both scored 100% on the three historical
tasks with seed 1. All 13 snapshot files matched byte for byte and all
47 evaluations matched on every non-timing field. See the
[paired baseline, CPU/RAM and replay evidence](tranche-data/historical.json),
[paired kernel timings](tranche-data/kernels.json), and
[experimental process measurements](tranche-data/experiment-resources.json).
Timings were collected on a shared machine. They describe these runs only.

## Experiments and criteria fixed before scoring

All three suites use the same five seed identifiers (11, 29, 47, 71, 101).
Each suite generates its own task and controls. Training never uses holdout
scores. The JSON records exact denominators, curves and controls so that
means can be reconstructed across seeds.

* **T3, counters.** Learn whether a lane passes its input or inverts it. Each
  link groups eight lanes. One lane per group is withheld from training.
  The two rules are homogeneous inversion and mixed group polarity with one
  exception per group. Training labels have 10% noise. The forecast was
  at least 95% on observed lanes for synaptic i16 and chance accuracy for
  one module-wide counter on the balanced mixed rule. The control with
  homogeneous polarity distinguishes lack of capacity from a broken update.
  Validation and holdout use different payloads but test the same lane rules.
  The withheld lanes measure transfer. Counters report evidence writes,
  link changes, local bit mutations, width promotions and topology changes.
  Model bytes include object layout and owned heap capacity. Allocator
  internals are excluded. Update time for the dense baseline includes the
  cost of driving the historical entity-wide kernel with sparse examples.
* **T4, depth.** Two binary lookup blocks compose a learned hidden bit with a
  learned context-dependent inversion. Only the final output is supervised.
  A single fixed identity anchor sets the arbitrary global sign. Training
  receives 128 connected pairs, validation 64 and holdout 64 disjoint pairs
  from the same two 16-symbol alphabets. At each of five seeds require at
  least 90% holdout, a 20-point margin over hidden freezing and either
  inference ablation, actual bit changes in both blocks, and zero training
  conflicts. The exact GF(2) solver trains independently on the same labels.
* **T4, majority stack.** Two historical ternary units learn a signed
  majority of five bits composed with two context bits. Two additional
  inputs are distractors. Wiring identifies content and context. Signs are
  hidden. A single initially positive hidden-to-output wire allows credit
  to flow. On an output error, the hidden bit receives a correction only
  when flipping it would change the output of the current upper unit.
  Controls see the same initial state, split and 12-epoch budget. Split
  by seven-bit causal pattern before adding distractors, giving 64/32/32
  causal patterns and 256/128/128 physical examples. Criterion: at least
  90% on holdout, a strictly greater than 10-point advantage over hidden
  freezing and actual changes in both layers on at least four of five seeds.
  Report the single ternary and weighted perceptron baselines, as well as
  removing each learned block during inference.

## Interpretation

The parliament retained two objections as executable controls. XOR lookup
composition has an exact shallow algebraic solution. The nested majority
also admits a single weighted threshold: when the two signed context bits
agree, their weights of three dominate the sum of the five content bits.
When they differ, the content majority decides. A credit ablation measures
whether the lower unit learned from final errors in the tested architecture.
It cannot establish that every solver needs a hidden layer.

Adaptive widening is exercised on the homogeneous data at the default
geometry. Unit tests inject boundary values for 32-to-64-bit promotion and
terminal saturation. A natural training run reaching 64 bits, hardware
cache measurements, equal-RAM scaling, decay and normalization comparisons,
four/eight-layer learning, delayed credit, continual learning, topology
growth and live experimental telemetry remain open. This tranche exports
candidate observations. It does not promote an algorithm to Monade or Predatore.

## Measured results at 8⁴ bits

The two-block lookup model predicts all 320 held-out pairs (64 per seed).
The GF(2) reference reaches the same score. Hidden freezing gives 156/320,
and either inference ablation gives 160/320. Both hidden and output tables
changed eight output bits per seed. This establishes reconstruction of new
pairs of familiar primitives for an invertible rule.

| Seed | Ternary stack, correct /128 | Hidden frozen | Single ternary | Weighted perceptron | Hidden / upper parameter changes |
|---:|---:|---:|---:|---:|---:|
| 11 | 75 | 92 | 83 | 128 | 412 / 215 |
| 29 | 111 | 100 | 88 | 119 | 401 / 205 |
| 47 | 86 | 84 | 94 | 128 | 369 / 243 |
| 71 | 115 | 92 | 93 | 108 | 349 / 188 |
| 101 | 93 | 80 | 81 | 128 | 345 / 178 |
| Pooled accuracy | **75.00%** | **70.00%** | **68.59%** | **95.47%** | |

The preregistered ternary criterion failed on every seed. Hidden credit
helped on four runs and hurt on one. Distinct causal patterns, with four
distractor variants each, determine the effective sample size. These are
descriptive results from five synthetic teachers.

| Counter model, mixed rule | Seen lanes, new payloads | Untrained lanes | Model bytes (median) |
|---|---:|---:|---:|
| Identity, frozen | 50.11% | 49.22% | 0 |
| Historical synaptic i16 | 100.00% | 49.22% | 9,792 |
| Module-wide, saturating i16 | 49.99% | 50.08% | 26 |
| Module-wide, adaptive width | 49.99% | 50.08% | 26 |
| Per-link i16 | 87.39% | 88.28% | 1,072 |
| Per-link with local bit mutation | 89.80% | 88.28% | 1,584 |
| Per-link with sparse conflict counters | 99.56% | 88.28% | 66,608 |

On the homogeneous rule the module-wide variants have 100% on both splits.
The adaptive counter promotes to 32 bits there. On the conflicting rule the
module-wide counter attains exactly 50% when pooling seen and untrained
lanes; increased precision cannot encode independent polarities. Link
sharing transfers to untrained lanes through their group. Under noisy
training the sparse exception index expands beyond the dense baseline.

Raw reports: [counter trials](tranche-data/counters.json),
[lookup composition](tranche-data/depth.json), and
[ternary majority](tranche-data/majority-stack.json).
