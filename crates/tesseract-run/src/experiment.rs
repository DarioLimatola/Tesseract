//! Emit a versioned record for each paired cohort.

use clap::ValueEnum;
use serde::Serialize;
use std::io::{self, Write};
use std::process::ExitCode;
use tesseract_tasks::{
    depth,
    experimental::{counters, majority_stack},
};

#[derive(Clone, Copy, Serialize, ValueEnum)]
#[serde(rename_all = "kebab-case")]
pub(super) enum Suite {
    Counters,
    Depth,
    MajorityStack,
}

#[derive(Serialize)]
struct Report<T> {
    schema_version: u16,
    status: &'static str,
    suite: Suite,
    generator: &'static str,
    source_fingerprint_blake3: String,
    engine_version: &'static str,
    monade_revision: &'static str,
    entity_bits: usize,
    seeds: Vec<u64>,
    runs: Vec<T>,
}

// Covers the task, the learner, the RNG and their pinned dependency versions.
// Embedded inputs also identify runs launched from a source ZIP without .git.
fn source_fingerprint(suite: Suite) -> String {
    let mut hash = blake3::Hasher::new();
    let (task, learner): (&[u8], &[u8]) = match suite {
        Suite::Counters => (
            include_bytes!("../../tesseract-tasks/src/experimental/counters.rs"),
            include_bytes!("../../tesseract-core/src/counters.rs"),
        ),
        Suite::Depth => (
            include_bytes!("../../tesseract-tasks/src/depth.rs"),
            include_bytes!("../../tesseract-core/src/experimental/depth.rs"),
        ),
        Suite::MajorityStack => (
            include_bytes!("../../tesseract-tasks/src/experimental/majority_stack.rs"),
            include_bytes!("../../tesseract-core/src/unit.rs"),
        ),
    };
    for bytes in [
        task,
        learner,
        include_bytes!("../../tesseract-core/src/counters.rs"),
        include_bytes!("../../tesseract-core/src/entity.rs"),
        include_bytes!("../../tesseract-core/src/rng.rs"),
        include_bytes!("../../../Cargo.lock"),
    ] {
        hash.update(&(bytes.len() as u64).to_le_bytes());
        hash.update(bytes);
    }
    hash.finalize().to_hex().to_string()
}

fn write_report<T: Serialize>(suite: Suite, seeds: &[u64], run: fn(u64) -> T) -> io::Result<()> {
    let report = Report {
        schema_version: 1,
        status: "candidate",
        suite,
        generator: "xoshiro256ss-splitmix64/tesseract-lab-v1",
        source_fingerprint_blake3: source_fingerprint(suite),
        engine_version: tesseract_core::ENGINE_VERSION,
        monade_revision: "d6e1b8a99b408a288529d059c81551a9135a5ffc",
        entity_bits: tesseract_core::BITS,
        seeds: seeds.to_vec(),
        runs: seeds.iter().copied().map(run).collect(),
    };
    let mut stdout = io::BufWriter::new(io::stdout().lock());
    serde_json::to_writer_pretty(&mut stdout, &report)?;
    writeln!(stdout)?;
    stdout.flush()
}

pub(super) fn run(suite: Suite, seeds: &[u64]) -> ExitCode {
    if seeds.is_empty()
        || seeds.iter().collect::<std::collections::HashSet<_>>().len() != seeds.len()
    {
        eprintln!("Supply one or more distinct seeds.");
        return ExitCode::from(2);
    }
    let result = match suite {
        Suite::Counters => write_report(suite, seeds, counters::run),
        Suite::Depth => write_report(suite, seeds, depth::run_depth),
        Suite::MajorityStack => write_report(suite, seeds, majority_stack::run),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("Writing the experiment report failed: {err}");
            ExitCode::from(2)
        }
    }
}
