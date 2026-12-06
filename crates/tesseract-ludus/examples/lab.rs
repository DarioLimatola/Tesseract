//! Headless entry point for the same experiment functions as the monitor.
use std::sync::atomic::AtomicBool;
use std::time::Instant;
use tesseract_ludus::{credit, lab};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let stop = AtomicBool::new(false);
    let clock = Instant::now();
    let data = match args.first().map(String::as_str) {
        Some("credit") if args.len() == 5 => {
            let config = credit::Config {
                seed: args[1].parse()?,
                depth: args[2].parse()?,
                task: match args[3].as_str() {
                    "parity" => credit::Task::Parity,
                    "composed" => credit::Task::Composed,
                    _ => return Err("task must be parity or composed".into()),
                },
                max_work: args[4].parse()?,
            };
            lab::Data::Credit(credit::run(config, &stop, |_| {}, |_| {})?)
        }
        Some("algebra") if args.len() == 2 => {
            lab::Data::Algebra(lab::algebra(args[1].parse()?, &stop, |_, _| {})?)
        }
        Some("geometry") if args.len() == 1 => lab::Data::Geometry(lab::geometry(&stop)?),
        _ => return Err(
            "usage: lab credit SEED DEPTH parity|composed WORK | lab algebra 2|3 | lab geometry"
                .into(),
        ),
    };
    let report = lab::Report::new(
        data,
        clock.elapsed().as_millis().min(u128::from(u64::MAX)) as u64,
    );
    report.validate()?;
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}
