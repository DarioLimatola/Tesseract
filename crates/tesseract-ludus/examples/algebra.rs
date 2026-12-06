//! W1 first slice: bounded enumeration of two-gate Logos programs.
//! The task X -> X is authored; the candidate expressions are enumerated.
//! This is not a neural, autonomous-goal or general theorem benchmark.
use std::sync::atomic::AtomicBool;
use tesseract_ludus::bits::Bits;
use tesseract_ludus::logos::{Budget, Operand, Primitive, Program, Target, Type, Value, verify};

const FUEL: u64 = 10_000_000;

fn binary_op(op: usize, a: u16, b: u16) -> Operand {
    match op {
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
fn trits(mut n: u32) -> Bits {
    let (mut v, mut k) = (0, 0);
    for i in 0..4 {
        let t = n % 3;
        n /= 3;
        if t != 0 {
            k |= 1 << i;
        }
        if t == 2 {
            v |= 1 << i;
        }
    }
    Bits::new(4, v, k).expect("bounded generator")
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let stop = AtomicBool::new(false);
    let mut budget = Budget::new(FUEL, &stop);
    let (mut tried, mut binary_valid, mut ternary_valid) = (0, 0, 0);
    let names = ["AND", "OR", "XOR"];
    println!("W1 finite synthesis; target X; width 4; two binary gates; 18 candidates.");
    for first in 0..3 {
        for second in 0..3 {
            for arg in 0..2u16 {
                let p = Program::from_ops(
                    1,
                    1,
                    vec![Type::Bits(4); 2],
                    Type::Bits(4),
                    vec![binary_op(first, 0, 1), binary_op(second, 2, arg)],
                    3,
                )?;
                let lib = verify(&[p])?;
                tried += 1;
                let mut counter = None;
                'binary: for x in 0..16 {
                    for y in 0..16 {
                        let a = Value::Bits(Bits::full(4, x)?);
                        let b = Value::Bits(Bits::full(4, y)?);
                        if lib.execute(1, &[a.clone(), b], &mut budget)? != a {
                            counter = Some((x, y));
                            break 'binary;
                        }
                    }
                }
                if let Some((x, y)) = counter {
                    println!(
                        "refuted binary: {}({}(X,Y),{}) witness X={x},Y={y}",
                        names[second],
                        names[first],
                        if arg == 0 { "X" } else { "Y" }
                    );
                    continue;
                }
                binary_valid += 1;
                println!(
                    "verified finite binary 256/256: {}({}(X,Y),{})",
                    names[second],
                    names[first],
                    if arg == 0 { "X" } else { "Y" }
                );
                let mut witness = None;
                'ternary: for x in 0..81 {
                    for y in 0..81 {
                        let a = Value::Bits(trits(x));
                        let b = Value::Bits(trits(y));
                        let out = lib.execute(1, &[a.clone(), b.clone()], &mut budget)?;
                        if out != a {
                            witness = Some((a, b, out));
                            break 'ternary;
                        }
                    }
                }
                if let Some((x, y, out)) = witness {
                    println!("  ternary refutation: {x:?}, {y:?} -> {out:?}");
                } else {
                    ternary_valid += 1;
                    println!("  verified finite ternary 6561/6561");
                }
            }
        }
    }
    println!(
        "candidates={tried} binary_valid={binary_valid} ternary_valid={ternary_valid} fuel_used={}",
        FUEL - budget.remaining()
    );
    Ok(())
}
