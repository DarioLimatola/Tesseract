//! Candidate L01–L03 unit and adversarial tests. Not full scientific gates.
use std::sync::atomic::AtomicBool;
use tesseract_ludus::Error;
use tesseract_ludus::bits::Bits;
use tesseract_ludus::geometry::{Arena, AxisDesc, Location, Payload, SpaceId};
use tesseract_ludus::logos::{Budget, Operand, Primitive, Program, Target, Type, Value, verify};
use tesseract_ludus::word::{Coord8, Recursion, Word64};

fn r(n: u8) -> Recursion {
    Recursion::new(n).unwrap()
}
fn c(d: [u8; 8]) -> Coord8 {
    Coord8::new(d).unwrap()
}
fn v(w: u8, value: u64) -> Value {
    Value::Bits(Bits::full(w, value).unwrap())
}

#[test]
fn d34_golden() {
    assert_eq!(
        Word64::new(r(1), 27, Coord8::ZERO, 255).unwrap().to_bytes(),
        [0x3b, 0, 0, 0, 255, 0, 0, 0]
    );
    assert_eq!(
        Word64::new(r(7), 31, c([7; 8]), u32::MAX)
            .unwrap()
            .to_bytes(),
        [255; 8]
    );
    assert_eq!(
        Word64::new(r(1), 0, c([0, 1, 2, 3, 4, 5, 6, 7]), 0x01020304)
            .unwrap()
            .to_bytes(),
        [0x20, 0x05, 0x39, 0x77, 4, 3, 2, 1]
    );
    assert_eq!(std::mem::size_of::<Word64>(), 8);
}
#[test]
fn d34_independent_fields_and_invalid() {
    for axis in 0..8 {
        for digit in 0..8 {
            for level in 0..8 {
                for function in 0..32 {
                    let mut d = [0; 8];
                    d[axis] = digit;
                    let w = Word64::new(r(level), function, c(d), 0xfedcba98).unwrap();
                    let x = Word64::from_bytes(w.to_bytes());
                    assert_eq!(x.coords().digits(), d);
                    assert_eq!(x.recursion().get(), level);
                    assert_eq!(x.function(), function);
                    assert_eq!(x.value(), 0xfedcba98);
                    assert_eq!(x.opcode(), function >> 2);
                    assert_eq!(x.mode(), function & 3);
                }
            }
        }
    }
    assert_eq!(Coord8::new([8; 8]), Err(Error::InvalidEncoding));
    assert_eq!(Coord8::from_packed(1 << 24), Err(Error::InvalidEncoding));
    assert_eq!(Recursion::new(8), Err(Error::InvalidEncoding));
    assert_eq!(
        Word64::new(r(0), 32, Coord8::ZERO, 0),
        Err(Error::InvalidEncoding)
    );
}
#[test]
fn d34_seeded_raw_roundtrip() {
    let mut x = 0x123456789abcdef0u64;
    for _ in 0..10_000 {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        let w = Word64::from_bytes(x.to_le_bytes());
        let rebuilt = Word64::new(w.recursion(), w.function(), w.coords(), w.value()).unwrap();
        assert_eq!(w, rebuilt);
    }
}
#[test]
fn geometry_sparse_depth_and_independent_axes() {
    let mut arena = Arena::new(10, 2);
    let axes: Vec<_> = (0..8).map(|id| AxisDesc { id, cardinality: 8 }).collect();
    let schema = arena.create_schema(&axes).unwrap();
    let loc = Location {
        space: SpaceId(1),
        schema,
        coord: c([7; 8]),
        r: r(0),
    };
    let atom = arena.insert(loc, Payload::Atom(0)).unwrap();
    let mut child = atom;
    for level in 1..8 {
        let mut children = [None; 8];
        children[7] = Some(child);
        child = arena
            .insert(
                Location { r: r(level), ..loc },
                Payload::Composite(children),
            )
            .unwrap();
    }
    assert_eq!(arena.len(), 8);
    assert_eq!(arena.get(child).unwrap().location().r.get(), 7);
    assert_eq!(arena.get(atom).unwrap().payload(), &Payload::Atom(0));
    assert_eq!(
        arena.insert(
            Location {
                r: r(1),
                space: SpaceId(2),
                ..loc
            },
            Payload::Composite([Some(atom); 8])
        ),
        Err(Error::InvalidType)
    );
    assert_eq!(
        arena.insert(
            Location {
                r: r(2),
                coord: Coord8::ZERO,
                ..loc
            },
            Payload::Composite([Some(atom); 8])
        ),
        Err(Error::InvalidType)
    );
    assert_eq!(arena.len(), 8);
}
#[test]
fn geometry_relocation_collision_and_scope() {
    let mut arena = Arena::new(3, 1);
    let schema = arena
        .create_schema(&[AxisDesc {
            id: 1,
            cardinality: 3,
        }])
        .unwrap();
    let loc = Location {
        space: SpaceId(1),
        schema,
        coord: Coord8::ZERO,
        r: r(1),
    };
    let word = Word64::new(r(1), 5, loc.coord, 17).unwrap();
    let a = arena.insert(loc, Payload::Word(word)).unwrap();
    let pos = c([1, 0, 0, 0, 0, 0, 0, 0]);
    let other = Location { coord: pos, ..loc };
    let b = arena
        .insert(other, Payload::Word(Word64::new(r(1), 5, pos, 23).unwrap()))
        .unwrap();
    assert_eq!(arena.relocate(a, pos), Err(Error::Occupied));
    assert_eq!(arena.at(loc), Some(a));
    assert_eq!(arena.at(other), Some(b));
    let dest = c([2, 0, 0, 0, 0, 0, 0, 0]);
    arena.relocate(a, dest).unwrap();
    assert_eq!(arena.at(loc), None);
    assert_eq!(arena.at(Location { coord: dest, ..loc }), Some(a));
    assert_eq!(
        arena.get(a).unwrap().payload(),
        &Payload::Word(Word64::new(r(1), 5, dest, 17).unwrap())
    );
    assert_eq!(
        arena.relocate(a, c([0, 1, 0, 0, 0, 0, 0, 0])),
        Err(Error::InvalidEncoding)
    );
    arena
        .insert(
            Location {
                space: SpaceId(2),
                ..other
            },
            Payload::Word(Word64::new(r(1), 5, pos, 23).unwrap()),
        )
        .unwrap();
    assert_eq!(arena.insert(loc, Payload::Word(word)), Err(Error::Budget));
}
#[test]
fn geometry_rank_0_through_8_and_schema_limits() {
    let mut arena = Arena::new(9, 9);
    for rank in 0..=8 {
        let axes: Vec<_> = (0..rank)
            .map(|id| AxisDesc {
                id: id as u64,
                cardinality: 8,
            })
            .collect();
        let s = arena.create_schema(&axes).unwrap();
        let mut d = [0; 8];
        d[..rank].fill(7);
        let loc = Location {
            space: SpaceId(0),
            schema: s,
            coord: c(d),
            r: r(0),
        };
        arena.insert(loc, Payload::Atom(0)).unwrap();
        if rank < 8 {
            d[rank] = 1;
            assert_eq!(
                arena.insert(Location { coord: c(d), ..loc }, Payload::Atom(0)),
                Err(Error::InvalidEncoding)
            );
        }
    }
    assert_eq!(arena.create_schema(&[]), Err(Error::Budget));
    assert_eq!(
        arena.create_schema(&[AxisDesc {
            id: 1,
            cardinality: 0
        }]),
        Err(Error::InvalidType)
    );
}

// Independent, scalar ternary reference. -1 unknown, 0 false, 1 true.
fn ternary(t: i8) -> Bits {
    Bits::new(1, u64::from(t == 1), u64::from(t != -1)).unwrap()
}
fn and_ref(a: i8, b: i8) -> i8 {
    if a == 0 || b == 0 {
        0
    } else if a == 1 && b == 1 {
        1
    } else {
        -1
    }
}
fn or_ref(a: i8, b: i8) -> i8 {
    if a == 1 || b == 1 {
        1
    } else if a == 0 && b == 0 {
        0
    } else {
        -1
    }
}
fn xor_ref(a: i8, b: i8) -> i8 {
    if a < 0 || b < 0 {
        -1
    } else {
        if a != b { 1 } else { 0 }
    }
}
#[test]
fn truth_tables() {
    for a in -1..=1 {
        let x = ternary(a);
        assert_eq!(x.negate(), ternary(if a < 0 { -1 } else { 1 - a }));
        for b in -1..=1 {
            let y = ternary(b);
            assert_eq!(x.and(y).unwrap(), ternary(and_ref(a, b)));
            assert_eq!(x.or(y).unwrap(), ternary(or_ref(a, b)));
            assert_eq!(x.xor(y).unwrap(), ternary(xor_ref(a, b)));
        }
    }
}
fn four_trits(mut n: usize) -> ([i8; 4], Bits) {
    let mut trits = [0; 4];
    let (mut value, mut known) = (0, 0);
    for (i, t) in trits.iter_mut().enumerate() {
        *t = (n % 3) as i8 - 1;
        n /= 3;
        if *t >= 0 {
            known |= 1 << i;
        }
        if *t == 1 {
            value |= 1 << i;
        }
    }
    (trits, Bits::new(4, value, known).unwrap())
}
#[test]
fn differential_all_four_bit_ternary_pairs() {
    for a in 0..81 {
        for b in 0..81 {
            let (ta, x) = four_trits(a);
            let (tb, y) = four_trits(b);
            for (z, f) in [
                (x.and(y).unwrap(), and_ref as fn(i8, i8) -> i8),
                (x.or(y).unwrap(), or_ref),
                (x.xor(y).unwrap(), xor_ref),
            ] {
                let (mut val, mut known) = (0, 0);
                for i in 0..4 {
                    let t = f(ta[i], tb[i]);
                    if t >= 0 {
                        known |= 1 << i;
                    }
                    if t == 1 {
                        val |= 1 << i;
                    }
                }
                assert_eq!(z, Bits::new(4, val, known).unwrap());
            }
        }
    }
}
#[test]
fn coverage_bundle_perm_and_token_adapter() {
    let x = Bits::new(4, 0b1001, 0b1011).unwrap();
    let y = Bits::new(4, 0b0000, 0).unwrap();
    assert_eq!(x.compare(y, 15).unwrap().equality(), None);
    assert_eq!(x.compare(x, 15).unwrap().equality(), None);
    assert_eq!(x.compare(x, 0b1011).unwrap().equality(), Some(true));
    assert_eq!(x.compare(x, 0).unwrap().equality(), None);
    assert_eq!(x.compare(x.negate(), 15).unwrap().equality(), Some(false));
    assert_eq!(Bits::bundle(&[x, x.negate()]).unwrap(), y);
    assert_eq!(Bits::bundle(&[x, y]).unwrap(), x);
    assert_eq!(
        x.permute(&[3, 2, 1, 0])
            .unwrap()
            .permute(&[3, 2, 1, 0])
            .unwrap(),
        x
    );
    assert_eq!(x.permute(&[0, 0, 1, 2]), Err(Error::InvalidEncoding));
    assert_eq!(Bits::from_token(4, &x.to_token()).unwrap(), x);
    assert_eq!(x.to_token().known.count_ones(), 3);
    assert_eq!(Bits::full(65, 0), Err(Error::InvalidType));
    assert_eq!(Bits::new(4, 16, 15), Err(Error::InvalidEncoding));
}
fn proc(id: u32, ops: Vec<Operand>, result: u16) -> Program {
    Program::from_ops(id, 1, vec![Type::Bits(4); 2], Type::Bits(4), ops, result).unwrap()
}
fn call(id: u32, args: Vec<u16>) -> Operand {
    Operand::Call {
        target: Target::Procedure { id, revision: 1 },
        args,
    }
}
fn xor(a: u16, b: u16) -> Operand {
    Operand::Call {
        target: Target::Primitive(Primitive::Xor),
        args: vec![a, b],
    }
}
#[test]
fn logos_verified_composition_and_unknowns() {
    let lib = verify(&[
        proc(1, vec![xor(0, 1)], 2),
        proc(2, vec![call(1, vec![0, 1]), call(1, vec![2, 1])], 3),
    ])
    .unwrap();
    let stop = AtomicBool::new(false);
    let mut fuel = Budget::new(10_000, &stop);
    for a in 0..16 {
        for b in 0..16 {
            assert_eq!(
                lib.execute(2, &[v(4, a), v(4, b)], &mut fuel).unwrap(),
                v(4, a)
            );
        }
    }
    let unknown = Value::Bits(Bits::new(4, 0, 0).unwrap());
    assert_eq!(
        lib.execute(2, &[v(4, 15), unknown.clone()], &mut fuel)
            .unwrap(),
        unknown
    );
}
#[test]
fn logos_rejects_bad_encoding_slots_modes_and_calls() {
    assert!(matches!(
        verify(&[proc(1, vec![xor(2, 1)], 2)]),
        Err(Error::InvalidRef)
    ));
    assert!(matches!(
        verify(&[proc(1, vec![call(1, vec![0, 1])], 2)]),
        Err(Error::Cycle)
    ));
    assert!(matches!(
        verify(&[
            proc(1, vec![call(2, vec![0, 1])], 2),
            proc(2, vec![call(1, vec![0, 1])], 2)
        ]),
        Err(Error::Cycle)
    ));
    assert!(matches!(
        verify(&[proc(1, vec![call(99, vec![0, 1])], 2)]),
        Err(Error::InvalidRef)
    ));
    let mut p = proc(1, vec![xor(0, 1)], 2);
    p.code[0] = Word64::new(r(1), 7 << 2, Coord8::ZERO, 999).unwrap();
    assert!(matches!(verify(&[p.clone()]), Err(Error::InvalidRef)));
    p.code[0] = Word64::new(r(1), (7 << 2) | 1, Coord8::ZERO, 0).unwrap();
    assert!(matches!(verify(&[p.clone()]), Err(Error::Unsupported)));
    p.code[0] = Word64::new(r(1), 6 << 2, Coord8::ZERO, 0).unwrap();
    assert!(matches!(verify(&[p.clone()]), Err(Error::InvalidEncoding)));
    p.code[0] = Word64::new(r(1), 0, Coord8::ZERO, 0).unwrap();
    assert!(matches!(verify(&[p]), Err(Error::Unsupported)));
}
#[test]
fn logos_call_depth_fuel_stop_and_type_checks() {
    let mut chain = vec![proc(1, vec![xor(0, 1)], 2)];
    for id in 2..=8 {
        chain.push(proc(id, vec![call(id - 1, vec![0, 1])], 2));
    }
    let lib = verify(&chain).unwrap();
    let stop = AtomicBool::new(false);
    assert_eq!(
        lib.execute(8, &[v(4, 1), v(4, 3)], &mut Budget::new(200, &stop))
            .unwrap(),
        v(4, 2)
    );
    assert_eq!(
        lib.execute(8, &[v(4, 1), v(4, 3)], &mut Budget::new(1, &stop)),
        Err(Error::Budget)
    );
    assert_eq!(
        lib.execute(8, &[v(3, 1), v(4, 3)], &mut Budget::new(200, &stop)),
        Err(Error::InvalidType)
    );
    let stopped = AtomicBool::new(true);
    assert_eq!(
        lib.execute(8, &[v(4, 1), v(4, 3)], &mut Budget::new(200, &stopped)),
        Err(Error::Cancelled)
    );
    chain.push(proc(9, vec![call(8, vec![0, 1])], 2));
    assert!(matches!(verify(&chain), Err(Error::Cycle)));
}
#[test]
fn logos_bind_and_other_opcodes() {
    let p = Program::from_ops(
        1,
        1,
        vec![Type::Bits(4); 2],
        Type::Roles,
        vec![
            Operand::Load(0),
            Operand::Bind {
                base: None,
                role: 7,
                value: 2,
            },
            Operand::Bind {
                base: Some(3),
                role: 8,
                value: 1,
            },
        ],
        4,
    )
    .unwrap();
    let lib = verify(&[p]).unwrap();
    let stop = AtomicBool::new(false);
    let Value::Roles(roles) = lib
        .execute(1, &[v(4, 1), v(4, 2)], &mut Budget::new(100, &stop))
        .unwrap()
    else {
        panic!("expected tuple");
    };
    assert_eq!(roles.get(7), Some(Bits::full(4, 1).unwrap()));
    assert_eq!(roles.get(8), Some(Bits::full(4, 2).unwrap()));
    let p = Program::from_ops(
        2,
        1,
        vec![Type::Bits(4); 2],
        Type::Match,
        vec![
            Operand::Perm {
                value: 0,
                order: vec![3, 2, 1, 0],
            },
            Operand::And(2, 1),
            Operand::Bundle(vec![3, 2]),
            Operand::Match {
                a: 4,
                b: 1,
                relevant: 15,
            },
        ],
        5,
    )
    .unwrap();
    let lib = verify(&[p]).unwrap();
    let Value::Match(m) = lib
        .execute(2, &[v(4, 1), v(4, 8)], &mut Budget::new(100, &stop))
        .unwrap()
    else {
        panic!("expected match");
    };
    assert_eq!(m.equality(), Some(true));
}
