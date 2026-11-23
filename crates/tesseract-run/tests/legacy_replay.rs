//! Desktop replay compatibility with the TSNP v1 writer at revision 7347342.
//! The captured snapshot is expanded here to keep long zero runs readable.

use std::fs;
use tesseract_core::WORDS;
use tesseract_run::Snapshot;
use tesseract_run::snapshot::UnitDetail;

/// One active unit captured via the baseline Snapshot::from_views and save.
fn fixture() -> Vec<u8> {
    let mut bytes =
        b"TSNP\x01\x00\x00\x00\x81\x01\x01\x04unit\x01\x01\x82\x01\x03\x03\x01".to_vec();
    // Each packed vector has 64 words. Postcard varint encoding of the
    // highest bit in a u64 occupies ten bytes.
    const HIGH: &[u8; 10] = &[128, 128, 128, 128, 128, 128, 128, 128, 128, 1];
    bytes.push(64);
    bytes.extend(HIGH);
    bytes.extend([0; 62]);
    bytes.extend(HIGH);
    bytes.push(64);
    bytes.extend(HIGH);
    bytes.push(1);
    bytes.extend([0; 61]);
    bytes.extend(HIGH);
    bytes.extend([64, 0, 1]);
    bytes.extend([0; 62]);
    bytes.extend([64, 1]);
    bytes.extend([0; 63]);
    bytes.push(64);
    bytes.extend([0; 64]);
    bytes.push(0); // no counter detail
    bytes
}

#[test]
fn historical_snapshot_replays_and_reencodes_exactly() {
    let dir = tempfile::tempdir().unwrap();
    let original = dir.path().join("legacy.tsnp");
    let rewritten = dir.path().join("rewritten.tsnp");
    let bytes = fixture();
    fs::write(&original, &bytes).unwrap();
    // Snapshot v1 did not store a shape. Its reader rejects a word count
    // different from the current build; preserve that behaviour in sweeps.
    if WORDS != 64 {
        assert!(Snapshot::load(&original).is_err());
        return;
    }
    let snapshot = Snapshot::load(&original).unwrap();
    assert_eq!(snapshot.step, 129);
    assert_eq!(snapshot.blocks.len(), 1);
    let block = &snapshot.blocks[0];
    assert_eq!(block.kind, "unit");
    assert_eq!(block.units.len(), 1);
    let unit = &block.units[0];
    assert_eq!(
        (unit.state, unit.usage, unit.live, unit.bias),
        (1, 130, 3, -2)
    );
    let detail = unit.detail.as_ref().unwrap();
    for p in 0..4096 {
        assert_eq!(
            UnitDetail::bit(&detail.input_sign, p),
            matches!(p, 63 | 4095)
        );
        assert_eq!(
            UnitDetail::bit(&detail.input_mask, p),
            matches!(p, 63 | 64 | 4095)
        );
        assert_eq!(UnitDetail::bit(&detail.input_protected, p), p == 64);
        assert_eq!(UnitDetail::bit(&detail.output_plus, p), p == 0);
        assert!(!UnitDetail::bit(&detail.output_minus, p));
    }
    assert!(detail.counters.is_none());
    snapshot.save(&rewritten).unwrap();
    assert_eq!(fs::read(rewritten).unwrap(), bytes);
}
