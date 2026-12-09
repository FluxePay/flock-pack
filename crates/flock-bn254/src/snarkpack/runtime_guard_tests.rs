//! Metadata regressions; live kernel tests live in the existing run harness.
use super::{allocation_floor, profile_preflight_with, resource::*};
use crate::{
    backend::{Geometry, TableGeometry},
    trace::OpKind,
};
const GIB: u64 = 1 << 30;
const MOUNT: &str = "1 0 0:1 / /cg ro - cgroup2 cgroup rw\n";
const LIMITS: &str =
    "Max address space unlimited unlimited bytes\nMax data size unlimited unlimited bytes\n";
fn geometry() -> Geometry {
    Geometry {
        tables: vec![TableGeometry {
            kind: OpKind::Bridge,
            operations: 8192,
            pack: 1,
            rows: 8192,
            useful_bits: 385,
            width: 512,
            ports: 3,
        }],
        width_sum: 512,
        capacity: 8192,
        padded_bits: 1 << 22,
        dense_words: 1 << 15,
        committed_words: 1 << 15,
        copy_cells: 1 << 15,
        copy_classes: 1,
        wired_cells: 1,
    }
}
fn reading(overrides: &[(&str, Option<&str>)]) -> Result<Reading, String> {
    read_controls(
        "MemAvailable: 134217728 kB\nHugePages_Total: 0\nHugetlb: 0 kB\n",
        "0::/parent/leaf\n",
        MOUNT,
        LIMITS,
        |p| {
            if let Some((_, v)) = overrides.iter().find(|(key, _)| *key == p) {
                return Ok(v.map(str::to_owned));
            }
            Ok(match p {
                "/cg/cgroup.controllers" => Some("memory pids cpu".into()),
                "/cg/memory.max" | "/cg/memory.high" | "/cg/memory.current" => None,
                "/cg/parent/leaf/memory.max" => Some((16 * GIB).to_string()),
                _ if p.ends_with("/memory.max") || p.ends_with("/memory.high") => {
                    Some("max".into())
                }
                _ if p.ends_with("/pids.max") => Some("128".into()),
                _ if p.ends_with("/cgroup.type") => Some("domain".into()),
                _ if p.ends_with("/memory.oom.group") => Some("1".into()),
                _ if p.ends_with("/memory.events") => {
                    Some("low 0\nhigh 0\nmax 0\noom 0\noom_kill 0\noom_group_kill 0\n".into())
                }
                _ if p.ends_with("/pids.events") => Some("max 0\n".into()),
                _ => Some("0".into()),
            })
        },
    )
}

#[test]
fn caller_review_and_headroom_cannot_replace_enforced_cap() {
    // Same missing-enforcement scenario as semantic RED: ample headroom alone.
    assert!(
        reading(&[("/cg/parent/leaf/memory.max", Some("max"))]).is_err(),
        "unconfined caller review plus free-memory reading must not authorize execution"
    );
    assert!(reading(&[("/cg/parent/leaf/memory.max", None)]).is_err());
    assert!(reading(&[]).is_ok());
}
#[test]
fn finite_controls_and_pressure_are_mandatory() {
    for (name, value) in [
        ("memory.max", "0"),
        ("memory.max", "-1"),
        ("memory.max", "+1"),
        ("memory.max", "18446744073709551616"),
        ("memory.max", "1 2"),
        ("memory.high", "100"),
        ("memory.swap.max", "max"),
        ("memory.swap.current", "1"),
        ("memory.oom.group", "0"),
        ("pids.max", "max"),
        ("pids.max", "0"),
        ("pids.current", "129"),
        ("pids.events", "max 1"),
        ("memory.peak", "bad"),
        (
            "memory.events",
            "low 0\nhigh 0\nmax 1\noom 0\noom_kill 0\noom_group_kill 0",
        ),
        ("cgroup.type", "threaded"),
    ] {
        let path = format!("/cg/parent/leaf/{name}");
        assert!(reading(&[(&path, Some(value))]).is_err(), "{name} {value}");
        assert!(reading(&[(&path, None)]).is_err(), "absent {name}");
    }
    for name in ["memory", "pids"] {
        assert!(reading(&[("/cg/cgroup.controllers", Some(name))]).is_err());
    }
    assert!(
        reading(&[
            ("/cg/parent/pids.max", Some("256")),
            ("/cg/parent/leaf/pids.max", Some("256")),
        ])
        .is_ok(),
        "finite positive pids.max above 128 must be admitted when ancestor headroom holds"
    );
    assert!(
        reading(&[("/cg/parent/leaf/pids.max", Some("256"))]).is_err(),
        "leaf pids.max exceeding ancestor headroom must fail closed"
    );
}
#[test]
fn configured_workers_accepts_unset_or_positive_and_rejects_invalid() {
    use std::{ffi::OsString, os::unix::ffi::OsStringExt};
    assert_eq!(configured_workers_from(None).unwrap(), None);
    for (raw, expected) in [("1", 1), ("32", 32), ("192", 192)] {
        assert_eq!(
            configured_workers_from(Some(OsString::from(raw))).unwrap(),
            Some(expected)
        );
    }
    for bad in ["0", "", "abc", "-1", "32 "] {
        assert!(
            configured_workers_from(Some(OsString::from(bad))).is_err(),
            "{bad:?}"
        );
    }
    assert!(configured_workers_from(Some(OsString::from_vec(vec![0xff]))).is_err());
}
#[test]
fn reserve_equality_one_byte_short_and_retained_charge() {
    let cap = 16 * GIB;
    let needed = required_headroom(cap, 0).unwrap();
    for charged in [0, GIB, 8 * GIB, cap] {
        let required = required_headroom(cap, charged).unwrap();
        assert_eq!(required + charged, needed);
        let limit = (required + 37).to_string();
        let charge = charged.to_string();
        let good = [
            ("/cg/parent/memory.max", Some(limit.as_str())),
            ("/cg/parent/memory.current", Some("37")),
            ("/cg/parent/leaf/memory.current", Some(charge.as_str())),
        ];
        assert!(reading(&good).is_ok());
        let short = (required + 36).to_string();
        let mut bad = good;
        bad[0].1 = Some(&short);
        assert!(reading(&bad).unwrap_err().contains("reserve"));
    }
    for (input, expected) in [(0, 0), (1, 2), (4, 5), (5, 6)] {
        assert_eq!(
            required_headroom(input, 0).unwrap(),
            HOST_RESERVE + expected
        );
    }
    assert!(required_headroom(u64::MAX, 0).is_err());
    assert!(required_headroom(10, 11).is_err());
}
#[test]
fn ancestors_high_current_and_hidden_roots_fail_closed() {
    for field in ["memory.max", "memory.high"] {
        let path = format!("/cg/parent/{field}");
        assert!(
            reading(&[
                (&path, Some("100")),
                ("/cg/parent/memory.current", Some("99"))
            ])
            .is_err()
        );
        assert!(reading(&[(&path, None)]).is_err());
    }
    for (path, value) in [
        ("/cg/parent/memory.current", "bad"),
        ("/cg/parent/memory.events", "oom NaN"),
        ("/cg/parent/pids.max", "100"),
        ("/cg/parent/pids.current", "1"),
        ("/cg/memory.max", "max"),
        ("/cg/memory.current", "0"),
    ] {
        assert!(reading(&[(path, Some(value))]).is_err(), "{path}");
    }
    for (cg, mount) in [
        ("0::/leaf", "1 0 0:1 /hidden /cg ro - cgroup2 cgroup rw"),
        ("0::/../leaf", MOUNT),
        ("0::/leaf\n0::/other", MOUNT),
        (
            "1:memory:/leaf",
            "1 0 0:1 / /cg ro - cgroup cgroup rw,memory",
        ),
        ("0::/leaf", ""),
    ] {
        assert!(memory_cgroup_paths(cg, mount).is_err());
    }
    assert!(memory_cgroup_paths("0::/leaf", &format!("{MOUNT}{MOUNT}")).is_err());
    assert_eq!(mount_path("/cg\\040space").unwrap(), "/cg space");
    assert!(mount_path("/cg\\777").is_err());
}
#[test]
fn process_limits_and_unreadable_controls_fail_closed() {
    for limits in [
        "",
        "Max address space 999999999999 unlimited bytes\nMax data size unlimited unlimited bytes",
        "Max address space unlimited unlimited bytes\nMax data size unlimited 999999999999 bytes",
        "Max address space unlimited unlimited bytes\nMax data size bad unlimited bytes",
    ] {
        assert!(read_controls("", "", "", limits, |_| panic!("read too early")).is_err());
    }
    assert!(read_controls("", "0::/leaf", MOUNT, LIMITS, |_| Err("access denied")).is_err());
    assert!(
        read_controls(
            "",
            "0::/leaf",
            &MOUNT.replace("ro -", "rw -"),
            LIMITS,
            |_| panic!()
        )
        .is_err()
    );
    for events in ["", "max 0\nmax 0", "max -1", "max 18446744073709551616"] {
        assert!(counters(events, &["max"]).is_err());
    }
    assert!(memory_kib("MemAvailable: 1 kB\nMemAvailable: 2 kB", "MemAvailable:").is_err());
    assert!(memory_kib("MemAvailable: 18446744073709551615 kB", "MemAvailable:").is_err());
}
#[test]
fn strict_grinding_and_unregistered_m45() {
    use flock_core::pcs::ligerito::LigeritoProfile;
    let mut g = geometry();
    assert_eq!(crate::backend::pcs_params(22, None).profile, LigeritoProfile::Fast);
    assert_eq!(crate::backend::pcs_params(24, None).profile, LigeritoProfile::FastAffine);
    assert_eq!(crate::backend::pcs_params(37, None).profile, LigeritoProfile::FastAffine);
    assert!(profile_preflight_with(&g, false).is_ok());
    assert!(
        profile_preflight_with(&g, true)
            .unwrap_err()
            .contains("grinding")
    );
    // Registered FastAffine range m=24..=44 succeeds in preflight.
    for log_words in [17usize, 30, 37] {
        g.committed_words = 1 << log_words;
        g.dense_words = (1usize << (log_words - 1)) + 1;
        assert!(profile_preflight_with(&g, false).is_ok(), "m={}", log_words + 7);
    }
    g.dense_words = (1usize << 37) + 1;
    g.committed_words = 1 << 38;
    assert!(
        profile_preflight_with(&g, false)
            .unwrap_err()
            .contains("m45")
    );
}
#[test]
fn all_geometry_fields_bind_admission() {
    for field in 0..15 {
        let mut g = geometry();
        let identity = GeometryIdentity::new(&g);
        match field {
            0 => g.width_sum += 1,
            1 => g.capacity += 1,
            2 => g.padded_bits += 1,
            3 => g.dense_words += 1,
            4 => g.committed_words += 1,
            5 => g.copy_cells += 1,
            6 => g.copy_classes += 1,
            7 => g.wired_cells += 1,
            8 => g.tables[0].kind = OpKind::Blake3,
            9 => g.tables[0].operations += 1,
            10 => g.tables[0].pack += 1,
            11 => g.tables[0].rows += 1,
            12 => g.tables[0].useful_bits += 1,
            13 => g.tables[0].width += 1,
            _ => g.tables[0].ports += 1,
        }
        assert_ne!(identity, GeometryIdentity::new(&g), "field {field}");
    }
}
#[test]
fn allocation_floor_zero_rows_only_committed_q() {
    let mut g = geometry();
    g.tables[0].operations = 0;
    g.tables[0].rows = 0;
    for committed_words in [g.padded_bits / 128, 64] {
        g.committed_words = committed_words;
        assert_eq!(allocation_floor(&g).unwrap(), 16 * committed_words as u64);
    }
}
#[test]
fn allocation_floor_49_sparse_packed_rows_and_hash_exclusion() {
    for pack in [1, 2, 4] {
        let mut g = geometry();
        g.tables[0].operations = 49 * pack - usize::from(pack > 1);
        g.tables[0].pack = pack;
        g.tables[0].rows = 49; // Already packed; do not divide by pack again.
        g.tables[0].width = 512 * pack;
        g.tables.push(TableGeometry {
            kind: OpKind::WeightedMac,
            operations: 7,
            pack: 1,
            rows: 7,
            useful_bits: 513,
            width: 1024,
            ports: 16,
        });
        g.tables.push(TableGeometry {
            kind: OpKind::Blake3,
            operations: 8192,
            pack: 1,
            rows: 8192,
            useful_bits: 32769,
            width: 65536,
            ports: 11,
        });
        g.width_sum = 512 * pack + 1024 + 65536;
        g.padded_bits = g.width_sum.next_power_of_two() * g.capacity;
        let generic = (512 * pack * 49 + 1024 * 7) * 3 / 8;
        for committed_words in [64, g.padded_bits / 128] {
            g.committed_words = committed_words;
            let q = 16 * committed_words;
            let expected = if committed_words == g.padded_bits / 128 {
                generic.max(q)
            } else {
                generic + q
            };
            assert_eq!(
                allocation_floor(&g).unwrap(),
                expected as u64,
                "pack={pack}"
            );
        }
    }
}
#[test]
fn allocation_floor_live_boundary_and_alias() {
    let mut g = geometry();
    g.tables[0].operations = 49;
    g.tables[0].rows = 49;
    g.committed_words = 64;
    let floor = 3 * 512 * 49 / 8 + 16 * 64;
    assert_eq!(allocation_floor(&g).unwrap(), floor);
    assert!(check_floor(&g, floor).is_ok());
    assert!(check_floor(&g, floor - 1).is_err());
    g.tables[0].operations = g.capacity;
    g.tables[0].rows = g.capacity;
    g.committed_words = g.padded_bits / 128;
    assert_eq!(allocation_floor(&g).unwrap(), 3 * 512 * 8192 / 8);
    g.tables[0].kind = OpKind::Blake3;
    assert_eq!(allocation_floor(&g).unwrap(), 16 * g.committed_words as u64);
}
#[test]
fn allocation_floor_overflow_tracks_touched_rows() {
    let mut g = geometry();
    g.tables[0].width = usize::MAX;
    g.capacity = usize::MAX;
    g.tables[0].operations = 0;
    g.tables[0].rows = 0;
    // Unwritten logical capacity cannot overflow a touched-byte lower bound.
    assert_eq!(allocation_floor(&g).unwrap(), 16 * g.committed_words as u64);
    g.tables[0].operations = usize::MAX;
    g.tables[0].rows = usize::MAX;
    assert!(allocation_floor(&g).is_err()); // u128 product / factor overflow.
    g.tables[0].width = 512;
    assert!(allocation_floor(&g).is_err()); // u64 result overflow.
    g.tables[0].rows = 0;
    g.committed_words = usize::MAX;
    assert!(allocation_floor(&g).is_err()); // Committed Q result overflow.
}
#[test]
fn allocation_floor_wide_sparse_metadata_is_not_b2_certificate() {
    let mut g = geometry();
    g.capacity = 524288;
    g.padded_bits = (32usize << 30) * 8;
    g.committed_words = 536870912;
    g.dense_words = 330208769;
    g.copy_cells = 134217728;
    // Synthetic aggregate-width fixture, not actual per-table B2 geometry.
    // Its declared rows remain 8192; capacity is only a reservation dimension.
    g.tables[0].width = 301568;
    g.width_sum = 301568;
    assert_eq!(
        allocation_floor(&g).unwrap(),
        3 * 301568 * 8192 / 8 + 16 * 536870912
    );
}
