use ark04_bn254::{Fr, G1Affine, G1Projective, G2Affine, G2Projective};
use flock_bn254::trace::Operation;
use flock_core::field::{F128, F256};
use std::mem::{align_of, size_of};

#[test]
fn memory_abi_gate_b2() {
    // Measure production types without constructing a circuit or proof.
    let layouts = [
        ("usize", size_of::<usize>(), align_of::<usize>(), 8),
        (
            "Option<u64>",
            size_of::<Option<u64>>(),
            align_of::<Option<u64>>(),
            16,
        ),
        ("Vec<u8>", size_of::<Vec<u8>>(), align_of::<Vec<u8>>(), 24),
        ("F128", size_of::<F128>(), align_of::<F128>(), 16),
        ("F256", size_of::<F256>(), align_of::<F256>(), 32),
        ("Fr", size_of::<Fr>(), align_of::<Fr>(), 32),
        (
            "G1Affine",
            size_of::<G1Affine>(),
            align_of::<G1Affine>(),
            80,
        ),
        (
            "G2Affine",
            size_of::<G2Affine>(),
            align_of::<G2Affine>(),
            144,
        ),
        (
            "G1Projective",
            size_of::<G1Projective>(),
            align_of::<G1Projective>(),
            96,
        ),
        (
            "G2Projective",
            size_of::<G2Projective>(),
            align_of::<G2Projective>(),
            192,
        ),
        (
            "Operation",
            size_of::<Operation>(),
            align_of::<Operation>(),
            96,
        ),
    ];
    for (name, size, alignment, limit) in layouts {
        println!("ABI type={name} size={size} align={alignment} limit={limit}");
    }
    for (name, size, _, expected) in &layouts[..5] {
        assert_eq!(size, expected, "different ABI: {name}");
    }
    assert_eq!(align_of::<F128>(), 16, "different ABI: F128 alignment");
    assert_eq!(align_of::<F256>(), 16, "different ABI: F256 alignment");
    for (name, size, _, limit) in &layouts[5..] {
        assert!(
            size <= limit,
            "different ABI: {name} size={size} limit={limit}"
        );
    }

    // These small samples check capacities, not arbitrary allocator bounds.
    for n in [0usize, 1, 2, 3, 7, 17, 63, 127, 257, 4095] {
        let reserved = Vec::<F128>::with_capacity(n);
        let collected: Vec<usize> = (0..n).collect();
        let mut pushed = Vec::<usize>::new();
        for i in 0..n {
            pushed.push(i);
        }
        println!(
            "CAPACITY n={n} reserved={} collected={} pushed={}",
            reserved.capacity(),
            collected.capacity(),
            pushed.capacity()
        );
        assert_eq!(reserved.capacity(), n, "F128 reservation: n={n}");
        assert_eq!(collected.capacity(), n, "usize collection: n={n}");
        assert!(pushed.capacity() <= (2 * n).max(4), "usize growth: n={n}");
    }
}
