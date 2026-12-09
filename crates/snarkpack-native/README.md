# SnarkPack (Native BN254)

A BN254-specialized Rust implementation of [SnarkPack](https://eprint.iacr.org/2021/529.pdf) Groth16 proof aggregation (TIPP/MIPP + GIPA + KZG), adapted from the arkworks port of the [bellperson](https://github.com/filecoin-project/bellperson/tree/master/src/groth16/aggregate) implementation and the arkworks inner pairing product argument ([IPP](https://eprint.iacr.org/2019/1177.pdf)).

## Features

- Aggregates power-of-two batches of BN254 Groth16 proofs (`n = 2^k`) into a logarithmic-size aggregate proof.
- BN254-specialized x86-64 kernels: BMI2+ADX interleaved-CIOS `Fq` Montgomery/dot-product arithmetic, fused step-streaming multi-Miller pairing loops, 2D/4D GLV scalar multiplication on `G1`/`G2`, signed w-NAF MSM, and exact `GT` r-torsion subgroup validation.
- Portable fallbacks for non-x86-64 targets.

## Testing

```sh
RUSTFLAGS="-C target-cpu=native" cargo test --release -p snarkpack
```

See [`tests/native_bn254.rs`](tests/native_bn254.rs) for end-to-end BN254 aggregation, verification, and soundness tests, and the workspace [`README.md`](../../README.md) for 32-core and 64-core N = 65,536 benchmarks.
