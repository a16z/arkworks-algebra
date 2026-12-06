// The benched curve is behind the `ed_on_bls12_381` feature.
#[cfg(feature = "ed_on_bls12_381")]
use ark_algebra_bench_templates::{bench, criterion_main, field_common, paste, prime_field, sqrt};
#[cfg(feature = "ed_on_bls12_381")]
use ark_test_curves::ed_on_bls12_381::{Fq, Fr, Projective};

#[cfg(feature = "ed_on_bls12_381")]
bench!(
    Name = "EdOnBls12_381",
    Group = Projective,
    ScalarField = Fr,
    BaseField = Fq,
);

#[cfg(not(feature = "ed_on_bls12_381"))]
fn main() {}
