// The benched curve is behind the `bn384_small_two_adicity_curve` feature.
#[cfg(feature = "bn384_small_two_adicity_curve")]
use ark_algebra_bench_templates::{bench, criterion_main, field_common, paste, prime_field, sqrt};
#[cfg(feature = "bn384_small_two_adicity_curve")]
use ark_test_curves::bn384_small_two_adicity::{fq::Fq, fr::Fr, G1Projective as G1};

#[cfg(feature = "bn384_small_two_adicity_curve")]
bench!(Name = "BN384", Group = G1, ScalarField = Fr, BaseField = Fq,);

#[cfg(not(feature = "bn384_small_two_adicity_curve"))]
fn main() {}
