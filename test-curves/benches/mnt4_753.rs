// The benched curve is behind the `mnt4_753_curve` feature.
#[cfg(feature = "mnt4_753_curve")]
use ark_algebra_bench_templates::{bench, criterion_main, field_common, paste, prime_field, sqrt};
#[cfg(feature = "mnt4_753_curve")]
use ark_test_curves::mnt4_753::{fq::Fq, fr::Fr, G1Projective as G1};

#[cfg(feature = "mnt4_753_curve")]
bench!(
    Name = "MNT4_753",
    Group = G1,
    ScalarField = Fr,
    BaseField = Fq,
);

#[cfg(not(feature = "mnt4_753_curve"))]
fn main() {}
