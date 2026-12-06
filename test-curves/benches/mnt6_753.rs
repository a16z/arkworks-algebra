// The benched curve is behind the `mnt6_753` feature.
#[cfg(feature = "mnt6_753")]
use ark_algebra_bench_templates::*;
#[cfg(feature = "mnt6_753")]
use ark_test_curves::mnt6_753::{fq::Fq, fq3::Fq3, fr::Fr};

#[cfg(feature = "mnt6_753")]
f_bench!(prime, "MNT6_753", Fq);
#[cfg(feature = "mnt6_753")]
f_bench!(prime, "MNT6_753", Fr);
#[cfg(feature = "mnt6_753")]
f_bench!(extension, "MNT6_753", Fq3);

#[cfg(feature = "mnt6_753")]
criterion_main!(fq::benches, fr::benches, fq3::benches);

#[cfg(not(feature = "mnt6_753"))]
fn main() {}
