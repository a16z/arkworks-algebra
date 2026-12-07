//! Differential tests of the Barrett and Montgomery small-scalar routines on
//! moduli with 0 to 7 spare bits. The curve crates live in a separate
//! workspace, so this file restates their moduli. Vesta's fields are Pallas's
//! fields with the roles swapped.

// Building the 2^14-entry small-element table for a 6-limb field takes a while.
#![allow(long_running_const_eval)]

use ark_algebra_test_templates::fields::montgomery::differential;
use ark_ff::{BigInt, BigInteger, Fp, Fp256, MontBackend, MontConfig, PrimeField};

#[path = "../src/secp256k1/fq.rs"]
#[allow(dead_code)]
mod secp256k1;

macro_rules! mont_config {
    ($name:ident, $modulus:literal, $generator:literal) => {
        #[derive(MontConfig)]
        #[modulus = $modulus]
        #[generator = $generator]
        pub struct $name;
    };
}

mont_config!(
    Secp256k1Fr,
    "115792089237316195423570985008687907852837564279074904382605163141518161494337",
    "7"
);
mont_config!(
    Secp256r1Fq,
    "115792089210356248762697446949407573530086143415290314195533631308867097853951",
    "2"
);
mont_config!(
    Secp256r1Fr,
    "115792089210356248762697446949407573529996955224135760342422259061068512044369",
    "11"
);
mont_config!(
    PallasFq,
    "28948022309329048855892746252171976963363056481941560715954676764349967630337",
    "5"
);
mont_config!(
    PallasFr,
    "28948022309329048855892746252171976963363056481941647379679742748393362948097",
    "5"
);
mont_config!(
    Curve25519Fq,
    "57896044618658097711785492504343953926634992332820282019728792003956564819949",
    "2"
);
mont_config!(
    Curve25519Fr,
    "7237005577332262213973186563042994240857116359379907606001950938285454250989",
    "2"
);
mont_config!(
    Bls12_377Fr,
    "8444461749428370424248824938781546531375899335154063827935233455917409239041",
    "22"
);
mont_config!(
    Bls12_377Fq,
    "258664426012969094010652733694893533536393512754914660539884262666720468348340822774968888139573360124440321458177",
    "15"
);
mont_config!(
    Bls12_381Fq,
    "4002409555221667393417789825735904156556882819939007885332058136124031650490837864442687629129015664037894272559787",
    "2"
);
// This prime's reciprocal leaves a Barrett remainder of at least 4p even
// with two spare bits.
mont_config!(
    TwoSpareBits,
    "21146343101716226455465587313080553530950466138213660750026108245842566924503",
    "3"
);

/// secp256k1 Fq written out by hand, so that field multiplication uses the
/// `MontConfig` default methods instead of the code `#[derive(MontConfig)]`
/// generates.
pub struct ManualSecp256k1Fq;

impl MontConfig<4> for ManualSecp256k1Fq {
    const MODULUS: BigInt<4> = BigInt([
        0xfffffffefffffc2f,
        0xffffffffffffffff,
        0xffffffffffffffff,
        0xffffffffffffffff,
    ]);
    const GENERATOR: Fp256<MontBackend<Self, 4>> = Fp::new(BigInt([3, 0, 0, 0]));
    // p - 1 is twice an odd number, so -1 generates the 2-Sylow subgroup.
    const TWO_ADIC_ROOT_OF_UNITY: Fp256<MontBackend<Self, 4>> = Fp::new(BigInt([
        0xfffffffefffffc2e,
        0xffffffffffffffff,
        0xffffffffffffffff,
        0xffffffffffffffff,
    ]));
}

#[test]
fn zero_spare_bits() {
    differential::<secp256k1::FqConfig, 4, 0, 3, 5, 6, 8, 9, 10>();
    differential::<Secp256k1Fr, 4, 0, 3, 5, 6, 8, 9, 10>();
    differential::<Secp256r1Fq, 4, 0, 3, 5, 6, 8, 9, 10>();
    differential::<Secp256r1Fr, 4, 0, 3, 5, 6, 8, 9, 10>();
}

#[test]
fn zero_spare_bits_default_methods() {
    assert_eq!(
        ManualSecp256k1Fq::MODULUS,
        <secp256k1::FqConfig as MontConfig<4>>::MODULUS
    );
    differential::<ManualSecp256k1Fq, 4, 0, 3, 5, 6, 8, 9, 10>();
}

#[test]
fn one_spare_bit() {
    differential::<PallasFq, 4, 1, 3, 5, 6, 8, 9, 10>();
    differential::<PallasFr, 4, 1, 3, 5, 6, 8, 9, 10>();
    differential::<Curve25519Fq, 4, 1, 3, 5, 6, 8, 9, 10>();
}

#[test]
fn two_spare_bits() {
    differential::<TwoSpareBits, 4, 2, 3, 5, 6, 8, 9, 10>();
}

#[test]
fn several_spare_bits() {
    differential::<Curve25519Fr, 4, 3, 3, 5, 6, 8, 9, 10>();
    differential::<Bls12_377Fr, 4, 3, 3, 5, 6, 8, 9, 10>();
    differential::<Bls12_381Fq, 6, 3, 5, 7, 8, 12, 13, 14>();
    differential::<Bls12_377Fq, 6, 7, 5, 7, 8, 12, 13, 14>();
}

#[test]
fn two_spare_bits_quotient_error() {
    type F = Fp256<MontBackend<TwoSpareBits, 4>>;
    let c = BigInt([
        0xdec6291ee0523876,
        0x9f7b644218dada2e,
        0x31df890d1c94849e,
        0xfb8011bc08c06287,
        0x2d6073266b5f8219,
    ]);
    let converted = F::from_unchecked_nplus1::<5>(c);
    let radix = F::from_bigint(F::R).unwrap();
    assert_eq!(
        converted * radix,
        F::from_le_bytes_mod_order(&c.to_bytes_le())
    );
}

/// PR #36 replaces the quotient numerator t by t + 1. Here t = 2^64 - 1, so
/// t + 1 wraps to 0 and the quotient estimate becomes 0.
#[test]
fn secp256r1_linear_combination_with_top_limb_all_ones() {
    type F = Fp256<MontBackend<Secp256r1Fq, 4>>;
    let mut limbs = Secp256r1Fq::MODULUS;
    limbs.0[0] -= 1;
    let max = F::new_unchecked(limbs);
    let pairs = [(max, u64::MAX), (max, 1 << 32)];
    // The exact sum is below 2^320 and its top limb is 2^64 - 1.
    let mut sum = limbs.mul_u64_w_carry::<5>(u64::MAX);
    let carry = sum.add_with_carry(&limbs.mul_u64_w_carry::<5>(1 << 32));
    assert!(!carry);
    assert_eq!(sum.0[4], u64::MAX);
    assert_eq!(
        F::linear_combination_u64::<5>(&pairs),
        max * F::from(u64::MAX) + max * F::from(1u64 << 32)
    );
}
