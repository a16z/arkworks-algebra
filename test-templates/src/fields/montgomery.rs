//! Differential checks for small-scalar arithmetic and wide reduction.

use ark_ff::{
    biginteger::{SignedBigInt, SignedBigIntHi32},
    BigInt, BigInteger, Fp, MontBackend, MontConfig, PrimeField, UniformRand,
};
use ark_std::rand::{rngs::StdRng, Rng, SeedableRng};
use num_bigint::BigUint;

type Fr<T, const N: usize> = Fp<MontBackend<T, N>, N>;

fn limbs<const L: usize>(x: &BigUint) -> BigInt<L> {
    let mut result = BigInt::zero();
    for (i, word) in x.iter_u64_digits().enumerate() {
        result.0[i] = word;
    }
    result
}

fn scalar_products<T: MontConfig<N>, const N: usize, const NP1: usize, const NP2: usize>(
    a: Fr<T, N>,
    b: u64,
    c: u128,
    d: i64,
    e: i128,
) {
    assert_eq!(a.mul_u64::<NP1>(b), a * Fr::from(b), "mul_u64");
    assert_eq!(a.mul_i64::<NP1>(d), a * Fr::from(d), "mul_i64");
    assert_eq!(a.mul_u128::<NP1, NP2>(c), a * Fr::from(c), "mul_u128");
    assert_eq!(
        a.mul_u128_aux::<NP1, NP2>(c),
        a * Fr::from(c),
        "mul_u128_aux"
    );
    assert_eq!(a.mul_i128::<NP1, NP2>(e), a * Fr::from(e), "mul_i128");
    assert_eq!(T::from_u64::<NP1>(b), Some(Fr::from(b)), "from_u64");
    assert_eq!(T::from_i64::<NP1>(d), Some(Fr::from(d)), "from_i64");
    assert_eq!(T::from_u128::<NP1, NP2>(c), Some(Fr::from(c)), "from_u128");
    assert_eq!(T::from_i128::<NP1, NP2>(e), Some(Fr::from(e)), "from_i128");
}

fn combinations<T: MontConfig<N>, const N: usize, const NP1: usize>(
    pos: &[(Fr<T, N>, u64)],
    neg: &[(Fr<T, N>, u64)],
) {
    let reference = |pairs: &[(Fr<T, N>, u64)]| -> Fr<T, N> {
        pairs.iter().map(|&(a, b)| a * Fr::from(b)).sum()
    };
    let expected = reference(pos);
    assert_eq!(Fr::linear_combination_u64::<NP1>(pos), expected);
    assert_eq!(
        Fr::linear_combination_i64::<NP1>(pos, neg),
        expected - reference(neg),
    );
}

/// `S` is the expected spare-bit count. `LO` is N - 1, `TWONP1` is 2N + 1 and
/// `WIDE` is 2N + 2.
pub fn differential<
    T: MontConfig<N>,
    const N: usize,
    const S: u32,
    const LO: usize,
    const NP1: usize,
    const NP2: usize,
    const TWON: usize,
    const TWONP1: usize,
    const WIDE: usize,
>() {
    assert_eq!(T::MODULUS_NUM_SPARE_BITS, S);
    let p: BigUint = T::MODULUS.into();
    let one = BigUint::from(1u64);
    let r = &one << (64 * N);
    let r_inv = r.modpow(&(&p - 2u64), &p);
    let r_inv_field = Fr::<T, N>::from_bigint(limbs(&r_inv)).unwrap();
    // R * R^{-1} - 1 = p * (-p^{-1} mod R).
    let neg_p_inv = (&r * &r_inv - &one) / &p;

    let check_wide = |x5: BigInt<NP1>, x6: BigInt<NP2>, x2n: BigInt<TWON>, xw: BigInt<WIDE>| {
        let x: BigUint = x5.into();
        assert_eq!(Fr::<T, N>::from_unchecked_nplus1(x5).0, limbs(&(&x % &p)));
        assert_eq!(
            Fr::<T, N>::from_barrett_reduce::<NP1, NP1>(x5).0,
            limbs(&(&x % &p))
        );

        let x: BigUint = x6.into();
        assert_eq!(
            Fr::<T, N>::from_unchecked_nplus2::<NP1, NP2>(x6).0,
            limbs(&(&x % &p))
        );

        // Barrett accepts inputs as narrow as N limbs, and 2N + 1 limbs is the
        // narrowest Montgomery input with a high tail above 2N limbs.
        let xn = BigInt::<N>(core::array::from_fn(|i| xw.0[i]));
        let x: BigUint = xn.into();
        assert_eq!(
            Fr::<T, N>::from_barrett_reduce::<N, NP1>(xn).0,
            limbs(&(&x % &p))
        );
        let x2n1 = BigInt::<TWONP1>(core::array::from_fn(|i| xw.0[i]));
        let x: BigUint = x2n1.into();
        assert_eq!(
            Fr::<T, N>::from_barrett_reduce::<TWONP1, NP1>(x2n1).0,
            limbs(&(&x % &p))
        );
        assert_eq!(
            Fr::<T, N>::from_montgomery_reduce::<TWONP1, NP1>(x2n1).0,
            limbs(&((&x * &r_inv) % &p)),
        );

        let x: BigUint = xw.into();
        assert_eq!(
            Fr::<T, N>::from_barrett_reduce::<WIDE, NP1>(xw).0,
            limbs(&(&x % &p))
        );
        assert_eq!(
            Fr::<T, N>::from_montgomery_reduce::<WIDE, NP1>(xw).0,
            limbs(&((&x * &r_inv) % &p)),
        );

        let x: BigUint = x2n.into();
        let expected = limbs(&((&x * &r_inv) % &p));
        assert_eq!(Fr::<T, N>::montgomery_reduce_2n(x2n).0, expected);
        assert_eq!(
            Fr::<T, N>::from_montgomery_reduce::<TWON, NP1>(x2n).0,
            expected
        );

        let q = (&x * &neg_p_inv) % &r;
        let quotient = (x + q * &p) / &r;
        let mut buffer = xw;
        buffer.0[..TWON].copy_from_slice(&x2n.0);
        let carry = Fr::<T, N>::montgomery_reduce_in_place(&mut buffer);
        let exact: BigInt<NP1> = limbs(&quotient);
        assert_eq!(&buffer.0[N..TWON], &exact.0[..N]);
        assert_eq!(carry, exact.0[N]);
        assert_eq!(&buffer.0[TWON..], &xw.0[TWON..]);
    };

    let check_constructors = |magnitude: BigInt<N>, lo: BigInt<LO>, hi: u32, positive: bool| {
        let signed = |a: Fr<T, N>| if positive { a } else { -a };
        let expected = Fr::<T, N>::from_bigint(magnitude).unwrap();
        assert_eq!(Fr::from_bigint_mixed(magnitude), expected);
        assert_eq!(
            Fr::from_signed_bigint(SignedBigInt::new(magnitude.0, positive)),
            signed(expected)
        );
        assert_eq!(
            Fr::from_sign_and_limbs(positive, &magnitude.0),
            signed(expected)
        );

        let lo_extended = BigInt::<N>::zero_extend_from(&lo);
        assert_eq!(
            Fr::<T, N>::from_bigint_mixed(lo),
            Fr::from_bigint(lo_extended).unwrap()
        );
        let mut packed = lo_extended;
        packed.0[N - 1] = u64::from(hi);
        assert_eq!(
            Fr::<T, N>::from_signed_bigint_hi32::<LO, N>(SignedBigIntHi32::new(lo.0, hi, positive)),
            signed(Fr::from_bigint(packed).unwrap()),
        );
    };

    let pm1 = &p - &one;
    let rm1 = &r - &one;
    let d = &one << T::MODULUS.const_num_bits();
    let zero = BigUint::default();
    for x in [
        zero.clone(),
        one.clone(),
        pm1.clone(),
        rm1.clone(),
        (&p << 64usize) - &one,
        (&d << 64usize) - &one,
        &d << 64usize,
        (&r * &p) - &one,
        &r * &p,
        (&r * &p) + &one,
        (&r * &r) - &one,
        &r * &r,
        (&r * &r) + &one,
    ]
    .into_iter()
    .chain(
        [p.clone(), &p * 2u64, &p * 3u64, &p * 4u64, r.clone()]
            .into_iter()
            .flat_map(|x| [&x - &one, x.clone(), x + &one]),
    )
    // Multiples of D * 2^64 bound the Barrett quotient estimate and the
    // fold table, which covers multiples below 16.
    .chain(
        [1u64, 2, 3, 4, 7, 8, 15, 16, 17, 31, 32, 33]
            .into_iter()
            .map(|t| (&d << 64usize) * t)
            .flat_map(|x| [&x - &one, x.clone(), x + &one]),
    ) {
        let truncate = |width| &x % (&one << (64 * width));
        check_wide(
            limbs(&truncate(NP1)),
            limbs(&truncate(NP2)),
            limbs(&truncate(TWON)),
            limbs(&x),
        );
    }
    check_wide(
        BigInt([u64::MAX; NP1]),
        BigInt([u64::MAX; NP2]),
        BigInt([u64::MAX; TWON]),
        BigInt([u64::MAX; WIDE]),
    );

    for a in [zero.clone(), one.clone(), &p >> 1usize, pm1.clone()] {
        let a = Fr::<T, N>::new_unchecked(limbs(&a));
        scalar_products::<T, N, NP1, NP2>(a, 0, 0, 0, 0);
        scalar_products::<T, N, NP1, NP2>(a, 1, 1, -1, -1);
        scalar_products::<T, N, NP1, NP2>(a, u64::MAX - 2, u64::MAX as u128, i64::MIN, i128::MIN);
        scalar_products::<T, N, NP1, NP2>(a, u64::MAX, u128::MAX, i64::MAX, i128::MAX);
        scalar_products::<T, N, NP1, NP2>(a, 1 << 63, 1 << 64, 1, 1);
    }
    for magnitude in [zero.clone(), one.clone(), pm1.clone()] {
        for positive in [false, true] {
            check_constructors(
                limbs(&magnitude),
                BigInt([u64::MAX; LO]),
                u32::MAX,
                positive,
            );
            check_constructors(limbs(&magnitude), BigInt::zero(), 0, positive);
        }
    }

    // These sums overflow even the N+1-limb accumulator, and cross its
    // boundary when the signed sums are subtracted.
    let max = Fr::<T, N>::new_unchecked(limbs(&pm1));
    let pairs = [(max, u64::MAX); 1024];
    combinations::<T, N, NP1>(&pairs, &pairs[..17]);
    combinations::<T, N, NP1>(&pairs[..17], &pairs);
    combinations::<T, N, NP1>(&pairs, &pairs);
    combinations::<T, N, NP1>(&pairs, &[]);
    combinations::<T, N, NP1>(&[], &pairs);
    combinations::<T, N, NP1>(&[], &[]);
    // Sums equal to t * D * 2^64 + e for small e take the borrowing branch of
    // the fold. Write each sum as m terms (p - 1) * (2^64 - 1), one term
    // (p - 1) * q with q < 2^64 - 1, and one term r < p - 1 with coefficient 1.
    let unit = &pm1 * u64::MAX;
    for t in [1u64, 2, 3, 15, 16, 17, 40] {
        for e in [
            zero.clone(),
            one.clone(),
            &one << 64usize,
            pm1.clone(),
            p.clone(),
        ] {
            let v = (&d << 64usize) * t + e;
            let m = &v / &unit;
            let rem = &v - &m * &unit;
            let q = &rem / &pm1;
            let r = &rem - &q * &pm1;
            let m = usize::try_from(m).unwrap();
            let mut terms = vec![(max, u64::MAX); m];
            terms.push((max, u64::try_from(q).unwrap()));
            terms.push((Fr::new_unchecked(limbs(&r)), 1));
            combinations::<T, N, NP1>(&terms, &[]);
            combinations::<T, N, NP1>(&terms, &terms[..1]);
        }
    }
    for k in 0..=40 {
        combinations::<T, N, NP1>(&pairs[..k], &pairs[..40 - k]);
        combinations::<T, N, NP1>(&pairs[..k], &pairs[..k / 2]);
    }

    let mut rng = StdRng::seed_from_u64(0);
    let cases = if cfg!(debug_assertions) { 512 } else { 100_000 };
    for i in 0..cases {
        let a = Fr::<T, N>::rand(&mut rng);
        scalar_products::<T, N, NP1, NP2>(a, rng.gen(), rng.gen(), rng.gen(), rng.gen());

        let pos: [_; 16] = core::array::from_fn(|_| (Fr::rand(&mut rng), rng.gen()));
        let neg: [_; 16] = core::array::from_fn(|_| (Fr::rand(&mut rng), rng.gen()));
        combinations::<T, N, NP1>(&pos[..i % 17], &neg[..(i / 17) % 17]);

        check_wide(
            BigInt(core::array::from_fn(|_| rng.gen())),
            BigInt(core::array::from_fn(|_| rng.gen())),
            BigInt(core::array::from_fn(|_| rng.gen())),
            BigInt(core::array::from_fn(|_| rng.gen())),
        );
        check_constructors(
            a.into_bigint(),
            BigInt(core::array::from_fn(|_| rng.gen())),
            rng.gen(),
            rng.gen(),
        );

        let lo = rng.gen();
        let hi = rng.gen();
        let mut rhs = BigInt::<N>::zero();
        rhs.0[N - 2] = lo;
        rhs.0[N - 1] = hi;
        let expected = a * Fr::from_le_bytes_mod_order(&rhs.to_bytes_le()) * r_inv_field;
        assert_eq!(a.mul_by_hi_2limbs(lo, hi), expected);
        if N == 4 {
            assert_eq!(a.mul_hi_bigint_u128([0, 0, lo, hi]), expected);
        }

        let b = Fr::<T, N>::rand(&mut rng);
        let product: BigUint = a.0.into();
        let product = product * BigUint::from(b.0);
        assert_eq!((a * b).0, limbs(&((product * &r_inv) % &p)));
    }
}
