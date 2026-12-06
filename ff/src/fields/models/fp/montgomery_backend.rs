use super::{Fp, FpConfig};
use crate::{
    biginteger::arithmetic as fa, BigInt, BigInteger, PrimeField, SqrtPrecomputation, Zero,
};
use ark_ff_macros::unroll_for_loops;
use ark_std::marker::PhantomData;

pub const PRECOMP_TABLE_SIZE: usize = 1 << 14;

/// A trait that specifies the constants and arithmetic procedures
/// for Montgomery arithmetic over the prime field defined by `MODULUS`.
///
/// # Note
/// Manual implementation of this trait is not recommended unless one wishes
/// to specialize arithmetic methods. Instead, the
/// [`MontConfig`][`ark_ff_macros::MontConfig`] derive macro should be used.
pub trait MontConfig<const N: usize>: 'static + Sync + Send + Sized {
    /// The modulus of the field.
    const MODULUS: BigInt<N>;

    /// Let `M` be the power of 2^64 nearest to `Self::MODULUS_BITS`. Then
    /// `R = M % Self::MODULUS`.
    const R: BigInt<N> = Self::MODULUS.montgomery_r();

    /// R2 = R^2 % Self::MODULUS
    const R2: BigInt<N> = Self::MODULUS.montgomery_r2();

    /// INV = -MODULUS^{-1} mod 2^64
    const INV: u64 = inv::<Self, N>();

    /// A multiplicative generator of the field.
    /// `Self::GENERATOR` is an element having multiplicative order
    /// `Self::MODULUS - 1`.
    const GENERATOR: Fp<MontBackend<Self, N>, N>;

    /// Can we use the no-carry optimization for multiplication
    /// outlined [here](https://hackmd.io/@gnark/modular_multiplication)?
    ///
    /// This optimization applies if
    /// (a) `Self::MODULUS[N-1] < u64::MAX >> 1`, and
    /// (b) the bits of the modulus are not all 1.
    #[doc(hidden)]
    const CAN_USE_NO_CARRY_MUL_OPT: bool = can_use_no_carry_mul_optimization::<Self, N>();

    /// Can we use the no-carry optimization for squaring
    /// outlined [here](https://hackmd.io/@gnark/modular_multiplication)?
    ///
    /// This optimization applies if
    /// (a) `Self::MODULUS[N-1] < u64::MAX >> 2`, and
    /// (b) the bits of the modulus are not all 1.
    #[doc(hidden)]
    const CAN_USE_NO_CARRY_SQUARE_OPT: bool = can_use_no_carry_square_optimization::<Self, N>();

    /// Does the modulus have a spare unused bit
    ///
    /// This condition applies if
    /// (a) `Self::MODULUS[N-1] >> 63 == 0`
    #[doc(hidden)]
    const MODULUS_HAS_SPARE_BIT: bool = modulus_has_spare_bit::<Self, N>();

    /// 2^s root of unity computed by GENERATOR^t
    const TWO_ADIC_ROOT_OF_UNITY: Fp<MontBackend<Self, N>, N>;

    /// An integer `b` such that there exists a multiplicative subgroup
    /// of size `b^k` for some integer `k`.
    const SMALL_SUBGROUP_BASE: Option<u32> = None;

    /// The integer `k` such that there exists a multiplicative subgroup
    /// of size `Self::SMALL_SUBGROUP_BASE^k`.
    const SMALL_SUBGROUP_BASE_ADICITY: Option<u32> = None;

    /// GENERATOR^((MODULUS-1) / (2^s *
    /// SMALL_SUBGROUP_BASE^SMALL_SUBGROUP_BASE_ADICITY)).
    /// Used for mixed-radix FFT.
    const LARGE_SUBGROUP_ROOT_OF_UNITY: Option<Fp<MontBackend<Self, N>, N>> = None;

    /// Precomputed material for use when computing square roots.
    /// The default is to use the standard Tonelli-Shanks algorithm.
    const SQRT_PRECOMP: Option<SqrtPrecomputation<Fp<MontBackend<Self, N>, N>>> =
        sqrt_precomputation::<N, Self>();

    #[allow(long_running_const_eval)]
    const SMALL_ELEMENT_MONTGOMERY_PRECOMP: [Fp<MontBackend<Self, N>, N>; PRECOMP_TABLE_SIZE] =
        small_element_montgomery_precomputation::<N, Self>();

    /// (MODULUS + 1) / 4 when MODULUS % 4 == 3. Used for square root precomputations.
    #[doc(hidden)]
    const MODULUS_PLUS_ONE_DIV_FOUR: Option<BigInt<N>> = {
        match Self::MODULUS.mod_4() == 3 {
            true => {
                let (modulus_plus_one, carry) =
                    Self::MODULUS.const_add_with_carry(&BigInt::<N>::one());
                let mut result = modulus_plus_one.divide_by_2_round_down();
                // Since modulus_plus_one is even, dividing by 2 results in a MSB of 0.
                // Thus we can set MSB to `carry` to get the correct result of (MODULUS + 1) // 2:
                result.0[N - 1] |= (carry as u64) << 63;
                Some(result.divide_by_2_round_down())
            },
            false => None,
        }
    };

    /// Number of spare bits (i.e. significant bits equal to 0) in the modulus `p`
    #[doc(hidden)]
    const MODULUS_NUM_SPARE_BITS: u32 = Self::MODULUS.num_spare_bits();

    /// Represents the modulus `p` as an N+1 limb number `(low_n_limbs, high_limb)` with the highest limb being 0.
    #[doc(hidden)]
    const MODULUS_NPLUS1: ([u64; N], u64) = {
        // The highest limb (hi[N-1]) remains 0.
        (Self::MODULUS.0, 0u64)
    };

    /// Represents `2*p` as an N+1 limb number `(low_n_limbs, high_limb)`.
    #[doc(hidden)]
    const MODULUS_TIMES_2_NPLUS1: ([u64; N], u64) = {
        let (mod2_arr, mod2_carry) = Self::MODULUS.const_mul2_with_carry();
        // The highest limb is the carry bit
        (mod2_arr.0, mod2_carry as u64)
    };

    /// Represents `3*p` as an N+1 limb number `(low_n_limbs, high_limb)`.
    #[doc(hidden)]
    const MODULUS_TIMES_3_NPLUS1: ([u64; N], u64) = {
        // Add MODULUS_NPLUS1 and MODULUS_TIMES_2_NPLUS1 using the new format.
        let (a_lo, a_hi) = Self::MODULUS_NPLUS1;
        let (b_lo, b_hi) = Self::MODULUS_TIMES_2_NPLUS1;
        let mut sum_lo = [0u64; N];
        let mut carry = 0u64;

        // Const addition loop
        let mut i = 0;
        while i < N {
            let tmp = (a_lo[i] as u128) + (b_lo[i] as u128) + (carry as u128);
            sum_lo[i] = tmp as u64;
            carry = (tmp >> 64) as u64;
            i += 1;
        }

        let sum_hi = a_hi + b_hi + carry; // Add high limbs and final carry
        (sum_lo, sum_hi)
    };

    /// Barrett reduction constant: $R' = 2^{\text{MODULUS_BITS}}$.
    #[doc(hidden)]
    const BARRETT_RPRIME: (BigInt<N>, bool) = {
        let num_spare_bits = Self::MODULUS.num_spare_bits();
        assert!(num_spare_bits <= 64);
        if num_spare_bits == 0 {
            (BigInt::<N>::zero(), true)
        } else {
            (BigInt::<N>::pow_2(64 - num_spare_bits), false)
        }
    };

    /// Barrett reduction constant: mu = floor( r * R' / (2 * MODULUS) )
    /// = floor( 2^(64 * (N + 1) - num_spare_bits(MODULUS) - 1) / MODULUS )
    #[doc(hidden)]
    const BARRETT_MU: u64 = {
        // Compute Barrett mu = floor(2^(modulus_bits + 63) / modulus)
        assert!(Self::MODULUS.num_spare_bits() < 64);
        let r_times_r_prime_over_2 = crate::const_helpers::RBuffer::<N>(
            [0u64; N],
            1 << (63 - Self::MODULUS.num_spare_bits()),
        );
        // Use const_quotient! to compute the quotient
        let result: BigInt<N> = const_quotient!(r_times_r_prime_over_2, &Self::MODULUS);
        // Result should be a u64
        result.0[0]
    };

    /// Sets `a = a + b`.
    #[inline(always)]
    fn add_assign(a: &mut Fp<MontBackend<Self, N>, N>, b: &Fp<MontBackend<Self, N>, N>) {
        // This cannot exceed the backing capacity.
        let c = a.0.add_with_carry(&b.0);
        // However, it may need to be reduced
        if Self::MODULUS_HAS_SPARE_BIT {
            a.subtract_modulus()
        } else {
            a.subtract_modulus_with_carry(c)
        }
    }

    /// Sets `a = a - b`.
    #[inline(always)]
    fn sub_assign(a: &mut Fp<MontBackend<Self, N>, N>, b: &Fp<MontBackend<Self, N>, N>) {
        // If `other` is larger than `self`, add the modulus to self first.
        if b.0 > a.0 {
            a.0.add_with_carry(&Self::MODULUS);
        }
        a.0.sub_with_borrow(&b.0);
    }

    /// Sets `a = 2 * a`.
    #[inline(always)]
    fn double_in_place(a: &mut Fp<MontBackend<Self, N>, N>) {
        // This cannot exceed the backing capacity.
        let c = a.0.mul2();
        // However, it may need to be reduced.
        if Self::MODULUS_HAS_SPARE_BIT {
            a.subtract_modulus()
        } else {
            a.subtract_modulus_with_carry(c)
        }
    }

    /// Sets `a = -a`.
    #[inline(always)]
    fn neg_in_place(a: &mut Fp<MontBackend<Self, N>, N>) {
        if !a.is_zero() {
            let mut tmp = Self::MODULUS;
            tmp.sub_with_borrow(&a.0);
            a.0 = tmp;
        }
    }

    /// This modular multiplication algorithm uses Montgomery
    /// reduction for efficient implementation. It also additionally
    /// uses the "no-carry optimization" outlined
    /// [here](https://hackmd.io/@gnark/modular_multiplication) if
    /// `Self::MODULUS` has (a) a non-zero MSB, and (b) at least one
    /// zero bit in the rest of the modulus.
    #[unroll_for_loops(12)]
    #[inline(always)]
    fn mul_assign(a: &mut Fp<MontBackend<Self, N>, N>, b: &Fp<MontBackend<Self, N>, N>) {
        // No-carry optimisation applied to CIOS
        if Self::CAN_USE_NO_CARRY_MUL_OPT {
            if N <= 6
                && N > 1
                && cfg!(all(
                    feature = "asm",
                    target_feature = "bmi2",
                    target_feature = "adx",
                    target_arch = "x86_64"
                ))
            {
                #[cfg(
                    all(
                        feature = "asm",
                        target_feature = "bmi2",
                        target_feature = "adx",
                        target_arch = "x86_64"
                    )
                )]
                #[allow(unsafe_code, unused_mut)]
                #[rustfmt::skip]

                // Tentatively avoid using assembly for `N == 1`.
                match N {
                    2 => { ark_ff_asm::x86_64_asm_mul!(2, (a.0).0, (b.0).0); },
                    3 => { ark_ff_asm::x86_64_asm_mul!(3, (a.0).0, (b.0).0); },
                    4 => { ark_ff_asm::x86_64_asm_mul!(4, (a.0).0, (b.0).0); },
                    5 => { ark_ff_asm::x86_64_asm_mul!(5, (a.0).0, (b.0).0); },
                    6 => { ark_ff_asm::x86_64_asm_mul!(6, (a.0).0, (b.0).0); },
                    _ => unsafe { ark_std::hint::unreachable_unchecked() },
                };
            } else {
                let mut r = [0u64; N];

                for i in 0..N {
                    let mut carry1 = 0u64;
                    r[0] = fa::mac(r[0], (a.0).0[0], (b.0).0[i], &mut carry1);

                    let k = r[0].wrapping_mul(Self::INV);

                    let mut carry2 = 0u64;
                    fa::mac_discard(r[0], k, Self::MODULUS.0[0], &mut carry2);

                    for j in 1..N {
                        r[j] = fa::mac_with_carry(r[j], (a.0).0[j], (b.0).0[i], &mut carry1);
                        r[j - 1] = fa::mac_with_carry(r[j], k, Self::MODULUS.0[j], &mut carry2);
                    }
                    r[N - 1] = carry1 + carry2;
                }
                (a.0).0.copy_from_slice(&r);
            }
            a.subtract_modulus();
        } else {
            // Alternative implementation
            // Implements CIOS.
            let (carry, res) = a.mul_without_cond_subtract(b);
            *a = res;

            if Self::MODULUS_HAS_SPARE_BIT {
                a.subtract_modulus();
            } else {
                a.subtract_modulus_with_carry(carry);
            }
        }
    }

    #[inline(always)]
    #[unroll_for_loops(12)]
    fn square_in_place(a: &mut Fp<MontBackend<Self, N>, N>) {
        if N == 1 {
            // We default to multiplying with `a` using the `Mul` impl
            // for the N == 1 case
            *a *= *a;
            return;
        }
        if Self::CAN_USE_NO_CARRY_SQUARE_OPT
            && (2..=6).contains(&N)
            && cfg!(all(
                feature = "asm",
                target_feature = "bmi2",
                target_feature = "adx",
                target_arch = "x86_64"
            ))
        {
            #[cfg(all(
                feature = "asm",
                target_feature = "bmi2",
                target_feature = "adx",
                target_arch = "x86_64"
            ))]
            #[allow(unsafe_code, unused_mut)]
            #[rustfmt::skip]
            match N {
                2 => { ark_ff_asm::x86_64_asm_square!(2, (a.0).0); },
                3 => { ark_ff_asm::x86_64_asm_square!(3, (a.0).0); },
                4 => { ark_ff_asm::x86_64_asm_square!(4, (a.0).0); },
                5 => { ark_ff_asm::x86_64_asm_square!(5, (a.0).0); },
                6 => { ark_ff_asm::x86_64_asm_square!(6, (a.0).0); },
                _ => unsafe { ark_std::hint::unreachable_unchecked() },
            };
            a.subtract_modulus();
            return;
        }

        let mut r = crate::const_helpers::MulBuffer::<N>::zeroed();

        let mut carry = 0;
        for i in 0..(N - 1) {
            for j in (i + 1)..N {
                r[i + j] = fa::mac_with_carry(r[i + j], (a.0).0[i], (a.0).0[j], &mut carry);
            }
            r.b1[i] = carry;
            carry = 0;
        }

        r.b1[N - 1] = r.b1[N - 2] >> 63;
        for i in 2..(2 * N - 1) {
            r[2 * N - i] = (r[2 * N - i] << 1) | (r[2 * N - (i + 1)] >> 63);
        }
        r.b0[1] <<= 1;

        for i in 0..N {
            r[2 * i] = fa::mac_with_carry(r[2 * i], (a.0).0[i], (a.0).0[i], &mut carry);
            carry = fa::adc(&mut r[2 * i + 1], 0, carry);
        }
        // Montgomery reduction
        let mut carry2 = 0;
        for i in 0..N {
            let k = r[i].wrapping_mul(Self::INV);
            carry = 0;
            fa::mac_discard(r[i], k, Self::MODULUS.0[0], &mut carry);
            for j in 1..N {
                r[j + i] = fa::mac_with_carry(r[j + i], k, Self::MODULUS.0[j], &mut carry);
            }
            carry2 = fa::adc(&mut r.b1[i], carry, carry2);
        }
        (a.0).0.copy_from_slice(&r.b1);
        if Self::MODULUS_HAS_SPARE_BIT {
            a.subtract_modulus();
        } else {
            a.subtract_modulus_with_carry(carry2 != 0);
        }
    }

    fn inverse(a: &Fp<MontBackend<Self, N>, N>) -> Option<Fp<MontBackend<Self, N>, N>> {
        if a.is_zero() {
            return None;
        }
        // Guajardo Kumar Paar Pelzl
        // Efficient Software-Implementation of Finite Fields with Applications to
        // Cryptography
        // Algorithm 16 (BEA for Inversion in Fp)

        let one = BigInt::from(1u64);

        let mut u = a.0;
        let mut v = Self::MODULUS;
        let mut b = Fp::new_unchecked(Self::R2); // Avoids unnecessary reduction step.
        let mut c = Fp::zero();

        while u != one && v != one {
            while u.is_even() {
                u.div2();

                if b.0.is_even() {
                    b.0.div2();
                } else {
                    let carry = b.0.add_with_carry(&Self::MODULUS);
                    b.0.div2();
                    if !Self::MODULUS_HAS_SPARE_BIT && carry {
                        (b.0).0[N - 1] |= 1 << 63;
                    }
                }
            }

            while v.is_even() {
                v.div2();

                if c.0.is_even() {
                    c.0.div2();
                } else {
                    let carry = c.0.add_with_carry(&Self::MODULUS);
                    c.0.div2();
                    if !Self::MODULUS_HAS_SPARE_BIT && carry {
                        (c.0).0[N - 1] |= 1 << 63;
                    }
                }
            }

            if v < u {
                u.sub_with_borrow(&v);
                b -= &c;
            } else {
                v.sub_with_borrow(&u);
                c -= &b;
            }
        }

        if u == one {
            Some(b)
        } else {
            Some(c)
        }
    }

    fn from_i128<const NPLUS1: usize, const NPLUS2: usize>(
        r: i128,
    ) -> Option<Fp<MontBackend<Self, N>, N>> {
        // TODO: small table for signed values?
        Some(Fp::new_unchecked(Self::R).mul_i128::<NPLUS1, NPLUS2>(r))
    }

    fn from_u128<const NPLUS1: usize, const NPLUS2: usize>(
        r: u128,
    ) -> Option<Fp<MontBackend<Self, N>, N>> {
        if r < PRECOMP_TABLE_SIZE as u128 {
            Some(Self::SMALL_ELEMENT_MONTGOMERY_PRECOMP[r as usize])
        } else {
            // Multiply R (one in Montgomery form) with the u128
            Some(Fp::new_unchecked(Self::R).mul_u128::<NPLUS1, NPLUS2>(r))
        }
    }

    fn from_i64<const NPLUS1: usize>(r: i64) -> Option<Fp<MontBackend<Self, N>, N>> {
        // TODO: small table for signed values?
        Some(Fp::new_unchecked(Self::R).mul_i64::<NPLUS1>(r))
    }

    fn from_u64<const NPLUS1: usize>(r: u64) -> Option<Fp<MontBackend<Self, N>, N>> {
        debug_assert!(NPLUS1 == N + 1);
        if r < PRECOMP_TABLE_SIZE as u64 {
            Some(Self::SMALL_ELEMENT_MONTGOMERY_PRECOMP[r as usize])
        } else {
            // Multiply R (one in Montgomery form) with the u64
            Some(Fp::new_unchecked(Self::R).mul_u64::<NPLUS1>(r))
        }
    }

    fn from_bigint_unchecked(r: BigInt<N>) -> Option<Fp<MontBackend<Self, N>, N>> {
        Some(Fp::new_unchecked(r))
    }

    fn from_bigint(r: BigInt<N>) -> Option<Fp<MontBackend<Self, N>, N>> {
        let mut r = Fp::new_unchecked(r);
        if r.is_zero() {
            Some(r)
        } else if r.is_geq_modulus() {
            None
        } else {
            r *= &Fp::new_unchecked(Self::R2);
            Some(r)
        }
    }

    /// Construct from a smaller-width BigInt<M> by zero-extending into N limbs.
    /// Panics if the resulting N-limb value is >= modulus.
    #[inline]
    fn from_bigint_mixed<const M: usize>(r: BigInt<M>) -> Fp<MontBackend<Self, N>, N> {
        debug_assert!(M <= N, "from_bigint_mixed requires M <= N");
        let r_n = BigInt::<N>::zero_extend_from::<M>(&r);
        Self::from_bigint(r_n).expect("from_bigint_mixed: value >= modulus")
    }

    /// Construct from a signed big integer with M 64-bit limbs (sign-magnitude).
    /// Panics if |x| >= modulus.
    #[inline]
    fn from_signed_bigint<const M: usize>(
        x: crate::biginteger::SignedBigInt<M>,
    ) -> Fp<MontBackend<Self, N>, N> {
        // if x.is_zero() {
        //     return Fp::zero();
        // }
        let fe = Self::from_bigint_mixed::<M>(x.magnitude);
        if x.is_positive {
            fe
        } else {
            -fe
        }
    }

    /// Construct from a signed big integer with high 32-bit tail and K low 64-bit limbs.
    /// KPLUS1 must be K+1; the magnitude packs as [lo[0..K], hi32 as u64].
    /// Panics if |x| >= modulus.
    #[inline]
    fn from_signed_bigint_hi32<const K: usize, const KPLUS1: usize>(
        x: crate::biginteger::SignedBigIntHi32<K>,
    ) -> Fp<MontBackend<Self, N>, N> {
        debug_assert!(
            KPLUS1 == K + 1,
            "from_signed_bigint_hi32 requires KPLUS1 = K + 1"
        );
        // if x.is_zero() {
        //     return Fp::zero();
        // }
        let mag = x.magnitude_as_bigint_nplus1::<KPLUS1>();
        let fe = Self::from_bigint_mixed::<KPLUS1>(mag);
        if x.is_positive() {
            fe
        } else {
            -fe
        }
    }

    #[inline]
    #[cfg_attr(not(target_family = "wasm"), unroll_for_loops(12))]
    #[cfg_attr(target_family = "wasm", unroll_for_loops(6))]
    #[allow(clippy::modulo_one)]
    fn into_bigint(a: Fp<MontBackend<Self, N>, N>) -> BigInt<N> {
        let mut r = (a.0).0;
        // Montgomery Reduction
        for i in 0..N {
            let k = r[i].wrapping_mul(Self::INV);
            let mut carry = 0;

            fa::mac_with_carry(r[i], k, Self::MODULUS.0[0], &mut carry);
            for j in 1..N {
                r[(j + i) % N] =
                    fa::mac_with_carry(r[(j + i) % N], k, Self::MODULUS.0[j], &mut carry);
            }
            r[i % N] = carry;
        }

        BigInt::new(r)
    }

    #[unroll_for_loops(12)]
    fn sum_of_products<const M: usize>(
        a: &[Fp<MontBackend<Self, N>, N>; M],
        b: &[Fp<MontBackend<Self, N>, N>; M],
    ) -> Fp<MontBackend<Self, N>, N> {
        // Adapted from https://github.com/zkcrypto/bls12_381/pull/84 by @str4d.

        // For a single `a x b` multiplication, operand scanning (schoolbook) takes each
        // limb of `a` in turn, and multiplies it by all of the limbs of `b` to compute
        // the result as a double-width intermediate representation, which is then fully
        // reduced at the carry. Here however we have pairs of multiplications (a_i, b_i),
        // the results of which are summed.
        //
        // The intuition for this algorithm is two-fold:
        // - We can interleave the operand scanning for each pair, by processing the jth
        //   limb of each `a_i` together. As these have the same offset within the overall
        //   operand scanning flow, their results can be summed directly.
        // - We can interleave the multiplication and reduction steps, resulting in a
        //   single bitshift by the limb size after each iteration. This means we
        //   only need to store a single extra limb overall, instead of keeping around all the
        //   intermediate results and eventually having twice as many limbs.

        let modulus_size = Self::MODULUS.const_num_bits() as usize;
        if modulus_size >= 64 * N - 1 {
            a.iter().zip(b).map(|(a, b)| *a * b).sum()
        } else if M == 2 {
            // Algorithm 2, line 2
            let result = (0..N).fold(BigInt::zero(), |mut result, j| {
                // Algorithm 2, line 3
                let mut carry_a = 0;
                let mut carry_b = 0;
                for (a, b) in a.iter().zip(b) {
                    let a = &a.0;
                    let b = &b.0;
                    let mut carry2 = 0;
                    result.0[0] = fa::mac(result.0[0], a.0[j], b.0[0], &mut carry2);
                    for k in 1..N {
                        result.0[k] = fa::mac_with_carry(result.0[k], a.0[j], b.0[k], &mut carry2);
                    }
                    carry_b = fa::adc(&mut carry_a, carry_b, carry2);
                }

                let k = result.0[0].wrapping_mul(Self::INV);
                let mut carry2 = 0;
                fa::mac_discard(result.0[0], k, Self::MODULUS.0[0], &mut carry2);
                for i in 1..N {
                    result.0[i - 1] =
                        fa::mac_with_carry(result.0[i], k, Self::MODULUS.0[i], &mut carry2);
                }
                result.0[N - 1] = fa::adc_no_carry(carry_a, carry_b, &mut carry2);
                result
            });
            let mut result = Fp::new_unchecked(result);
            result.subtract_modulus();
            debug_assert_eq!(
                a.iter().zip(b).map(|(a, b)| *a * b).sum::<Fp<_, N>>(),
                result
            );
            result
        } else {
            let chunk_size = 2 * (N * 64 - modulus_size) - 1;
            // chunk_size is at least 1, since MODULUS_BIT_SIZE is at most N * 64 - 1.
            a.chunks(chunk_size)
                .zip(b.chunks(chunk_size))
                .map(|(a, b)| {
                    // Algorithm 2, line 2
                    let result = (0..N).fold(BigInt::zero(), |mut result, j| {
                        // Algorithm 2, line 3
                        let (temp, carry) = a.iter().zip(b).fold(
                            (result, 0),
                            |(mut temp, mut carry), (Fp(a, _), Fp(b, _))| {
                                let mut carry2 = 0;
                                temp.0[0] = fa::mac(temp.0[0], a.0[j], b.0[0], &mut carry2);
                                for k in 1..N {
                                    temp.0[k] =
                                        fa::mac_with_carry(temp.0[k], a.0[j], b.0[k], &mut carry2);
                                }
                                carry = fa::adc_no_carry(carry, 0, &mut carry2);
                                (temp, carry)
                            },
                        );

                        let k = temp.0[0].wrapping_mul(Self::INV);
                        let mut carry2 = 0;
                        fa::mac_discard(temp.0[0], k, Self::MODULUS.0[0], &mut carry2);
                        for i in 1..N {
                            result.0[i - 1] =
                                fa::mac_with_carry(temp.0[i], k, Self::MODULUS.0[i], &mut carry2);
                        }
                        result.0[N - 1] = fa::adc_no_carry(carry, 0, &mut carry2);
                        result
                    });
                    let mut result = Fp::new_unchecked(result);
                    result.subtract_modulus();
                    debug_assert_eq!(
                        a.iter().zip(b).map(|(a, b)| *a * b).sum::<Fp<_, N>>(),
                        result
                    );
                    result
                })
                .sum()
        }
    }
}

/// Compute -M^{-1} mod 2^64.
pub const fn inv<T: MontConfig<N>, const N: usize>() -> u64 {
    // We compute this as follows.
    // First, MODULUS mod 2^64 is just the lower 64 bits of MODULUS.
    // Hence MODULUS mod 2^64 = MODULUS.0[0] mod 2^64.
    //
    // Next, computing the inverse mod 2^64 involves exponentiating by
    // the multiplicative group order, which is euler_totient(2^64) - 1.
    // Now, euler_totient(2^64) = 1 << 63, and so
    // euler_totient(2^64) - 1 = (1 << 63) - 1 = 1111111... (63 digits).
    // We compute this powering via standard square and multiply.
    let mut inv = 1u64;
    crate::const_for!((_i in 0..63) {
        // Square
        inv = inv.wrapping_mul(inv);
        // Multiply
        inv = inv.wrapping_mul(T::MODULUS.0[0]);
    });
    inv.wrapping_neg()
}

#[inline]
pub const fn can_use_no_carry_mul_optimization<T: MontConfig<N>, const N: usize>() -> bool {
    // Checking the modulus at compile time
    let mut all_remaining_bits_are_one = T::MODULUS.0[N - 1] == u64::MAX >> 1;
    crate::const_for!((i in 1..N) {
        all_remaining_bits_are_one  &= T::MODULUS.0[N - i - 1] == u64::MAX;
    });
    modulus_has_spare_bit::<T, N>() && !all_remaining_bits_are_one
}

#[inline]
pub const fn modulus_has_spare_bit<T: MontConfig<N>, const N: usize>() -> bool {
    T::MODULUS.0[N - 1] >> 63 == 0
}

#[inline]
pub const fn can_use_no_carry_square_optimization<T: MontConfig<N>, const N: usize>() -> bool {
    // Checking the modulus at compile time
    let top_two_bits_are_zero = T::MODULUS.0[N - 1] >> 62 == 0;
    let mut all_remaining_bits_are_one = T::MODULUS.0[N - 1] == u64::MAX >> 2;
    crate::const_for!((i in 1..N) {
        all_remaining_bits_are_one  &= T::MODULUS.0[N - i - 1] == u64::MAX;
    });
    top_two_bits_are_zero && !all_remaining_bits_are_one
}

pub const fn sqrt_precomputation<const N: usize, T: MontConfig<N>>(
) -> Option<SqrtPrecomputation<Fp<MontBackend<T, N>, N>>> {
    match T::MODULUS.mod_4() {
        3 => match T::MODULUS_PLUS_ONE_DIV_FOUR.as_ref() {
            Some(BigInt(modulus_plus_one_div_four)) => Some(SqrtPrecomputation::Case3Mod4 {
                modulus_plus_one_div_four,
            }),
            None => None,
        },
        _ => Some(SqrtPrecomputation::TonelliShanks {
            two_adicity: <MontBackend<T, N>>::TWO_ADICITY,
            quadratic_nonresidue_to_trace: T::TWO_ADIC_ROOT_OF_UNITY,
            trace_of_modulus_minus_one_div_two:
                &<Fp<MontBackend<T, N>, N>>::TRACE_MINUS_ONE_DIV_TWO.0,
        }),
    }
}

/// Adapted the `bn256-table` feature from `halo2curves`:
/// https://github.com/privacy-scaling-explorations/halo2curves/blob/main/script/bn256.py
pub const fn small_element_montgomery_precomputation<const N: usize, T: MontConfig<N>>(
) -> [Fp<MontBackend<T, N>, N>; PRECOMP_TABLE_SIZE] {
    let mut lookup_table: [Fp<MontBackend<T, N>, N>; PRECOMP_TABLE_SIZE] =
        [Fp::new_unchecked(BigInt::zero()); PRECOMP_TABLE_SIZE];

    let mut i: usize = 1;
    while i < PRECOMP_TABLE_SIZE {
        let mut limbs = [0u64; N];
        limbs[0] = i as u64;
        lookup_table[i] = <Fp<MontBackend<T, N>, N>>::new(BigInt::new(limbs));
        i += 1;
    }
    lookup_table
}

/// Construct a [`Fp<MontBackend<T, N>, N>`] element from a literal string. This
/// should be used primarily for constructing constant field elements; in a
/// non-const context, [`Fp::from_str`](`ark_std::str::FromStr::from_str`) is
/// preferable.
///
/// # Panics
///
/// If the integer represented by the string cannot fit in the number
/// of limbs of the `Fp`, this macro results in a
/// * compile-time error if used in a const context
/// * run-time error otherwise.
///
/// # Usage
///
/// ```rust
/// # use ark_test_curves::MontFp;
/// # use ark_test_curves::bls12_381 as ark_bls12_381;
/// # use ark_std::{One, str::FromStr};
/// use ark_bls12_381::Fq;
/// const ONE: Fq = MontFp!("1");
/// const NEG_ONE: Fq = MontFp!("-1");
///
/// fn check_correctness() {
///     assert_eq!(ONE, Fq::one());
///     assert_eq!(Fq::from_str("1").unwrap(), ONE);
///     assert_eq!(NEG_ONE, -Fq::one());
/// }
/// ```
#[macro_export]
macro_rules! MontFp {
    ($c0:expr) => {{
        let (is_positive, limbs) = $crate::ark_ff_macros::to_sign_and_limbs!($c0);
        $crate::Fp::from_sign_and_limbs(is_positive, &limbs)
    }};
}

pub use ark_ff_macros::MontConfig;

pub use MontFp;

pub struct MontBackend<T: MontConfig<N>, const N: usize>(PhantomData<T>);

impl<T: MontConfig<N>, const N: usize> FpConfig<N> for MontBackend<T, N> {
    /// The modulus of the field.
    const MODULUS: crate::BigInt<N> = T::MODULUS;

    /// A multiplicative generator of the field.
    /// `Self::GENERATOR` is an element having multiplicative order
    /// `Self::MODULUS - 1`.
    const GENERATOR: Fp<Self, N> = T::GENERATOR;

    /// Additive identity of the field, i.e. the element `e`
    /// such that, for all elements `f` of the field, `e + f = f`.
    const ZERO: Fp<Self, N> = Fp::new_unchecked(BigInt([0u64; N]));

    /// Multiplicative identity of the field, i.e. the element `e`
    /// such that, for all elements `f` of the field, `e * f = f`.
    const ONE: Fp<Self, N> = Fp::new_unchecked(T::R);

    const TWO_ADICITY: u32 = Self::MODULUS.two_adic_valuation();
    const TWO_ADIC_ROOT_OF_UNITY: Fp<Self, N> = T::TWO_ADIC_ROOT_OF_UNITY;
    const SMALL_SUBGROUP_BASE: Option<u32> = T::SMALL_SUBGROUP_BASE;
    const SMALL_SUBGROUP_BASE_ADICITY: Option<u32> = T::SMALL_SUBGROUP_BASE_ADICITY;
    const LARGE_SUBGROUP_ROOT_OF_UNITY: Option<Fp<Self, N>> = T::LARGE_SUBGROUP_ROOT_OF_UNITY;
    const SQRT_PRECOMP: Option<crate::SqrtPrecomputation<Fp<Self, N>>> = T::SQRT_PRECOMP;
    const SMALL_ELEMENT_MONTGOMERY_PRECOMP: [Fp<Self, N>; PRECOMP_TABLE_SIZE] =
        T::SMALL_ELEMENT_MONTGOMERY_PRECOMP;

    fn add_assign(a: &mut Fp<Self, N>, b: &Fp<Self, N>) {
        T::add_assign(a, b)
    }

    fn sub_assign(a: &mut Fp<Self, N>, b: &Fp<Self, N>) {
        T::sub_assign(a, b)
    }

    fn double_in_place(a: &mut Fp<Self, N>) {
        T::double_in_place(a)
    }

    fn neg_in_place(a: &mut Fp<Self, N>) {
        T::neg_in_place(a)
    }

    /// This modular multiplication algorithm uses Montgomery
    /// reduction for efficient implementation. It also additionally
    /// uses the "no-carry optimization" outlined
    /// [here](https://hackmd.io/@zkteam/modular_multiplication) if
    /// `P::MODULUS` has (a) a non-zero MSB, and (b) at least one
    /// zero bit in the rest of the modulus.
    #[inline]
    fn mul_assign(a: &mut Fp<Self, N>, b: &Fp<Self, N>) {
        T::mul_assign(a, b)
    }

    fn sum_of_products<const M: usize>(a: &[Fp<Self, N>; M], b: &[Fp<Self, N>; M]) -> Fp<Self, N> {
        T::sum_of_products(a, b)
    }

    #[inline]
    #[allow(unused_braces, clippy::absurd_extreme_comparisons)]
    fn square_in_place(a: &mut Fp<Self, N>) {
        T::square_in_place(a)
    }

    fn inverse(a: &Fp<Self, N>) -> Option<Fp<Self, N>> {
        T::inverse(a)
    }

    fn from_bigint(r: BigInt<N>) -> Option<Fp<Self, N>> {
        T::from_bigint(r)
    }

    fn from_bigint_unchecked(r: BigInt<N>) -> Option<Fp<Self, N>> {
        T::from_bigint_unchecked(r)
    }

    #[inline]
    #[allow(clippy::modulo_one)]
    fn into_bigint(a: Fp<Self, N>) -> BigInt<N> {
        T::into_bigint(a)
    }

    fn from_u64<const NPLUS1: usize>(r: u64) -> Option<Fp<Self, N>> {
        T::from_u64::<NPLUS1>(r)
    }
}

impl<T: MontConfig<N>, const N: usize> Fp<MontBackend<T, N>, N> {
    #[doc(hidden)]
    pub const R: BigInt<N> = T::R;
    #[doc(hidden)]
    pub const R2: BigInt<N> = T::R2;
    #[doc(hidden)]
    pub const INV: u64 = T::INV;

    // Let B = 2^64, D = 2^bit_length(p), and delta = DB - BARRETT_MU * 2p.
    // The Barrett remainder is below 4p when D + delta <= 2p.
    const BARRETT_REMAINDER_LT_4P: bool = {
        let s = T::MODULUS_NUM_SPARE_BITS;
        let d_over_2 = BigInt::<N>::pow_2(63 - s);
        let db_over_2 = crate::const_helpers::RBuffer::<N>([0; N], 1 << (63 - s));
        let delta_over_2 = const_modulo!(db_over_2, &T::MODULUS);
        let (margin, _) = T::MODULUS.const_sub_with_borrow(&d_over_2);
        margin.const_geq(&delta_over_2)
    };

    // Entry t is p - (t * DB mod p), so subtracting it adds t * DB modulo p.
    // `barrett_fold` uses it to bring an input below DB before one Barrett step.
    const BARRETT_FOLD: [BigInt<N>; BARRETT_FOLD_LEN] = {
        // DB mod p = (R mod p) * 2^(64 - s) mod p, where R = 2^(64N).
        let mut db = T::R;
        let mut i = 0;
        while i < 64 - T::MODULUS_NUM_SPARE_BITS {
            let (doubled, carry) = db.const_mul2_with_carry();
            db = if carry || doubled.const_geq(&T::MODULUS) {
                doubled.const_sub_with_borrow(&T::MODULUS).0
            } else {
                doubled
            };
            i += 1;
        }
        let mut table = [BigInt::<N>([0; N]); BARRETT_FOLD_LEN];
        let mut multiple = BigInt::<N>([0; N]);
        let mut t = 0;
        while t < BARRETT_FOLD_LEN {
            table[t] = T::MODULUS.const_sub_with_borrow(&multiple).0;
            let (sum, carry) = multiple.const_add_with_carry(&db);
            multiple = if carry || sum.const_geq(&T::MODULUS) {
                sum.const_sub_with_borrow(&T::MODULUS).0
            } else {
                sum
            };
            t += 1;
        }
        table
    };

    /// Convert any N-limb integer to a field element in Montgomery form.
    #[inline]
    pub const fn new(element: BigInt<N>) -> Self {
        let mut r = Self(element, PhantomData);
        if r.const_is_zero() {
            r
        } else {
            r = r.mul(&Fp(T::R2, PhantomData));
            r
        }
    }

    /// Construct a new field element from its underlying
    /// [`struct@BigInt`] data type.
    ///
    /// Unlike [`Self::new`], this method does not perform Montgomery reduction.
    /// The input must be a canonical Montgomery residue (less than p).
    #[inline]
    pub const fn new_unchecked(element: BigInt<N>) -> Self {
        Self(element, PhantomData)
    }

    /// Reduce any `L`-limb integer modulo p and use the residue as Montgomery limbs.
    /// Requires L >= N and NPLUS1 = N + 1.
    #[inline(always)]
    pub fn from_barrett_reduce<const L: usize, const NPLUS1: usize>(unreduced: BigInt<L>) -> Self {
        debug_assert!(NPLUS1 == N + 1);
        debug_assert!(L >= N);

        Self::new_unchecked(barrett_reduce_limbs::<T, N, NPLUS1>(&unreduced.0))
    }

    /// Montgomery reduction for arbitrary input width L >= 2N.
    ///
    /// Reduces the high limbs modulo p as needed, then uses N Montgomery steps.
    /// The output's Montgomery limbs are `unreduced * R^{-1} mod p`, where
    /// `R = 2^(64*N)`. Requires L >= 2N and NPLUS1 = N + 1.
    #[inline(always)]
    pub fn from_montgomery_reduce<const L: usize, const NPLUS1: usize>(
        unreduced: BigInt<L>,
    ) -> Self {
        debug_assert!(NPLUS1 == N + 1);
        debug_assert!(L >= N + N, "from_montgomery_reduce_var requires L >= 2N");

        let mut limbs = unreduced; // reuse storage for the buffer

        // If L > 2N, first fold the extra high limbs down.
        if L > 2 * N {
            let high = barrett_reduce_limbs::<T, N, NPLUS1>(&limbs.0[N..]);
            limbs.0[N..2 * N].copy_from_slice(&high.0);
        }
        Self::montgomery_reduce_wide(limbs)
    }

    /// Reduce any N+1-limb integer modulo p and use the residue as Montgomery limbs.
    /// Requires NPLUS1 = N + 1.
    #[inline(always)]
    pub fn from_unchecked_nplus1<const NPLUS1: usize>(element: BigInt<{ NPLUS1 }>) -> Self {
        debug_assert!(NPLUS1 == N + 1);
        let r = barrett_reduce_nplus1_to_n::<T, N, NPLUS1>(element);
        Self::new_unchecked(r)
    }

    /// Reduce any N+2-limb integer modulo p and use the residue as Montgomery limbs.
    /// Requires NPLUS1 = N + 1 and NPLUS2 = N + 2.
    #[inline]
    pub fn from_unchecked_nplus2<const NPLUS1: usize, const NPLUS2: usize>(
        element: BigInt<NPLUS2>,
    ) -> Self {
        debug_assert!(NPLUS1 == N + 1);
        debug_assert!(NPLUS2 == N + 2);
        let high = BigInt::<NPLUS1>(element.0[1..].try_into().unwrap());
        let r = barrett_reduce_nplus1_to_n::<T, N, NPLUS1>(high);
        let low = nplus1_pair_low_to_bigint((element.0[0], r.0));
        Self::new_unchecked(barrett_reduce_bounded::<T, N, NPLUS1>(low))
    }

    /// Construct from a BigInt<M> with M <= N by zero-extending into N limbs.
    /// Panics if the resulting value is >= modulus.
    #[inline]
    pub fn from_bigint_mixed<const M: usize>(r: BigInt<M>) -> Self {
        T::from_bigint_mixed::<M>(r)
    }

    /// Construct from a signed big integer (sign-magnitude with M limbs).
    /// Requires M <= N. Panics if |x| >= modulus.
    #[inline]
    pub fn from_signed_bigint<const M: usize>(x: crate::biginteger::SignedBigInt<M>) -> Self {
        T::from_signed_bigint::<M>(x)
    }

    /// Construct from a signed big integer with high 32-bit tail and K low 64-bit limbs.
    /// Requires KPLUS1 = K + 1 <= N. Panics if |x| >= modulus.
    #[inline]
    pub fn from_signed_bigint_hi32<const K: usize, const KPLUS1: usize>(
        x: crate::biginteger::SignedBigIntHi32<K>,
    ) -> Self {
        T::from_signed_bigint_hi32::<K, KPLUS1>(x)
    }

    const fn const_is_zero(&self) -> bool {
        self.0.const_is_zero()
    }

    #[doc(hidden)]
    const fn const_neg(self) -> Self {
        if !self.const_is_zero() {
            Self::new_unchecked(Self::sub_with_borrow(&T::MODULUS, &self.0))
        } else {
            self
        }
    }

    /// Interpret a set of limbs (along with a sign) as a field element.
    /// The input limbs are interpreted little-endian. For public use; prefer
    /// the `ark_ff::MontFp` macro for constant contexts.
    pub const fn from_sign_and_limbs(is_positive: bool, limbs: &[u64]) -> Self {
        let mut repr = BigInt::<N>([0; N]);
        assert!(limbs.len() <= N);
        crate::const_for!((i in 0..(limbs.len())) {
            repr.0[i] = limbs[i];
        });
        let res = Self::new(repr);
        if is_positive {
            res
        } else {
            res.const_neg()
        }
    }

    const fn mul_without_cond_subtract(mut self, other: &Self) -> (bool, Self) {
        let (mut lo, mut hi) = ([0u64; N], [0u64; N]);
        crate::const_for!((i in 0..N) {
            let mut carry = 0;
            crate::const_for!((j in 0..N) {
                let k = i + j;
                if k >= N {
                    hi[k - N] = mac_with_carry!(hi[k - N], (self.0).0[i], (other.0).0[j], &mut carry);
                } else {
                    lo[k] = mac_with_carry!(lo[k], (self.0).0[i], (other.0).0[j], &mut carry);
                }
            });
            hi[i] = carry;
        });
        // Montgomery reduction
        let mut carry2 = 0;
        crate::const_for!((i in 0..N) {
            let tmp = lo[i].wrapping_mul(T::INV);
            let mut carry;
            mac!(lo[i], tmp, T::MODULUS.0[0], &mut carry);
            crate::const_for!((j in 1..N) {
                let k = i + j;
                if k >= N {
                    hi[k - N] = mac_with_carry!(hi[k - N], tmp, T::MODULUS.0[j], &mut carry);
                }  else {
                    lo[k] = mac_with_carry!(lo[k], tmp, T::MODULUS.0[j], &mut carry);
                }
            });
            hi[i] = adc!(hi[i], carry, &mut carry2);
        });

        crate::const_for!((i in 0..N) {
            (self.0).0[i] = hi[i];
        });
        (carry2 != 0, self)
    }

    const fn mul(self, other: &Self) -> Self {
        let (carry, res) = self.mul_without_cond_subtract(other);
        if T::MODULUS_HAS_SPARE_BIT {
            res.const_subtract_modulus()
        } else {
            res.const_subtract_modulus_with_carry(carry)
        }
    }

    /// Multiply by a sparse Montgomery RHS with arbitrary limbs at positions
    /// N-2 and N-1 and zero lower limbs. For N = 1 only `limb_hi` is used.
    #[inline(always)]
    pub const fn mul_by_hi_2limbs(self, limb_lo: u64, limb_hi: u64) -> Self {
        let mut r = [0u64; N];
        // The loop below is the no-carry CIOS from `mul_assign`. Its top-limb
        // bound needs only self < p, so the right-hand side may be any value
        // below R. Other moduli use the general multiplication.
        if !T::CAN_USE_NO_CARRY_MUL_OPT {
            if N >= 2 {
                r[N - 2] = limb_lo;
            }
            r[N - 1] = limb_hi;
            return self.mul(&Self::new_unchecked(BigInt(r)));
        }
        // i = N-2: process limb_lo
        if N >= 2 {
            let mut carry1;
            r[0] = mac!(r[0], (self.0).0[0], limb_lo, &mut carry1);
            let k = r[0].wrapping_mul(T::INV);
            let mut carry2;
            mac!(r[0], k, T::MODULUS.0[0], &mut carry2);
            crate::const_for!((j in 1..N) {
                let new_rj = mac_with_carry!(r[j], (self.0).0[j], limb_lo, &mut carry1);
                let new_rj_minus_1 = mac_with_carry!(new_rj, k, T::MODULUS.0[j], &mut carry2);
                r[j] = new_rj;
                r[j - 1] = new_rj_minus_1;
            });
            r[N - 1] = carry1.wrapping_add(carry2);
        }
        // i = N-1: process limb_hi
        {
            let mut carry1;
            r[0] = mac!(r[0], (self.0).0[0], limb_hi, &mut carry1);
            let k = r[0].wrapping_mul(T::INV);
            let mut carry2;
            mac!(r[0], k, T::MODULUS.0[0], &mut carry2);
            crate::const_for!((j in 1..N) {
                let new_rj = mac_with_carry!(r[j], (self.0).0[j], limb_hi, &mut carry1);
                let new_rj_minus_1 = mac_with_carry!(new_rj, k, T::MODULUS.0[j], &mut carry2);
                r[j] = new_rj;
                r[j - 1] = new_rj_minus_1;
            });
            r[N - 1] = carry1.wrapping_add(carry2);
        }
        let mut out = Self::new_unchecked(crate::BigInt::<N>(r));
        out = out.const_subtract_modulus();
        out
    }

    /// Multiply by a value stored as `[u64; 4]` where only indices 2 and 3 are non-zero.
    /// Uses indices 2 and 3 as the high two limbs (positions N-2 and N-1).
    /// Convenience wrapper around [`Self::mul_by_hi_2limbs`].
    #[inline(always)]
    pub const fn mul_hi_bigint_u128(self, big_int_repre: [u64; 4]) -> Self {
        self.mul_by_hi_2limbs(big_int_repre[2], big_int_repre[3])
    }

    /// Montgomery reduction for any 2N-limb input.
    /// The output's Montgomery limbs are `input * R^{-1} mod p`.
    #[inline(always)]
    pub fn montgomery_reduce_2n<const TWON: usize>(input: BigInt<TWON>) -> Self {
        debug_assert!(TWON == 2 * N, "montgomery_reduce_2n requires TWON == 2N");
        Self::montgomery_reduce_wide(input)
    }

    #[inline(always)]
    fn montgomery_reduce_wide<const L: usize>(mut limbs: BigInt<L>) -> Self {
        let high = BigInt::<N>(limbs.0[N..2 * N].try_into().unwrap());
        if L == 2 * N && high >= T::MODULUS {
            // REDC's single final subtraction requires input < pR. Replacing
            // high by high mod p preserves the input modulo p.
            let reduced_high = Self::new(high).into_bigint();
            limbs.0[N..2 * N].copy_from_slice(&reduced_high.0);
        }

        let carry = Self::montgomery_reduce_in_place(&mut limbs);
        let mut result = Self::new_unchecked(BigInt(limbs.0[N..2 * N].try_into().unwrap()));
        if T::MODULUS_HAS_SPARE_BIT {
            result.subtract_modulus();
        } else {
            result.subtract_modulus_with_carry(carry != 0);
        }
        result
    }

    /// Perform N Montgomery steps on the least significant 2N limbs, with L >= 2N.
    /// The high half and returned carry together represent the exact quotient
    /// `(input + q * p) / R`, with `0 <= q < R` chosen to cancel the low half.
    /// The low half is scratch space and limbs beyond the first 2N are untouched.
    #[inline(always)]
    #[unroll_for_loops(12)]
    pub fn montgomery_reduce_in_place<const L: usize>(limbs: &mut BigInt<L>) -> u64 {
        debug_assert!(L >= 2 * N, "montgomery_reduce_in_place requires L >= 2N");

        // Work directly on the buffer to avoid copies: split into lo and hi views.
        let (lo, rest) = limbs.0.split_at_mut(N);
        let hi = &mut rest[..N];

        let mut carry2 = 0u64;
        for i in 0..N {
            let tmp = lo[i].wrapping_mul(T::INV);
            let mut carry;
            mac!(lo[i], tmp, T::MODULUS.0[0], &mut carry);
            for j in 1..N {
                let k = i + j;
                if k >= N {
                    let idx = k - N;
                    hi[idx] = mac_with_carry!(hi[idx], tmp, T::MODULUS.0[j], &mut carry);
                } else {
                    lo[k] = mac_with_carry!(lo[k], tmp, T::MODULUS.0[j], &mut carry);
                }
            }
            hi[i] = adc!(hi[i], carry, &mut carry2);
        }

        carry2
    }

    /// Multiply by any u64 with NPLUS1 = N + 1.
    #[inline(always)]
    pub fn mul_u64<const NPLUS1: usize>(self, other: u64) -> Self {
        debug_assert!(NPLUS1 == N + 1);
        let c: BigInt<NPLUS1> = BigInt::mul_u64_w_carry(&self.0, other); // multiply
        Self::new_unchecked(barrett_reduce_bounded::<T, N, NPLUS1>(c))
    }

    /// Multiply by an i64. Invokes `mul_u64` if the input is positive,
    /// otherwise negates the result of `mul_u64` of the absolute value.
    #[inline(always)]
    pub fn mul_i64<const NPLUS1: usize>(self, other: i64) -> Self {
        debug_assert!(NPLUS1 == N + 1);
        let abs: u64 = other.unsigned_abs();
        let res = self.mul_u64::<NPLUS1>(abs);
        if other < 0 {
            -res
        } else {
            res
        }
    }

    /// Multiply by an i128.
    /// Uses optimized mul_u64 if the absolute value of the input fits within u64,
    /// otherwise falls back to the two-step Barrett reduction (`mul_u128_aux`).
    #[inline(always)]
    pub fn mul_i128<const NPLUS1: usize, const NPLUS2: usize>(self, other: i128) -> Self {
        let abs: u128 = other.unsigned_abs();
        let res = if abs <= u64::MAX as u128 {
            self.mul_u64::<NPLUS1>(abs as u64)
        } else {
            self.mul_u128_aux::<NPLUS1, NPLUS2>(abs)
        };
        if other < 0 {
            -res
        } else {
            res
        }
    }

    /// Multiply by a u128.
    /// Uses optimized mul_u64 if the input fits within u64,
    /// otherwise uses two Barrett reductions.
    #[inline(always)]
    pub fn mul_u128<const NPLUS1: usize, const NPLUS2: usize>(self, other: u128) -> Self {
        if other >> 64 == 0 {
            self.mul_u64::<NPLUS1>(other as u64)
        } else {
            self.mul_u128_aux::<NPLUS1, NPLUS2>(other)
        }
    }

    /// Multiply by any u128 using two Barrett steps, including inputs that fit in u64.
    #[inline(always)]
    pub fn mul_u128_aux<const NPLUS1: usize, const NPLUS2: usize>(self, other: u128) -> Self {
        let c = BigInt::mul_u128_w_carry::<NPLUS1, NPLUS2>(&self.0, other);
        // c < p * 2^128, so both Barrett steps have input below p * 2^64.
        let high = BigInt::<NPLUS1>(c.0[1..].try_into().unwrap());
        let r = barrett_reduce_bounded::<T, N, NPLUS1>(high);
        let low = nplus1_pair_low_to_bigint((c.0[0], r.0));
        Self::new_unchecked(barrett_reduce_bounded::<T, N, NPLUS1>(low))
    }

    const fn const_is_valid(&self) -> bool {
        crate::const_for!((i in 0..N) {
            if (self.0).0[N - i - 1] < T::MODULUS.0[N - i - 1] {
                return true
            } else if (self.0).0[N - i - 1] > T::MODULUS.0[N - i - 1] {
                return false
            }
        });
        false
    }

    #[inline]
    const fn const_subtract_modulus(mut self) -> Self {
        if !self.const_is_valid() {
            self.0 = Self::sub_with_borrow(&self.0, &T::MODULUS);
        }
        self
    }

    #[inline]
    const fn const_subtract_modulus_with_carry(mut self, carry: bool) -> Self {
        if carry || !self.const_is_valid() {
            self.0 = Self::sub_with_borrow(&self.0, &T::MODULUS);
        }
        self
    }

    const fn sub_with_borrow(a: &BigInt<N>, b: &BigInt<N>) -> BigInt<N> {
        a.const_sub_with_borrow(b).0
    }

    /// Helper function: multiply a BigInt<N> by u64 and accumulate into BigInt<NPLUS1>
    /// This avoids creating temporary BigInt<NPLUS1> objects.
    #[inline(always)]
    #[unroll_for_loops(8)]
    fn mul_u64_accumulate<const NPLUS1: usize>(
        acc: &mut BigInt<NPLUS1>,
        a: &BigInt<N>,
        b: u64,
    ) -> u64 {
        debug_assert!(NPLUS1 == N + 1);
        use crate::biginteger::arithmetic as fa;

        let mut carry = 0u64;
        for i in 0..N {
            acc.0[i] = fa::mac_with_carry(acc.0[i], a.0[i], b, &mut carry);
        }

        fa::adc(&mut acc.0[N], carry, 0)
    }

    #[inline(always)]
    fn accumulate_linear_combination<const NPLUS1: usize>(
        pairs: &[(Self, u64)],
    ) -> (BigInt<NPLUS1>, u64) {
        let mut left = BigInt::zero();
        let mut right = BigInt::zero();
        let mut left_hi = 0;
        let mut right_hi = 0;
        let mut chunks = pairs.chunks_exact(2);
        // Each term is below p * 2^64. The `_hi` counters collect carries out
        // of the top limb, so for fewer than 2^64 terms the sum is
        // acc + hi * 2^(64(N+1)). Two accumulators halve the carry chain.
        for pair in &mut chunks {
            left_hi += Self::mul_u64_accumulate(&mut left, &pair[0].0 .0, pair[0].1);
            right_hi += Self::mul_u64_accumulate(&mut right, &pair[1].0 .0, pair[1].1);
        }
        if let [(a, b)] = chunks.remainder() {
            left_hi += Self::mul_u64_accumulate(&mut left, &a.0, *b);
        }
        let carry = left.add_with_carry(&right);
        (left, left_hi + right_hi + u64::from(carry))
    }

    /// Reduce `acc + hi * 2^(64(N+1))`. The sum of k terms below p * 2^64 is
    /// below k * p * 2^64, which meets `barrett_reduce_wide`'s bound for
    /// every k <= 2^64.
    #[inline(always)]
    fn reduce_linear_combination<const NPLUS1: usize>(acc: BigInt<NPLUS1>, hi: u64) -> Self {
        Self::new_unchecked(barrett_reduce_wide::<T, N, NPLUS1>(acc, hi))
    }

    /// Compute a linear combination of field elements with u64 coefficients.
    /// Accumulates the exact sum before reducing it. An empty slice gives zero.
    #[inline(always)]
    pub fn linear_combination_u64<const NPLUS1: usize>(pairs: &[(Self, u64)]) -> Self {
        debug_assert!(NPLUS1 == N + 1);
        let (acc, hi) = Self::accumulate_linear_combination(pairs);
        Self::reduce_linear_combination::<NPLUS1>(acc, hi)
    }

    /// Compute a linear combination with separate positive and negative terms.
    /// Each coefficient is a u64 magnitude. Either slice can be empty.
    #[inline(always)]
    pub fn linear_combination_i64<const NPLUS1: usize>(
        pos: &[(Self, u64)],
        neg: &[(Self, u64)],
    ) -> Self {
        debug_assert!(NPLUS1 == N + 1);
        let (mut pos_lc, pos_hi) = Self::accumulate_linear_combination::<NPLUS1>(pos);
        let (mut neg_lc, neg_hi) = Self::accumulate_linear_combination::<NPLUS1>(neg);

        match (pos_hi, pos_lc).cmp(&(neg_hi, neg_lc)) {
            core::cmp::Ordering::Greater => {
                let borrow = pos_lc.sub_with_borrow(&neg_lc);
                Self::reduce_linear_combination(pos_lc, pos_hi - neg_hi - u64::from(borrow))
            },
            core::cmp::Ordering::Less => {
                let borrow = neg_lc.sub_with_borrow(&pos_lc);
                -Self::reduce_linear_combination(neg_lc, neg_hi - pos_hi - u64::from(borrow))
            },
            core::cmp::Ordering::Equal => Self::zero(),
        }
    }
}

#[inline(always)]
fn nplus1_pair_high_to_bigint<const N: usize, const NPLUS1: usize>(
    r_tmp: ([u64; N], u64),
) -> BigInt<NPLUS1> {
    debug_assert!(NPLUS1 == N + 1);
    let mut limbs = [0u64; NPLUS1];
    limbs[..N].copy_from_slice(&r_tmp.0);
    limbs[N] = r_tmp.1;
    BigInt::<NPLUS1>(limbs)
}

#[inline(always)]
fn nplus1_pair_low_to_bigint<const N: usize, const NPLUS1: usize>(
    r_tmp: (u64, [u64; N]),
) -> BigInt<NPLUS1> {
    debug_assert!(NPLUS1 == N + 1);
    let mut limbs = [0u64; NPLUS1];
    limbs[0] = r_tmp.0;
    limbs[1..NPLUS1].copy_from_slice(&r_tmp.1);
    BigInt::<NPLUS1>(limbs)
}

/// Reduce a nonnegative Barrett remainder below 6p.
#[unroll_for_loops(4)]
#[inline(always)]
fn barrett_cond_subtract<T: MontConfig<N>, const N: usize, const NPLUS1: usize>(
    r_tmp: BigInt<NPLUS1>,
) -> BigInt<N> {
    let mut low = BigInt::<N>(r_tmp.0[..N].try_into().unwrap());
    let mut hi = r_tmp.0[N];
    let (p2, hi2) = T::MODULUS_TIMES_2_NPLUS1;
    let (p3, hi3) = T::MODULUS_TIMES_3_NPLUS1;
    let (p2, p3) = (BigInt(p2), BigInt(p3));

    if !Fp::<MontBackend<T, N>, N>::BARRETT_REMAINDER_LT_4P {
        let (p4, carry) = p2.const_mul2_with_carry();
        let hi4 = 2 * hi2 + u64::from(carry);
        if (hi, low) >= (hi4, p4) {
            // This leaves a remainder in [2p, 4p).
            let (difference, borrow) = low.const_sub_with_borrow(&p2);
            low = difference;
            hi -= hi2 + u64::from(borrow);
        }
    }

    // With two spare bits, r < 4p fits in N limbs. With one spare bit,
    // 2p fits but r and 3p may still have a nonzero high limb.
    debug_assert!(T::MODULUS_NUM_SPARE_BITS < 2 || hi == 0);
    let at_least_2p = if T::MODULUS_NUM_SPARE_BITS >= 2 {
        low >= p2
    } else {
        (hi, low) >= (hi2, p2)
    };
    if at_least_2p {
        let at_least_3p = if T::MODULUS_NUM_SPARE_BITS >= 2 {
            low >= p3
        } else {
            (hi, low) >= (hi3, p3)
        };
        // The selected difference is in [0, p), so its low N limbs are exact.
        if at_least_3p {
            low.const_sub_with_borrow(&p3).0
        } else {
            low.const_sub_with_borrow(&p2).0
        }
    } else if (T::MODULUS_NUM_SPARE_BITS == 0 && hi != 0) || low >= T::MODULUS {
        low.const_sub_with_borrow(&T::MODULUS).0
    } else {
        low
    }
}

/// Subtract two N+1 limb big integers where `a` is (u64, [u64; N]) and `b` is ([u64; N], u64).
/// Returns the N+1 limb result as ([u64; N], u64) and a boolean indicating if a borrow occurred.
#[unroll_for_loops(8)]
#[inline(always)]
fn sub_bigint_plus_one_prime<const N: usize>(
    a: (u64, [u64; N]), // Format: (low_limb, high_n_limbs)
    b: ([u64; N], u64), // Format: (low_n_limbs, high_limb)
) -> (([u64; N], u64), bool) {
    let (a_lo, a_hi_n) = a;
    let (b_lo_n, b_hi) = b;
    let mut result_lo_n = [0u64; N];
    let mut borrow: u64 = 0;

    // Subtract low limb: result_lo_n[0] = a_lo - b_lo_n[0] - borrow (initial borrow = 0)
    result_lo_n[0] = a_lo; // Initialize result limb with a_lo
    borrow = fa::sbb(&mut result_lo_n[0], b_lo_n[0], borrow); // result_lo_n[0] -= b_lo_n[0] + borrow

    // Subtract middle limbs (if N > 1): result_lo_n[i] = a_hi_n[i-1] - b_lo_n[i] - borrow
    // This loop covers indices i = 1 to N-1.
    // It uses a_hi_n limbs from index 0 to N-2.
    for i in 1..N {
        result_lo_n[i] = a_hi_n[i - 1]; // Initialize result limb with corresponding a limb
        borrow = fa::sbb(&mut result_lo_n[i], b_lo_n[i], borrow); // result_lo_n[i] -= b_lo_n[i] + borrow
    }

    // Subtract high limb: result_hi = a_hi_n[N-1] - b_hi - borrow
    let mut result_hi = a_hi_n[N - 1]; // Initialize result limb with last a limb
    borrow = fa::sbb(&mut result_hi, b_hi, borrow); // result_hi -= b_hi + borrow

    let final_borrow_occurred = borrow != 0;

    ((result_lo_n, result_hi), final_borrow_occurred)
}

/// Reduce the top N+1 limbs (or fewer for a short slice), then fold each
/// remaining limb into the canonical residue.
#[inline(always)]
fn barrett_reduce_limbs<T: MontConfig<N>, const N: usize, const NPLUS1: usize>(
    limbs: &[u64],
) -> BigInt<N> {
    let start = limbs.len().saturating_sub(NPLUS1);
    let mut top = BigInt::<NPLUS1>::zero();
    top.0[..limbs.len() - start].copy_from_slice(&limbs[start..]);
    let mut acc = barrett_reduce_nplus1_to_n::<T, N, NPLUS1>(top);
    for &limb in limbs[..start].iter().rev() {
        let c = nplus1_pair_low_to_bigint((limb, acc.0));
        acc = barrett_reduce_bounded::<T, N, NPLUS1>(c);
    }
    acc
}

/// Reduce an arbitrary N+1-limb integer.
#[inline(always)]
fn barrett_reduce_nplus1_to_n<T: MontConfig<N>, const N: usize, const NPLUS1: usize>(
    c: BigInt<NPLUS1>,
) -> BigInt<N> {
    barrett_reduce_wide::<T, N, NPLUS1>(c, 0)
}

/// Number of multiples of D * 2^64 that `barrett_fold` can remove.
const BARRETT_FOLD_LEN: usize = 16;

/// Reduce V = acc + hi * B^(N+1), where B = 2^64 and D = 2^bit_length(p).
/// Requires floor(V / B) < D * B, which holds for every V < p * B^2.
///
/// Write V = t * DB + c with c < DB. If t < 16, `barrett_fold` maps c to a
/// value below DB that is congruent to V, and one Barrett step finishes.
/// Otherwise reduce floor(V / B) < DB first, then the low limb plus B times
/// that residue, which is below p * B.
#[inline(always)]
fn barrett_reduce_wide<T: MontConfig<N>, const N: usize, const NPLUS1: usize>(
    acc: BigInt<NPLUS1>,
    hi: u64,
) -> BigInt<N> {
    debug_assert!(NPLUS1 == N + 1);
    let s = T::MODULUS_NUM_SPARE_BITS;
    // The bound gives hi < 2^(64 - s), so the shift keeps every bit of t.
    let t = if s == 0 {
        hi
    } else {
        (hi << s) | (acc.0[N] >> (64 - s))
    };
    let c = if t == 0 {
        // V < DB already, so the fold is not needed.
        acc
    } else if t < BARRETT_FOLD_LEN as u64 {
        let mut c = acc;
        if s != 0 {
            c.0[N] &= u64::MAX >> s;
        }
        barrett_fold::<T, N, NPLUS1>(c, t as usize)
    } else {
        return barrett_reduce_wide_slow::<T, N, NPLUS1>(acc, hi);
    };
    // A single call keeps one inlined copy of the Barrett step on this path.
    barrett_reduce_bounded::<T, N, NPLUS1>(c)
}

/// The t >= 16 case of `barrett_reduce_wide`: reduce floor(V / B) < DB, then
/// the low limb plus B times that residue, which is below p * B.
#[cold]
#[inline(never)]
fn barrett_reduce_wide_slow<T: MontConfig<N>, const N: usize, const NPLUS1: usize>(
    acc: BigInt<NPLUS1>,
    hi: u64,
) -> BigInt<N> {
    let mut high = acc;
    high.0.copy_within(1.., 0);
    high.0[N] = hi;
    let r = barrett_reduce_bounded::<T, N, NPLUS1>(high);
    barrett_reduce_bounded::<T, N, NPLUS1>(nplus1_pair_low_to_bigint((acc.0[0], r.0)))
}

/// Given c < DB and t < 16, return a value below DB congruent to c + t * DB.
///
/// With k = p - table[t] = t * DB mod p, the result is c - table[t] if that
/// does not borrow (it is below c), and c + k < table[t] + k = p otherwise.
/// In the second case the wrapped difference plus p is exactly c + k.
#[unroll_for_loops(8)]
#[inline(always)]
fn barrett_fold<T: MontConfig<N>, const N: usize, const NPLUS1: usize>(
    mut c: BigInt<NPLUS1>,
    t: usize,
) -> BigInt<NPLUS1> {
    let neg = &Fp::<MontBackend<T, N>, N>::BARRETT_FOLD[t];
    let mut borrow = 0;
    for i in 0..N {
        borrow = fa::sbb(&mut c.0[i], neg.0[i], borrow);
    }
    borrow = fa::sbb(&mut c.0[N], 0, borrow);
    let mask = 0u64.wrapping_sub(borrow);
    let mut carry = 0;
    for i in 0..N {
        carry = fa::adc(&mut c.0[i], T::MODULUS.0[i] & mask, carry);
    }
    c.0[N] = c.0[N].wrapping_add(carry);
    c
}

/// Reduce c < D * B with D = 2^bit_length(p) and B = 2^64.
/// Write c = t*D + l and DB = 2p*mu + delta. For m = floor(t*mu/B),
/// c - 2p*m = l + t*delta/B + 2p*frac(t*mu/B) is in [0, 6p).
/// When D + delta <= 2p, it is in [0, 4p).
#[unroll_for_loops(4)]
#[inline(always)]
fn barrett_reduce_bounded<T: MontConfig<N>, const N: usize, const NPLUS1: usize>(
    c: BigInt<NPLUS1>,
) -> BigInt<N> {
    debug_assert!(NPLUS1 == N + 1);
    debug_assert!(
        T::MODULUS_NUM_SPARE_BITS == 0 || c.0[N] >> (64 - T::MODULUS_NUM_SPARE_BITS) == 0
    );
    // Compute tilde_c = floor(c / R') = floor(c / 2^MODULUS_BITS)
    // This involves the top two limbs of the N+1 limb number `c`.
    // Assume that `N >= 1`
    let tilde_c: u64 = if T::MODULUS_HAS_SPARE_BIT {
        let high_limb = c.0[N];
        let second_high_limb = c.0[N - 1]; // N is at least 1, so this is safe
        (high_limb << T::MODULUS_NUM_SPARE_BITS)
            + (second_high_limb >> (64 - T::MODULUS_NUM_SPARE_BITS))
    } else {
        c.0[N] // If no spare bits, tilde_c is just the highest limb
    };

    // Estimate m = floor( (tilde_c * BARRETT_MU) / r )
    // where r = 2^64
    let m: u64 = ((tilde_c as u128 * T::BARRETT_MU as u128) >> 64) as u64;

    // unroll T::MODULUS_TIMES_2_NPLUS1 from ([u64; N], u64) to BigInt<N+1>
    let mut m2p = nplus1_pair_high_to_bigint::<N, NPLUS1>(T::MODULUS_TIMES_2_NPLUS1);
    // Compute m * 2p (N+1 limbs)
    m2p.mul_u64_in_place(m);

    // Preserve the unrolled subtraction in the multiplication hot path.
    let m_times_2p = (m2p.0[..N].try_into().unwrap(), m2p.0[N]);
    let (r_tmp, borrow) =
        sub_bigint_plus_one_prime((c.0[0], c.0[1..N + 1].try_into().unwrap()), m_times_2p);
    debug_assert!(!borrow, "borrow in Barrett c - m*2p");
    let r_tmp_bigint = nplus1_pair_high_to_bigint::<N, NPLUS1>(r_tmp);
    barrett_cond_subtract::<T, N, NPLUS1>(r_tmp_bigint)
}

#[cfg(test)]
mod test {
    use ark_std::{str::FromStr, test_rng, vec::*, UniformRand};
    use ark_test_curves::ark_ff::BigInt as ArkBigInt;
    use ark_test_curves::bn254::Fr;
    use num_bigint::{BigInt, BigUint, Sign};
    use rand::Rng;
    // constants for the number of limbs in bn254
    const N: usize = 4;
    const NPLUS1: usize = N + 1;
    const NPLUS2: usize = N + 2;

    #[test]
    fn test_mul_u64_random() {
        let mut rng = test_rng();
        for _ in 0..100 {
            let a = Fr::rand(&mut rng);
            let b_val: u64 = rng.gen();

            // Expected result using standard field multiplication
            let b_bigint = ArkBigInt::from(b_val);
            let expected_c = a * Fr::from(b_bigint);

            // Actual result using the function under test
            let result_c = a.mul_u64::<NPLUS1>(b_val);

            assert_eq!(
                result_c,
                expected_c,
                "mul_u64 failed: a = {}, b = {}\\nGot:      {}\\nExpected: {}\\nGot (Debug):      {:?}\\nExpected (Debug): {:?}", // Added Debug formatting
                a, b_val, result_c, expected_c, result_c, expected_c // Added vars for Debug
            );
        }
    }

    #[test]
    fn test_mul_i64_random() {
        let mut rng = test_rng();
        for _ in 0..100 {
            let a = Fr::rand(&mut rng);
            let b_val: i64 = rng.gen();

            // Expected result using standard field multiplication
            let expected_c = if b_val >= 0 {
                let b_bigint = ArkBigInt::from(b_val as u64);
                a * Fr::from(b_bigint)
            } else {
                let b_bigint = ArkBigInt::from(-b_val as u64);
                -(a * Fr::from(b_bigint))
            };

            // Actual result using the function under test
            let result_c = a.mul_i64::<NPLUS1>(b_val);

            assert_eq!(
                result_c, expected_c,
                "mul_i64 failed: a = {}, b = {}\nGot:      {}\nExpected: {}",
                a, b_val, result_c, expected_c
            );
        }
    }

    #[test]
    fn test_mul_i64_min_value() {
        // Explicitly exercise i64::MIN edge case (negation would overflow).
        let a = Fr::from(ArkBigInt::from(5u64));
        let b_val = i64::MIN;

        let expected_c = {
            // |i64::MIN| = 2^63
            let b_bigint = ArkBigInt::from(1u64 << 63);
            -(a * Fr::from(b_bigint))
        };
        let result_c = a.mul_i64::<NPLUS1>(b_val);
        assert_eq!(result_c, expected_c);
    }

    #[test]
    fn test_mul_u128_random() {
        let mut rng = test_rng();
        for _ in 0..100 {
            let a = Fr::rand(&mut rng);
            let b_val: u128 = rng.gen();

            // Expected result using standard field multiplication
            let b_bigint = ArkBigInt::from(b_val); // Convert u128 -> BigInt
            let expected_c = a * Fr::from(b_bigint);

            // Actual result using the function under test
            let result_c = a.mul_u128::<NPLUS1, NPLUS2>(b_val);

            assert_eq!(
                result_c, expected_c,
                "mul_u128 failed: a = {}, b = {}\nGot:      {}\nExpected: {}",
                a, b_val, result_c, expected_c
            );
        }
    }

    #[test]
    fn test_mul_i128_random() {
        let mut rng = test_rng();
        for _ in 0..100 {
            let a = Fr::rand(&mut rng);
            // Avoid i128::MIN as negation overflows
            let b_val: i128 = rng.gen_range(i128::MIN + 1..=i128::MAX);

            // Expected result using standard field multiplication
            let expected_c = if b_val >= 0 {
                let b_bigint = ArkBigInt::from(b_val as u128);
                a * Fr::from(b_bigint)
            } else {
                let b_bigint = ArkBigInt::from((-b_val) as u128);
                -(a * Fr::from(b_bigint))
            };

            // Actual result using the function under test
            let result_c = a.mul_i128::<NPLUS1, NPLUS2>(b_val);

            assert_eq!(
                result_c, expected_c,
                "mul_i128 failed: a = {}, b = {}\nGot:      {}\nExpected: {}",
                a, b_val, result_c, expected_c
            );
        }
    }

    #[test]
    fn test_mul_i128_min_value() {
        // Explicitly exercise i128::MIN edge case (negation would overflow).
        let a = Fr::from(ArkBigInt::from(7u64));
        let b_val = i128::MIN;

        let expected_c = {
            // |i128::MIN| = 2^127
            let b_bigint = ArkBigInt::from(1u128 << 127);
            -(a * Fr::from(b_bigint))
        };
        let result_c = a.mul_i128::<NPLUS1, NPLUS2>(b_val);
        assert_eq!(result_c, expected_c);
    }

    // Removed trailing-zero API tests due to API consolidation

    #[test]
    fn test_mont_macro_correctness() {
        // This test succeeds only on the secp256k1 curve.
        let (is_positive, limbs) = str_to_limbs_u64(
            "111192936301596926984056301862066282284536849596023571352007112326586892541694",
        );
        // Use secp256k1::Fr here (do not use the bn254 alias `Fr` above).
        let t = ark_test_curves::secp256k1::Fr::from_sign_and_limbs(is_positive, &limbs);

        let result: BigUint = t.into();
        let expected = BigUint::from_str(
            "111192936301596926984056301862066282284536849596023571352007112326586892541694",
        )
        .unwrap();

        assert_eq!(result, expected);
    }

    fn str_to_limbs_u64(num: &str) -> (bool, Vec<u64>) {
        let (sign, digits) = BigInt::from_str(num)
            .expect("could not parse to bigint")
            .to_radix_le(16);
        let limbs = digits
            .chunks(16)
            .map(|chunk| {
                let mut this = 0u64;
                for (i, hexit) in chunk.iter().enumerate() {
                    this += (*hexit as u64) << (4 * i);
                }
                this
            })
            .collect::<Vec<_>>();

        let sign_is_positive = sign != Sign::Minus;
        (sign_is_positive, limbs)
    }

    #[test]
    fn test_from_montgomery_reduce_paths_l8_l9_match_field_mul() {
        let mut rng = test_rng();
        for _ in 0..200 {
            let a = Fr::rand(&mut rng);
            let b = Fr::rand(&mut rng);

            let expected = a * b;

            // Compute 8-limb raw product of Montgomery residues
            let prod8 = a.0.mul_trunc::<4, 8>(&b.0);

            // Reduce via Montgomery reduction with L = 8
            let alt8 = Fr::montgomery_reduce_2n::<8>(prod8);
            assert_eq!(alt8, expected, "from_montgomery_reduce L=8 mismatch");

            // Zero-extend to 9 limbs and reduce with L = 9
            let prod9 = ark_test_curves::ark_ff::BigInt::<9>::zero_extend_from::<8>(&prod8);
            let alt9 = Fr::from_montgomery_reduce::<9, 5>(prod9);
            assert_eq!(alt9, expected, "from_montgomery_reduce L=9 mismatch");
        }
    }
}
