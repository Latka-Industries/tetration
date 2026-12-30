//! `f32` SIMD sum/sumsq and min/max vs scalar reference.

use crate::query::fold::variance_simd::{
    f16_min_max, f16_sum_sumsq, f32_min_max, f32_sum_sumsq, i32_sum_sumsq, i64_sum_sumsq,
    scalar_f32_min_max, scalar_f32_sum_sumsq, scalar_i32_sum_sumsq, scalar_i64_sum_sumsq,
    scalar_u8_sum_sumsq, scalar_u16_sum_sumsq, scalar_u32_sum_sumsq, scalar_u64_sum_sumsq,
    u8_sum_sumsq, u16_sum_sumsq, u32_sum_sumsq, u64_sum_sumsq,
};

#[test]
fn empty_slice() {
    assert_eq!(f32_sum_sumsq(&[]), (0.0, 0.0));
}

#[test]
fn matches_scalar_reference() {
    let vals: Vec<f32> = (0..10_000).map(|i| (i as f32) * 0.001 - 5.0).collect();
    let scalar = scalar_f32_sum_sumsq(&vals);
    let fast = f32_sum_sumsq(&vals);
    assert!((scalar.0 - fast.0).abs() < 1e-6);
    assert!((scalar.1 - fast.1).abs() < 1e-3);
}

#[test]
fn min_max_matches_scalar_reference() {
    let vals: Vec<f32> = (0..10_000).map(|i| (i as f32) * 0.001 - 5.0).collect();
    let scalar = scalar_f32_min_max(&vals);
    let fast = f32_min_max(&vals);
    assert_eq!(scalar.0, fast.0);
    assert_eq!(scalar.1, fast.1);
}

#[test]
fn i32_sum_sumsq_matches_scalar_reference() {
    let vals: Vec<i32> = (0..10_000).map(|i| i - 5_000).collect();
    let scalar = scalar_i32_sum_sumsq(&vals);
    let fast = i32_sum_sumsq(&vals);
    assert!((scalar.0 - fast.0).abs() < 1e-6);
    assert!((scalar.1 - fast.1).abs() < 1e-3);
}

#[test]
fn u8_sum_sumsq_matches_scalar_reference() {
    let vals: Vec<u8> = (0..10_000).map(|i| (i % 256) as u8).collect();
    let scalar = scalar_u8_sum_sumsq(&vals);
    let fast = u8_sum_sumsq(&vals);
    assert!((scalar.0 - fast.0).abs() < 1e-6);
    assert!((scalar.1 - fast.1).abs() < 1e-3);
}

#[test]
fn u16_sum_sumsq_matches_scalar_reference() {
    let vals: Vec<u16> = (0..10_000).map(|i| (i % 40_000) as u16).collect();
    let scalar = scalar_u16_sum_sumsq(&vals);
    let fast = u16_sum_sumsq(&vals);
    assert!((scalar.0 - fast.0).abs() < 1e-6);
    assert!((scalar.1 - fast.1).abs() < 1e-3);
}

#[test]
fn i64_sum_sumsq_matches_scalar_reference() {
    let vals: Vec<i64> = (0..10_000).map(|i| i64::from(i - 5_000)).collect();
    let scalar = scalar_i64_sum_sumsq(&vals);
    let fast = i64_sum_sumsq(&vals);
    assert!((scalar.0 - fast.0).abs() < 1e-6);
    assert!((scalar.1 - fast.1).abs() < 1e-3);
}

#[test]
fn u32_sum_sumsq_matches_scalar_reference() {
    let vals: Vec<u32> = (0..10_000).map(|i| i % 100_000).collect();
    let scalar = scalar_u32_sum_sumsq(&vals);
    let fast = u32_sum_sumsq(&vals);
    assert!((scalar.0 - fast.0).abs() < 1e-6);
    assert!((scalar.1 - fast.1).abs() < 1e-3);
}

#[test]
fn u64_sum_sumsq_matches_scalar_reference() {
    let vals: Vec<u64> = (0..10_000).map(|i| i as u64).collect();
    let scalar = scalar_u64_sum_sumsq(&vals);
    let fast = u64_sum_sumsq(&vals);
    assert!((scalar.0 - fast.0).abs() < 1e-6);
    assert!((scalar.1 - fast.1).abs() < 1e-3);
}

#[test]
fn f16_sum_sumsq_matches_scalar_chunks() {
    let vals: Vec<half::f16> = (0..10_000)
        .map(|i| half::f16::from_f32((i as f32) * 0.01 - 50.0))
        .collect();
    let mut sum = 0.0f64;
    let mut sumsq = 0.0f64;
    for v in &vals {
        let x = f64::from(f32::from(*v));
        sum += x;
        sumsq += x * x;
    }
    let fast = f16_sum_sumsq(&vals);
    assert!((sum - fast.0).abs() < 1e-3);
    assert!((sumsq - fast.1).abs() < 1e-2);
    let (min, max) = f16_min_max(&vals);
    assert!(min <= max);
}

#[test]
fn lane_kernels_handle_tails_and_special_values() {
    use crate::query::fold::variance_simd::{
        any_inf, f32_sum, f64_sum, inf_count, nan_count, nan_m2, nan_sum,
    };

    for len in [0_usize, 1, 7, 8, 15, 16, 17, 2047, 2048, 5000] {
        let clean: Vec<f32> = (0..len).map(|i| (i % 19) as f32 - 4.0).collect();
        let wide: Vec<f64> = clean.iter().map(|&v| f64::from(v)).collect();
        let want: f64 = wide.iter().sum();
        assert_eq!(f32_sum(&clean), want);
        assert_eq!(f64_sum(&wide), want);
        assert_eq!(f32_sum_sumsq(&clean), scalar_f32_sum_sumsq(&clean));
        assert_eq!(nan_sum(&clean), (want, len as u64));
        assert!(!any_inf(&clean));
        let m2: f64 = wide.iter().map(|x| (x - 2.0) * (x - 2.0)).sum();
        assert_eq!(nan_m2(&clean, 2.0, 0), m2);

        let holed: Vec<f32> = clean
            .iter()
            .enumerate()
            .map(|(i, &v)| if i % 5 == 0 { f32::NAN } else { v })
            .collect();
        let kept: Vec<f64> = holed
            .iter()
            .filter(|v| !v.is_nan())
            .map(|&v| f64::from(v))
            .collect();
        assert_eq!(
            nan_sum(&holed),
            (kept.iter().sum::<f64>(), kept.len() as u64)
        );
        let m2: f64 = kept.iter().map(|x| (x - 2.0) * (x - 2.0)).sum();
        assert_eq!(nan_m2(&holed, 2.0, (len - kept.len()) as u64), m2);
        assert_eq!(f32_min_max(&holed), scalar_f32_min_max(&holed));
        assert!(!any_inf(&holed));
        assert_eq!(nan_count(&holed), len - kept.len());
        assert_eq!(inf_count(&holed), 0);

        for at in [0, len / 2, len.saturating_sub(1)] {
            if len > 0 {
                let mut spiked = holed.clone();
                spiked[at] = f32::NEG_INFINITY;
                assert!(any_inf(&spiked));
                assert_eq!(inf_count(&spiked), 1);
            }
        }
    }
}

#[test]
fn nan_std_slab_matches_per_element_welford() {
    use crate::query::fold::reduction::{ReductionKind as K, ValueAccum};

    let offset: Vec<f64> = (0..10_000)
        .map(|i| {
            if i % 11 == 3 {
                f64::NAN
            } else {
                1e9 + f64::from(i % 7) * 0.25
            }
        })
        .collect();
    let mut lone = vec![f64::NAN; 5000];
    lone[4321] = 3.0;
    let mut inf = offset.clone();
    inf[3000] = f64::INFINITY;
    let cases = [offset, lone, inf, vec![f64::NAN; 100], vec![f64::INFINITY]];
    for vals in &cases {
        for op in [K::NanStd, K::NanMean] {
            let mut slow = ValueAccum::default();
            for &v in vals {
                slow.push_kind(v, op);
            }
            let mut fast = ValueAccum::default();
            fast.push_f64_le_bytes(bytemuck::cast_slice(vals), op);
            let (a, b) = (slow.finish_f64(op), fast.finish_f64(op));
            assert!(
                (a.is_nan() && b.is_nan()) || a == b || (a - b).abs() <= 1e-5 * a.abs().max(1.0),
                "{op:?}: {a} != {b}"
            );
        }
    }
}

#[test]
fn nan_kernels_handle_mixed_clean_and_holed_blocks() {
    use crate::query::fold::reduction::{ReductionKind as K, ValueAccum};
    use crate::query::fold::variance_simd::{nan_m2, nan_sum};

    let vals: Vec<f64> = (0..10_000)
        .map(|i| {
            if (2048..6000).contains(&i) && i % 3 == 0 {
                f64::NAN
            } else {
                f64::from(i % 9)
            }
        })
        .collect();
    let kept: Vec<f64> = vals.iter().copied().filter(|v| !v.is_nan()).collect();
    let nans = (vals.len() - kept.len()) as u64;
    assert_eq!(
        nan_sum(&vals),
        (kept.iter().sum::<f64>(), kept.len() as u64)
    );
    let m2: f64 = kept.iter().map(|x| (x - 3.0) * (x - 3.0)).sum();
    assert_eq!(nan_m2(&vals, 3.0, nans), m2);

    // Finite values whose sum overflows keep the per-element result.
    let huge = [f64::MAX, f64::MAX, f64::NAN];
    let mut slow = ValueAccum::default();
    for v in huge {
        slow.push_kind(v, K::NanStd);
    }
    let mut fast = ValueAccum::default();
    fast.push_f64_le_bytes(bytemuck::cast_slice(&huge), K::NanStd);
    assert_eq!(slow.finish_f64(K::NanStd), fast.finish_f64(K::NanStd));
}
