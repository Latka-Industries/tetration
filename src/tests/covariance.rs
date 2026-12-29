//! Population covariance / Pearson correlation (rank-2).

use crate::query::materialize::covariance::run_covariance_correlation;

#[test]
fn cov_3x2_obs_axis_0() {
    let values = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let shape = [3_u64, 2];
    let out = run_covariance_correlation(&values, &shape, 0, false).unwrap();
    let cov = out.covariance.unwrap();
    let p = 2;
    assert!((cov[0] - 8.0 / 3.0).abs() < 1e-9);
    assert!((cov[1] - 8.0 / 3.0).abs() < 1e-9);
    assert!((cov[p + 1] - 8.0 / 3.0).abs() < 1e-9);
}

fn corr(values: &[f64], shape: &[u64], axis: usize) -> Vec<f64> {
    run_covariance_correlation(values, shape, axis, true)
        .unwrap()
        .correlation
        .unwrap()
}

#[test]
fn constant_variable_is_nan_even_when_its_mean_rounds() {
    // The mean of three 0.1s rounds away from 0.1 and leaves a tiny variance.
    let values = [0.1, 0.1, 0.1, 1.0, 2.0, 3.0, 6.0, 4.0, 2.0];
    let c = corr(&values, &[3, 3], 1);
    for (i, v) in c.iter().enumerate() {
        assert_eq!(v.is_nan(), i / 3 == 0 || i % 3 == 0, "{i}: {c:?}");
    }
    assert!((c[4] - 1.0).abs() < 1e-12 && (c[8] - 1.0).abs() < 1e-12);
    assert!((c[5] + 1.0).abs() < 1e-12 && (c[7] + 1.0).abs() < 1e-12);
}

#[test]
fn single_observation_correlates_as_nan() {
    assert!(corr(&[1.0, 2.0], &[1, 2], 0).iter().all(|v| v.is_nan()));
    assert!(corr(&[5.0], &[1, 1], 1)[0].is_nan());
}
