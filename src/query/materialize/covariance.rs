//! Population covariance / correlation along one observation axis (tier C).

use crate::query::types::{OperationPreviewFields, TetError};

/// Max variables (matrix side length) for covariance / correlation.
pub(crate) const MAX_COVARIANCE_VARS: u32 = 1024;

const SINGLE_OBS_AXIS_MSG: &str =
    "covariance/correlation require exactly one observation axis (e.g. `\"axis\": 0`)";

/// Require exactly one axis label (parse-time / pre–name-resolution).
pub(crate) fn require_single_observation_axis(axes: &[String]) -> Result<(), TetError> {
    if axes.len() != 1 {
        return Err(TetError::Validation(SINGLE_OBS_AXIS_MSG.into()));
    }
    Ok(())
}

/// Parse the single observation-axis index (decimal, post–name-resolution).
pub(crate) fn observation_axis_index(axes: &[String]) -> Result<usize, TetError> {
    require_single_observation_axis(axes)?;
    axes[0]
        .parse()
        .map_err(|_| TetError::Validation("invalid observation axis index".into()))
}

#[derive(Debug, Clone, Copy)]
struct Matrix2dLayout {
    n_obs: usize,
    n_var: usize,
    obs_axis: usize,
    stride: usize,
}

fn matrix_layout(shape: &[u64], obs_axis: usize) -> Result<Matrix2dLayout, TetError> {
    if shape.len() != 2 {
        return Err(TetError::Validation(format!(
            "covariance/correlation require a rank-2 logical selection (got rank {})",
            shape.len()
        )));
    }
    let s0 = usize::try_from(shape[0])
        .map_err(|_| TetError::Validation("shape axis 0 overflow".into()))?;
    let s1 = usize::try_from(shape[1])
        .map_err(|_| TetError::Validation("shape axis 1 overflow".into()))?;
    if obs_axis > 1 {
        return Err(TetError::Validation(format!(
            "observation axis index {obs_axis} out of range for rank 2"
        )));
    }
    let (n_obs, n_var) = if obs_axis == 0 { (s0, s1) } else { (s1, s0) };
    if n_obs == 0 || n_var == 0 {
        return Err(TetError::Validation(
            "covariance/correlation require non-empty observation and variable axes".into(),
        ));
    }
    let n_var_u32 = u32::try_from(n_var)
        .map_err(|_| TetError::Validation("variable axis length overflow".into()))?;
    if n_var_u32 > MAX_COVARIANCE_VARS {
        return Err(TetError::Validation(format!(
            "variable axis length {n_var} exceeds maximum {MAX_COVARIANCE_VARS}"
        )));
    }
    Ok(Matrix2dLayout {
        n_obs,
        n_var,
        obs_axis,
        stride: s1,
    })
}

/// Stored element that tier-C statistics read as `f64`.
pub(crate) trait StatElem: bytemuck::Pod {
    fn stat(self) -> f64;
}

macro_rules! stat_elem {
    ($($t:ty => |$v:ident| $e:expr),* $(,)?) => {$(
        impl StatElem for $t {
            #[inline]
            fn stat(self) -> f64 {
                let $v = self;
                $e
            }
        }
    )*};
}

stat_elem! {
    f64 => |v| v,
    f32 => |v| f64::from(v),
    half::f16 => |v| f64::from(v),
    i16 => |v| f64::from(v),
    i32 => |v| f64::from(v),
    i64 => |v| v as f64,
    u8 => |v| f64::from(v),
    u16 => |v| f64::from(v),
    u32 => |v| f64::from(v),
    u64 => |v| v as f64,
}

#[inline]
fn value_at<T: StatElem>(values: &[T], layout: Matrix2dLayout, sample: usize, var: usize) -> f64 {
    let li = if layout.obs_axis == 0 {
        sample * layout.stride + var
    } else {
        var * layout.stride + sample
    };
    values[li].stat()
}

fn population_covariance_matrix<T: StatElem>(
    values: &[T],
    layout: Matrix2dLayout,
) -> Result<Vec<f64>, TetError> {
    let Matrix2dLayout { n_obs, n_var, .. } = layout;
    let mut means = vec![0.0; n_var];
    for (j, mean) in means.iter_mut().enumerate() {
        let mut sum = 0.0;
        for i in 0..n_obs {
            let v = value_at(values, layout, i, j);
            if !v.is_finite() {
                return Err(TetError::Validation(
                    "covariance/correlation require finite values in the logical selection".into(),
                ));
            }
            sum += v;
        }
        *mean = sum / n_obs as f64;
    }
    let mut cov = vec![0.0; n_var * n_var];
    for j in 0..n_var {
        for k in 0..n_var {
            let mut acc = 0.0;
            for i in 0..n_obs {
                let dj = value_at(values, layout, i, j) - means[j];
                let dk = value_at(values, layout, i, k) - means[k];
                acc += dj * dk;
            }
            cov[j * n_var + k] = acc / n_obs as f64;
        }
    }
    Ok(cov)
}

/// Whether every observation of variable `var` is equal. Comparing the observations
/// catches constant variables whose rounded mean leaves a tiny nonzero variance.
#[allow(clippy::float_cmp)]
fn is_constant<T: StatElem>(values: &[T], layout: Matrix2dLayout, var: usize) -> bool {
    let first = value_at(values, layout, 0, var);
    (1..layout.n_obs).all(|i| value_at(values, layout, i, var) == first)
}

/// Pearson correlation. Every entry that involves a constant variable, including its
/// diagonal, is undefined and comes back as NaN.
fn correlation_from_covariance(cov: &[f64], n_var: usize, constant: &[bool]) -> Vec<f64> {
    let mut out = vec![0.0; n_var * n_var];
    let mut std = vec![0.0; n_var];
    for j in 0..n_var {
        let v = cov[j * n_var + j];
        std[j] = if v > 0.0 && !constant[j] {
            v.sqrt()
        } else {
            0.0
        };
    }
    for j in 0..n_var {
        for k in 0..n_var {
            let idx = j * n_var + k;
            if std[j] == 0.0 || std[k] == 0.0 {
                out[idx] = f64::NAN;
            } else if j == k {
                out[idx] = 1.0;
            } else {
                out[idx] = cov[idx] / (std[j] * std[k]);
            }
        }
    }
    out
}

fn matrix_preview_fields(
    element_count: usize,
    order: u64,
    correlation: bool,
    matrix: Vec<f64>,
) -> OperationPreviewFields {
    let mut fields = OperationPreviewFields {
        element_count: Some(element_count),
        ..OperationPreviewFields::default()
    };
    if correlation {
        fields.correlation_order = Some(order);
        fields.correlation = Some(matrix);
    } else {
        fields.covariance_order = Some(order);
        fields.covariance = Some(matrix);
    }
    fields
}

#[cfg(test)]
pub(crate) fn run_covariance_correlation(
    values: &[f64],
    shape: &[u64],
    obs_axis: usize,
    correlation: bool,
) -> Result<OperationPreviewFields, TetError> {
    run_covariance_correlation_on(values, shape, obs_axis, correlation)
}

pub(crate) fn run_covariance_correlation_on<T: StatElem>(
    values: &[T],
    shape: &[u64],
    obs_axis: usize,
    correlation: bool,
) -> Result<OperationPreviewFields, TetError> {
    let layout = matrix_layout(shape, obs_axis)?;
    let cov = population_covariance_matrix(values, layout)?;
    let order = u64::try_from(layout.n_var)
        .map_err(|_| TetError::Validation("covariance matrix order overflow".into()))?;
    let matrix = if correlation {
        let constant: Vec<bool> = (0..layout.n_var)
            .map(|j| is_constant(values, layout, j))
            .collect();
        correlation_from_covariance(&cov, layout.n_var, &constant)
    } else {
        cov
    };
    Ok(matrix_preview_fields(
        values.len(),
        order,
        correlation,
        matrix,
    ))
}
