use super::super::{ReductionKind, WelfordAccum};
use super::ValueAccum;
use crate::query::fold::variance_simd::{self, Lane};

impl ValueAccum {
    pub(super) fn values_equal_fill(v: f64, fill: f64) -> bool {
        if fill.is_nan() {
            v.is_nan()
        } else {
            #[allow(clippy::float_cmp)]
            {
                v == fill
            }
        }
    }

    pub(super) fn merge_slab_min_max(&mut self, slab_min: f64, slab_max: f64) {
        // Kernels skip NaN and start from (±inf), so an all-NaN slab arrives inverted.
        let (slab_min, slab_max) = if slab_min > slab_max {
            (f64::NAN, f64::NAN)
        } else {
            (slab_min, slab_max)
        };
        if self.have_min_max {
            self.min = self.min.min(slab_min);
            self.max = self.max.max(slab_max);
        } else {
            self.min = slab_min;
            self.max = slab_max;
            self.have_min_max = true;
        }
    }

    pub(super) fn push_null_count_values(
        &mut self,
        len: usize,
        values: impl IntoIterator<Item = f64>,
        fill: f64,
    ) {
        self.count += len;
        for v in values {
            if Self::values_equal_fill(v, fill) {
                self.match_count += 1;
            }
        }
    }

    pub(super) fn push_match_count_slice(&mut self, len: usize, matches: usize) {
        self.count += len;
        self.match_count += matches;
    }

    pub(super) fn push_all_finite_slice<V>(&mut self, vals: &[V], is_finite: impl Fn(V) -> bool)
    where
        V: Copy,
    {
        self.count += vals.len();
        if !self.all_finite {
            return;
        }
        for &v in vals {
            if !is_finite(v) {
                self.all_finite = false;
                return;
            }
        }
    }

    pub(super) fn push_any_nan_slice<V>(&mut self, vals: &[V], is_nan: impl Fn(V) -> bool)
    where
        V: Copy,
    {
        self.count += vals.len();
        self.any_nan = self.any_nan || vals.iter().any(|&v| is_nan(v));
    }

    /// When `kind` is a predicate whose answer is already final, count `len` more
    /// elements without looking at them and return true.
    pub(crate) fn skip_if_decided(&mut self, len: usize, kind: ReductionKind) -> bool {
        let decided = match kind {
            ReductionKind::AnyInf => self.any_inf,
            ReductionKind::AnyNan => self.any_nan,
            ReductionKind::AllFinite => !self.all_finite,
            _ => false,
        };
        if decided {
            self.count += len;
        }
        decided
    }

    pub(super) fn push_any_inf_slice<V: Lane>(&mut self, vals: &[V]) {
        self.count += vals.len();
        self.any_inf = self.any_inf || variance_simd::any_inf(vals);
    }

    pub(super) fn push_nan_mean_slice<V: Lane>(&mut self, vals: &[V]) {
        let (sum, kept) = variance_simd::nan_sum(vals);
        self.count += vals.len();
        self.finite_count += kept as usize;
        self.sum += sum;
    }

    /// Two-pass centered variance per cache-sized block, merged with Chan's formula.
    pub(super) fn push_nan_std_slice<V: Lane>(&mut self, vals: &[V]) {
        let mut expect_nan = false;
        for block in vals.chunks(variance_simd::LANE_BLOCK) {
            let (sum, kept) = variance_simd::nan_sum_block(block, &mut expect_nan);
            if kept > 0 && !sum.is_finite() && variance_simd::any_inf(block) {
                // Any infinity makes the variance NaN.
                self.count += block.len();
                self.finite_count += kept as usize;
                self.welford
                    .merge_from(&WelfordAccum::from_parts(kept as f64, f64::NAN, f64::NAN));
                continue;
            }
            if kept > 0 && !sum.is_finite() {
                // Overflowing sum of finite values: keep the per-element result.
                self.push_nan_std_values(block.iter().map(|&v| v.widen()));
                continue;
            }
            self.count += block.len();
            if kept > 0 {
                self.finite_count += kept as usize;
                let n = kept as f64;
                let mean = sum / n;
                let m2 = variance_simd::nan_m2(block, mean, block.len() as u64 - kept);
                self.welford
                    .merge_from(&WelfordAccum::from_parts(n, mean, m2));
            }
        }
    }

    pub(super) fn push_min_max_f64_slice(&mut self, vals: &[f64]) {
        self.count += vals.len();
        for &v in vals {
            if self.have_min_max {
                self.min = self.min.min(v);
                self.max = self.max.max(v);
            } else {
                self.min = v;
                self.max = v;
                self.have_min_max = true;
            }
        }
    }

    pub(super) fn push_nan_mean_values(&mut self, values: impl IntoIterator<Item = f64>) {
        for v in values {
            self.count += 1;
            if !v.is_nan() {
                self.finite_count += 1;
                self.sum += v;
            }
        }
    }

    pub(super) fn push_nan_std_values(&mut self, values: impl IntoIterator<Item = f64>) {
        for v in values {
            self.count += 1;
            if !v.is_nan() {
                self.finite_count += 1;
                self.welford.push(v);
            }
        }
    }
}
