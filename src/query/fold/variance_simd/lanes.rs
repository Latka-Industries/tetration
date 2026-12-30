//! Branch-free float reductions with independent accumulators, shaped so LLVM vectorizes them.

/// Independent `f64` accumulators per reduction.
const LANES: usize = 16;

/// Elements per block for two-pass and NaN-aware reductions (stays in L1).
pub(crate) const BLOCK: usize = 2048;

/// Float element promoted to `f64` for accumulation.
pub(crate) trait Lane: Copy {
    fn widen(self) -> f64;
    fn infinite(self) -> bool;
}

impl Lane for f32 {
    #[inline(always)]
    fn widen(self) -> f64 {
        f64::from(self)
    }
    #[inline(always)]
    fn infinite(self) -> bool {
        self.is_infinite()
    }
}

impl Lane for f64 {
    #[inline(always)]
    fn widen(self) -> f64 {
        self
    }
    #[inline(always)]
    fn infinite(self) -> bool {
        self.is_infinite()
    }
}

fn total<const N: usize>(acc: [f64; N]) -> f64 {
    acc.iter().fold(0.0, |s, &a| s + a)
}

pub(crate) fn sum<T: Lane>(vals: &[T]) -> f64 {
    let (groups, tail) = vals.as_chunks::<LANES>();
    let mut acc = [0.0f64; LANES];
    for g in groups {
        for (a, &v) in acc.iter_mut().zip(g) {
            *a += v.widen();
        }
    }
    tail.iter().fold(total(acc), |s, &v| s + v.widen())
}

pub(crate) fn sum_sumsq<T: Lane>(vals: &[T]) -> (f64, f64) {
    let (groups, tail) = vals.as_chunks::<8>();
    let mut acc = [0.0f64; 8];
    let mut sq = [0.0f64; 8];
    for g in groups {
        for ((a, q), &v) in acc.iter_mut().zip(&mut sq).zip(g) {
            let x = v.widen();
            *a += x;
            *q += x * x;
        }
    }
    tail.iter().fold((total(acc), total(sq)), |(s, q), &v| {
        let x = v.widen();
        (s + x, q + x * x)
    })
}

/// Sum and count of the non-NaN values.
pub(crate) fn nan_sum<T: Lane>(vals: &[T]) -> (f64, u64) {
    let mut s = 0.0;
    let mut skipped = 0u64;
    for block in vals.chunks(BLOCK) {
        let nans = block
            .iter()
            .map(|&v| u32::from(v.widen().is_nan()))
            .sum::<u32>();
        if nans == 0 {
            s += sum(block);
            continue;
        }
        skipped += u64::from(nans);
        s += masked(block, |x| x);
    }
    (s, vals.len() as u64 - skipped)
}

/// Sum of `f(x)` over the non-NaN values.
fn masked<T: Lane>(vals: &[T], f: impl Fn(f64) -> f64) -> f64 {
    let term = |v: T| {
        let x = v.widen();
        if x.is_nan() { 0.0 } else { f(x) }
    };
    let (groups, tail) = vals.as_chunks::<LANES>();
    let mut acc = [0.0f64; LANES];
    for g in groups {
        for (a, &v) in acc.iter_mut().zip(g) {
            *a += term(v);
        }
    }
    tail.iter().fold(total(acc), |s, &v| s + term(v))
}

/// Sum of squared deviations of the non-NaN values from `mean`.
/// `has_nan` must be true when any value is NaN.
pub(crate) fn nan_m2<T: Lane>(vals: &[T], mean: f64, has_nan: bool) -> f64 {
    if has_nan {
        return masked(vals, |x| (x - mean) * (x - mean));
    }
    let (groups, tail) = vals.as_chunks::<LANES>();
    let mut acc = [0.0f64; LANES];
    for g in groups {
        for (a, &v) in acc.iter_mut().zip(g) {
            let d = v.widen() - mean;
            *a += d * d;
        }
    }
    tail.iter().fold(total(acc), |s, &v| {
        let d = v.widen() - mean;
        s + d * d
    })
}

/// True when any value is ±inf. Each block is scanned without early exit so it vectorizes.
pub(crate) fn any_inf<T: Lane>(vals: &[T]) -> bool {
    vals.chunks(BLOCK)
        .any(|b| b.iter().fold(false, |hit, &v| hit | v.infinite()))
}

/// Number of NaN values.
pub(crate) fn nan_count<T: Lane>(vals: &[T]) -> usize {
    count_where(vals, |v| v.widen().is_nan())
}

/// Number of ±inf values.
pub(crate) fn inf_count<T: Lane>(vals: &[T]) -> usize {
    count_where(vals, |v| v.infinite())
}

/// A cheap presence scan skips clean blocks; the rest use vectorizable `u32` counters.
#[inline(always)]
fn count_where<T: Lane>(vals: &[T], hit: impl Fn(T) -> bool) -> usize {
    let mut total = 0;
    for b in vals.chunks(BLOCK) {
        if b.iter().fold(false, |any, &v| any | hit(v)) {
            total += b.iter().map(|&v| u32::from(hit(v))).sum::<u32>() as usize;
        }
    }
    total
}
