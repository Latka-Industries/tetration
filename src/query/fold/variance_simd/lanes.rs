//! Branch-free float reductions with independent accumulators, shaped so LLVM vectorizes them.

/// Independent `f64` accumulators per reduction.
const LANES: usize = 16;

/// Elements per block for two-pass and NaN-aware reductions (stays in L1).
pub(crate) const BLOCK: usize = 2048;

/// Float element promoted to `f64` for accumulation.
pub(crate) trait Lane: Copy {
    fn widen(self) -> f64;
    fn nan(self) -> bool;
    fn infinite(self) -> bool;
}

impl Lane for f32 {
    #[inline(always)]
    fn widen(self) -> f64 {
        f64::from(self)
    }
    #[inline(always)]
    fn nan(self) -> bool {
        self.is_nan()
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
    fn nan(self) -> bool {
        self.is_nan()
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

/// Masked loops run faster with fewer lanes, and test for NaN before widening.
const MASKED_LANES: usize = 8;

/// Sum and count of the non-NaN values.
pub(crate) fn nan_sum<T: Lane>(vals: &[T]) -> (f64, u64) {
    let (mut s, mut kept, mut expect_nan) = (0.0, 0, false);
    for block in vals.chunks(BLOCK) {
        let (bs, bk) = nan_sum_block(block, &mut expect_nan);
        s += bs;
        kept += bk;
    }
    (s, kept)
}

/// [`nan_sum`] over at most [`BLOCK`] values. `expect_nan` carries over between blocks:
/// the cheap probe for clean data is skipped while recent blocks held NaNs.
pub(crate) fn nan_sum_block<T: Lane>(block: &[T], expect_nan: &mut bool) -> (f64, u64) {
    debug_assert!(block.len() <= BLOCK);
    if !*expect_nan && !block.iter().fold(false, |any, &v| any | v.nan()) {
        return (sum(block), block.len() as u64);
    }
    let (groups, tail) = block.as_chunks::<MASKED_LANES>();
    let mut acc = [0.0f64; MASKED_LANES];
    let mut nans = [0u32; MASKED_LANES];
    for g in groups {
        for ((a, n), &v) in acc.iter_mut().zip(&mut nans).zip(g) {
            *n += u32::from(v.nan());
            *a += if v.nan() { 0.0 } else { v.widen() };
        }
    }
    let mut s = total(acc);
    let mut skipped = u64::from(nans.iter().sum::<u32>());
    for &v in tail {
        if v.nan() {
            skipped += 1;
        } else {
            s += v.widen();
        }
    }
    *expect_nan = skipped > 0;
    (s, block.len() as u64 - skipped)
}

/// Sum of squared deviations of the non-NaN values from `mean`.
/// `nans` is the number of NaN values in `vals`.
pub(crate) fn nan_m2<T: Lane>(vals: &[T], mean: f64, nans: u64) -> f64 {
    if nans > 0 {
        let term = |v: T| {
            let d = v.widen() - mean;
            if v.nan() { 0.0 } else { d * d }
        };
        let (groups, tail) = vals.as_chunks::<MASKED_LANES>();
        let mut acc = [0.0f64; MASKED_LANES];
        for g in groups {
            for (a, &v) in acc.iter_mut().zip(g) {
                *a += term(v);
            }
        }
        return tail.iter().fold(total(acc), |s, &v| s + term(v));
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
    count_where(vals, |v| v.nan())
}

/// Number of ±inf values.
pub(crate) fn inf_count<T: Lane>(vals: &[T]) -> usize {
    count_where(vals, |v| v.infinite())
}

/// `u32` counters per block vectorize better than `Iterator::count`.
#[inline(always)]
fn count_where<T: Lane>(vals: &[T], hit: impl Fn(T) -> bool) -> usize {
    vals.chunks(BLOCK)
        .map(|b| b.iter().fold(0u32, |n, &v| n + u32::from(hit(v))) as usize)
        .sum()
}
