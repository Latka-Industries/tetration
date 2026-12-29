//! Block-reduction kernels shared by the CUDA (NVRTC) and ROCm (HIPRTC) backends.

/// Threads per block; must match `sdata[256]` in the kernels.
pub(crate) const BLOCK_THREADS: u32 = 256;
/// Upper bound on blocks per launch; each thread then strides over several elements.
const MAX_BLOCKS: u32 = 1024;
/// Keeps the kernels' `int` loop index from overflowing on the last stride.
pub(crate) const MAX_ELEMENTS: usize = (i32::MAX as usize) - (MAX_BLOCKS * BLOCK_THREADS) as usize;

/// Blocks to launch for `n` elements.
pub(crate) fn grid_dim(n: u32) -> u32 {
    n.div_ceil(BLOCK_THREADS).clamp(1, MAX_BLOCKS)
}

/// Whether `logical_bytes` is over the share of `free` device memory one buffer may use.
pub(crate) fn exceeds_budget(logical_bytes: usize, free: usize) -> bool {
    let limit = ((free as f64) * super::GPU_VRAM_BUFFER_FRACTION) as u64;
    logical_bytes as u64 > limit || logical_bytes / size_of::<f32>() > MAX_ELEMENTS
}

pub(crate) const KERNEL_SRC: &str = r#"
extern "C" __global__ void block_reduce_sum(const float* in, float* out, int n) {
    __shared__ float sdata[256];
    int tid = threadIdx.x;
    float acc = 0.f;
    for (int i = blockIdx.x * blockDim.x + tid; i < n; i += blockDim.x * gridDim.x) {
        acc += in[i];
    }
    sdata[tid] = acc;
    __syncthreads();
    for (int offset = blockDim.x / 2; offset > 0; offset >>= 1) {
        if (tid < offset) {
            sdata[tid] += sdata[tid + offset];
        }
        __syncthreads();
    }
    if (tid == 0) {
        out[blockIdx.x] = sdata[0];
    }
}

extern "C" __global__ void block_reduce_min(const float* in, float* out, int n) {
    __shared__ float sdata[256];
    int tid = threadIdx.x;
    float acc = __int_as_float(0x7f800000);
    for (int i = blockIdx.x * blockDim.x + tid; i < n; i += blockDim.x * gridDim.x) {
        acc = fminf(acc, in[i]);
    }
    sdata[tid] = acc;
    __syncthreads();
    for (int offset = blockDim.x / 2; offset > 0; offset >>= 1) {
        if (tid < offset) {
            sdata[tid] = fminf(sdata[tid], sdata[tid + offset]);
        }
        __syncthreads();
    }
    if (tid == 0) {
        out[blockIdx.x] = sdata[0];
    }
}

extern "C" __global__ void block_reduce_max(const float* in, float* out, int n) {
    __shared__ float sdata[256];
    int tid = threadIdx.x;
    float acc = -__int_as_float(0x7f800000);
    for (int i = blockIdx.x * blockDim.x + tid; i < n; i += blockDim.x * gridDim.x) {
        acc = fmaxf(acc, in[i]);
    }
    sdata[tid] = acc;
    __syncthreads();
    for (int offset = blockDim.x / 2; offset > 0; offset >>= 1) {
        if (tid < offset) {
            sdata[tid] = fmaxf(sdata[tid], sdata[tid + offset]);
        }
        __syncthreads();
    }
    if (tid == 0) {
        out[blockIdx.x] = sdata[0];
    }
}
"#;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn budget_uses_free_memory_and_index_limit() {
        assert!(!exceeds_budget(800, 1000));
        assert!(exceeds_budget(900, 1000));
        assert!(exceeds_budget((MAX_ELEMENTS + 1) * 4, usize::MAX));
    }

    #[test]
    fn grid_is_bounded() {
        assert_eq!(grid_dim(1), 1);
        assert_eq!(grid_dim(257), 2);
        assert_eq!(grid_dim(u32::MAX), MAX_BLOCKS);
    }
}
