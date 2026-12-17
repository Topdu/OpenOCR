// Standalone NVRTC input. All math and warp primitives are CUDA builtins.
constexpr unsigned FULL = 0xffffffffu;
constexpr int THREADS = 512;
constexpr int WARPS = THREADS / 32;
constexpr int ITEMS = 40;  // Up to 20,480 classes, including CTC special tokens.

__device__ __forceinline__ float warp_max(float x) {
    #pragma unroll
    for (int d = 16; d; d >>= 1)
        x = fmaxf(x, __shfl_down_sync(FULL, x, d));
    return x;
}

// One block per time step. Cache the row in registers and never materialize
// the [B,T,V] probability tensor. For finite logits max(p) = 1 / sum(exp(x-max)).
extern "C" __global__ __launch_bounds__(THREADS)
void ctc_top1_f32(const float* __restrict__ logits, float* __restrict__ scores,
                  int* __restrict__ ids, int classes) {
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const float neg_inf = -__int_as_float(0x7f800000);
    const float* row = logits + (long long)blockIdx.x * classes;
    __shared__ float maxima[WARPS], totals[WARPS], maximum;
    __shared__ int winners[WARPS];
    float values[ITEMS];
    float peak = neg_inf;
    #pragma unroll
    for (int i = 0; i < ITEMS; ++i) {
        int col = i * THREADS + t;
        values[i] = col < classes ? row[col] : neg_inf;
        peak = fmaxf(peak, values[i]);
    }
    peak = warp_max(peak);
    if (!lane) maxima[warp] = peak;
    __syncthreads();
    if (!warp) {
        float best = warp_max(lane < WARPS ? maxima[lane] : neg_inf);
        if (!lane) maximum = best;
    }
    __syncthreads();
    const float m = maximum;
    int winner = classes;
    float sums[4] = {0.f, 0.f, 0.f, 0.f};
    #pragma unroll
    for (int i = 0; i < ITEMS; ++i) {
        const int col = i * THREADS + t;
        if (values[i] == m && col < winner) winner = col;
        sums[i & 3] += expf(values[i] - m);
    }
    float total = (sums[0] + sums[1]) + (sums[2] + sums[3]);
    #pragma unroll
    for (int d = 16; d; d >>= 1) {
        total += __shfl_down_sync(FULL, total, d);
        int other = __shfl_down_sync(FULL, winner, d);
        winner = other < winner ? other : winner;
    }
    if (!lane) {
        totals[warp] = total;
        winners[warp] = winner;
    }
    __syncthreads();
    if (!warp) {
        total = lane < WARPS ? totals[lane] : 0.f;
        winner = lane < WARPS ? winners[lane] : classes;
        #pragma unroll
        for (int d = 16; d; d >>= 1) {
            total += __shfl_down_sync(FULL, total, d);
            int other = __shfl_down_sync(FULL, winner, d);
            winner = other < winner ? other : winner;
        }
        if (!lane) {
            scores[blockIdx.x] = 1.f / total;
            ids[blockIdx.x] = total > 0.f ? winner : 0;
        }
    }
}

// One warp per selected position. Lanes 0..13 gather coefficients once,
// then broadcast them to the lanes producing the 14 interleaved (x,y) pairs.
extern "C" __global__ void polygon_decode_f32(
        const float* __restrict__ coeff, const float* __restrict__ basis,
        const long long* __restrict__ indices, float* __restrict__ output,
        int n, int width, int area, float stride) {
    const int lane = threadIdx.x & 31;
    const int r = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (r >= n) return;
    const long long index = indices[r];
    if ((unsigned long long)index >= (unsigned long long)area) {
        // A malformed index must not read outside the feature map.
        if (lane < 28) output[r * 28 + lane] = __int_as_float(0x7fc00000);
        return;
    }
    const int p = (int)index;
    const float c = lane < 14 ? coeff[lane * area + p] : 0.f;
    float coord = 0.f;
    #pragma unroll
    for (int k = 0; k < 14; ++k) {
        const float v = __shfl_sync(FULL, c, k);
        if (lane < 28) coord = fmaf(v, basis[k * 28 + lane], coord);
    }
    if (lane < 28) {
        const int y = p / width;
        const int center = (lane & 1) ? y : p - y * width;
        output[r * 28 + lane] = (coord + (float)center) * stride;
    }
}
