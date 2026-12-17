// OpenOCRv2 AR inference only. The Python wrapper validates all tensor layouts.
// NVRTC compiles this file without fast math or fused multiply-add contraction.
constexpr int HIDDEN = 384, HEADS = 12, DIM = 32;
constexpr unsigned FULL = 0xffffffffu;
using i64 = long long;

// One block per sequence. Token index and step stay on the device.
extern "C" __global__ void ar_embedding(
        const i64* tokens, const i64* pos, const float* table, float* output, int capacity) {
    const int b = blockIdx.x;
    const i64 token = tokens[b * (capacity + 1) + pos[0]];
    const int i = threadIdx.x;
    #pragma unroll
    for (int n = 0; n < 3; n++)
        output[b * HIDDEN + i + n * 128] = table[token * HIDDEN + i + n * 128];
}

// Q,K,V layout [B,3,12,32]. Cache layout [2,B,12,capacity,32].
// Explicitly round the individual products to preserve eager RoPE arithmetic.
extern "C" __global__ void ar_rotary_store(
        const float* qkv, const i64* pos, const float* cosines, const float* sines,
        float* cache, float* query, int capacity) {
    const int pair = threadIdx.x; // 192 pairs per sequence
    const int b = blockIdx.x, step = (int)pos[0];
    const int head = pair / (DIM / 2), inner = pair % (DIM / 2);
    const int at = step * (DIM / 2) + inner;
    const float c = cosines[at], s = sines[at];
    const float* input = qkv + b * 3 * HIDDEN + 2 * pair;
    float* q = query + b * HIDDEN + 2 * pair;
    float* k = cache + ((b * HEADS + head) * capacity + step) * DIM + 2 * inner;
    float* v = k + gridDim.x * HIDDEN * capacity;
    const float q0 = input[0], q1 = input[1];
    const float k0 = input[HIDDEN], k1 = input[HIDDEN + 1];
    q[0] = __fsub_rn(__fmul_rn(q0, c), __fmul_rn(q1, s));
    q[1] = __fadd_rn(__fmul_rn(q0, s), __fmul_rn(q1, c));
    k[0] = __fsub_rn(__fmul_rn(k0, c), __fmul_rn(k1, s));
    k[1] = __fadd_rn(__fmul_rn(k0, s), __fmul_rn(k1, c));
    v[0] = input[2 * HIDDEN];
    v[1] = input[2 * HIDDEN + 1];
}

// A single warp updates all rows and the batch stop counter. Empty lanes
// contribute zero. Only the final counter of a block is read by the host.
extern "C" __global__ void ar_commit(
        const i64* ids, const float* probs, i64* tokens, float* scores, i64* first,
        i64* pos, i64* length, int batch, int capacity, int eos) {
    const int lane = threadIdx.x;
    const int step = __shfl_sync(FULL, lane == 0 ? (int)pos[0] : 0, 0);
    int until = 0;
    if (lane < batch) {
        const i64 token = ids[lane];
        tokens[lane * (capacity + 1) + step + 1] = token;
        scores[lane * capacity + step] = probs[lane];
        until = (int)first[lane];
        if (token == eos && step + 1 < until) {
            until = step + 1;
            first[lane] = until;
        }
    }
    #pragma unroll
    for (int delta = 16; delta; delta >>= 1) {
        const int other = __shfl_down_sync(FULL, until, delta);
        until = until > other ? until : other;
    }
    if (!lane) {
        pos[0] = step + 1;
        length[0] = until;
    }
}

// Optional FP32-only RMSNorm. The reduction order can differ from ATen.
extern "C" __global__ void ar_rms384(
        const float* x, const float* weight, float* y, float eps) {
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int i = blockIdx.x * HIDDEN + t;
    const float a = x[i], b = x[i + 128], c = x[i + 256];
    __shared__ float partial[4], inv;
    float total = a * a + b * b + c * c;
    #pragma unroll
    for (int d = 16; d; d >>= 1)
        total += __shfl_down_sync(FULL, total, d);
    if (!lane) partial[warp] = total;
    __syncthreads();
    if (!warp) {
        total = lane < 4 ? partial[lane] : 0.f;
        total += __shfl_down_sync(FULL, total, 2);
        total += __shfl_down_sync(FULL, total, 1);
        if (!lane) inv = rsqrtf(total / 384.f + eps);
    }
    __syncthreads();
    y[i] = (a * inv) * weight[t];
    y[i + 128] = (b * inv) * weight[t + 128];
    y[i + 256] = (c * inv) * weight[t + 256];
}
