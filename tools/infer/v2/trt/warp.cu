// Batched uint8 RGB perspective sampling. See OpenCV 4.10 imgwarp.cpp,
// WarpPerspectiveInvoker and remapBicubic. The CPU supplies inverse maps and
// the 32 x 32 table of quantized two-dimensional cubic weights.
__device__ __forceinline__ int edge(int x, int n) {
    return x < 0 ? 0 : (x >= n ? n - 1 : x);
}

__device__ __forceinline__ int fixed_coord(double value) {
    return __double2int_rn(fmin(2147483647.0, fmax(-2147483648.0, value)));
}

__device__ __forceinline__ double project(
        const double* row, int base_x, int dx, int y) {
    // Match the original tile-relative FP64 evaluation order near 1/64 ties.
    return (row[0] * base_x + row[1] * y + row[2]) + row[0] * dx;
}

extern "C" __global__ void perspective_crops(
        const unsigned char* __restrict__ rgb, const double* __restrict__ meta,
        const short* __restrict__ weights, unsigned char* __restrict__ dst,
        int src_w, int src_h, int n) {
    const int owner = (int)meta[14 * n + blockIdx.x];
    const double* m = meta + 14 * owner;
    const int w = (int)m[9], h = (int)m[10], offset = (int)m[11];
    const int i = ((int)blockIdx.x - (int)m[12]) * (int)blockDim.x + threadIdx.x;
    if (i >= w * h) return;
    int x, y;
    if (2 * h >= 3 * w) {
        // Store rotated crops directly in np.rot90 (CCW) order.
        const int row = i / h;
        x = w - 1 - row;
        y = i - row * h;
    } else {
        y = i / w;
        x = i - y * w;
    }
    const int dx = x % (int)m[13];
    const int x0 = x - dx;
    const double z = project(m + 6, x0, dx, y);
    const double factor = z == 0.0 ? 0.0 : 32.0 / z;
    const int u = fixed_coord(project(m, x0, dx, y) * factor);
    const int v = fixed_coord(project(m + 3, x0, dx, y) * factor);
    const int left = (u >> 5) - 1, top = (v >> 5) - 1;
    const short* k = weights + 16 * (((v & 31) << 5) + (u & 31));
    int r = 16384, g = 16384, b = 16384;
    #pragma unroll
    for (int row = 0; row < 4; ++row) {
        const int ysrc = edge(top + row, src_h) * src_w;
        #pragma unroll
        for (int col = 0; col < 4; ++col) {
            const int p = 3 * (ysrc + edge(left + col, src_w));
            const int a = k[4 * row + col];
            r += a * (int)rgb[p];
            g += a * (int)rgb[p + 1];
            b += a * (int)rgb[p + 2];
        }
    }
    const int out = 3 * (offset + i);
    dst[out]     = (unsigned char)edge(r >> 15, 256);
    dst[out + 1] = (unsigned char)edge(g >> 15, 256);
    dst[out + 2] = (unsigned char)edge(b >> 15, 256);
}
