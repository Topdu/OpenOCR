// Bilinear RGB resampling with the pixel centers, antialias support, weight
// precision and intermediate rounding of Pillow 12.3.0 libImaging/Resample.c.
// https://github.com/python-pillow/Pillow/blob/12.3.0/src/libImaging/Resample.c
constexpr int FRACTION = 22;
constexpr int HALF_LSB = 1 << (FRACTION - 1);

__device__ __forceinline__ double triangle(int src, double center, double inv) {
    double d = fabs(((double)src - center + 0.5) * inv);
    return d < 1.0 ? 1.0 - d : 0.0;
}

// One thread builds one column of an axis table. Store each tap across all
// destinations so a horizontal warp reads adjacent coefficients.
extern "C" __global__ void make_filters(
        int* table, int src_w, int src_h, int w, int h, int offset_y) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= w + h) return;
    const bool vertical = i >= w;
    const int in_len = vertical ? src_h : src_w;
    const int out_len = vertical ? h : w;
    if (vertical) {
        i -= w;
        table += offset_y;
    }
    const double scale = (double)in_len / (double)out_len;
    const double support = scale > 1.0 ? scale : 1.0;
    const double inv = 1.0 / support;
    const double center = ((double)i + 0.5) * scale;
    int first = (int)(center - support + 0.5);
    int limit = (int)(center + support + 0.5);
    if (first < 0) first = 0;
    if (limit > in_len) limit = in_len;
    table[i] = first;
    table[out_len + i] = limit - first;
    double sum = 0.0;
    for (int p = first; p < limit; ++p) sum += triangle(p, center, inv);
    for (int p = first; p < limit; ++p) {
        double normalized = triangle(p, center, inv) / sum;
        table[(p - first + 2) * out_len + i] = (int)(normalized * (1 << FRACTION) + 0.5);
    }
}

__device__ __forceinline__ int rounded(int value) {
    // All weights are nonnegative.
    const int v = value >> FRACTION;
    return v > 255 ? 255 : v;
}

// The horizontal result must be rounded to bytes before the vertical pass.
// Pack RGB in one 32-bit word for coalesced intermediate reads.
extern "C" __global__ void resize_x(
        const unsigned char* __restrict__ rgb, const int* __restrict__ table,
        unsigned* __restrict__ tmp, int src_w, int w) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y;
    if (x >= w) return;
    const int count = table[w + x];
    const unsigned char* row = rgb + (y * src_w + table[x]) * 3;
    int r = HALF_LSB, g = HALF_LSB, b = HALF_LSB;
    for (int t = 0; t < count; ++t) {
        const int k = table[(2 + t) * w + x];
        r += k * row[t * 3];
        g += k * row[t * 3 + 1];
        b += k * row[t * 3 + 2];
    }
    tmp[y * w + x] = rounded(r) | (rounded(g) << 8) | (rounded(b) << 16);
}

// Fuse the second pass, RGB -> NCHW, subtract/divide and bottom/right padding.
extern "C" __global__ void resize_y_norm(
        const unsigned* __restrict__ tmp, const int* __restrict__ table,
        float* __restrict__ output, int offset_y, int w, int h, int side) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y;
    if (x >= side) return;
    const int dst = y * side + x, plane = side * side;
    float red = 0.f, green = 0.f, blue = 0.f;
    if (y < h && x < w) {
        table += offset_y;
        const int count = table[h + y];
        const int start = table[y];
        int r = HALF_LSB, g = HALF_LSB, b = HALF_LSB;
        for (int t = 0; t < count; ++t) {
            const int k = table[(2 + t) * h + y];
            const int pixel = tmp[(start + t) * w + x];
            r += k * (pixel & 255);
            g += k * ((pixel >> 8) & 255);
            b += k * (pixel >> 16);
        }
        red   = __fdiv_rn((float)rounded(r) - 123.675f, 58.395f);
        green = __fdiv_rn((float)rounded(g) - 116.28f, 57.12f);
        blue  = __fdiv_rn((float)rounded(b) - 103.53f, 57.375f);
    }
    output[dst] = red;
    output[dst + plane] = green;
    output[dst + 2 * plane] = blue;
}
