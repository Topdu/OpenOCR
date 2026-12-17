// RGB crop resampling compatible with Pillow 12.3.0 BICUBIC.
// Keep signed fixed-point coefficients, then round and saturate after EACH pass.
struct Crop { int src, tmp, dst, xt, yt, sh, sw, h, w; };
constexpr int FP = 22;
constexpr int BIAS = 1 << (FP-1);
__device__ __forceinline__ double cubic(double x) {
    x = fabs(x);
    if (x < 1.) return (1.5*x - 2.5)*x*x + 1.;
    if (x < 2.) return -.5 * (((x - 5.)*x + 8.)*x - 4.);
    return 0.;
}
__device__ __forceinline__ int sat(int n) {
    return min(255, max(0, n >> FP));
}
extern "C" __global__ void cubic_table(const Crop* crops, int* table) {
    const Crop c = crops[blockIdx.y];
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= c.h + c.w) return;
    bool vert = i >= c.w;
    if (vert) i -= c.w;
    int src = vert ? c.sh : c.sw;
    int dst = vert ? c.h : c.w;
    table += (vert ? c.yt : c.xt) + i;
    double scale = (double)src / dst;
    double radius = scale > 1. ? scale : 1.;
    double inv = 1. / radius;
    double center = (i + .5) * scale;
    int lo = max(0, (int)(center - 2.*radius + .5));
    int hi = min(src, (int)(center + 2.*radius + .5));
    table[0] = lo;
    table[dst] = hi - lo;
    double sum = 0.;
    for (int j=lo; j<hi; ++j) sum += cubic((j - center + .5)*inv);
    for (int j=lo; j<hi; ++j) {
        double v = cubic((j - center + .5)*inv) / sum;
        table[(2 + j - lo) * dst] = (int)(v * (1 << FP) + (v < 0 ? -.5 : .5));
    }
}
extern "C" __global__ void cubic_h(const Crop* crops, const int* table,
                                    const unsigned char* rgb, unsigned* tmp) {
    const Crop c = crops[blockIdx.y];
    table += c.xt;
    for (int p=blockIdx.x * blockDim.x + threadIdx.x; p<c.sh*c.w; p+=blockDim.x*gridDim.x) {
        int x = p % c.w;
        const unsigned char* row = rgb + c.src + 3 * ((p/c.w)*c.sw + table[x]);
        int r=BIAS, g=BIAS, b=BIAS;
        for (int k=0; k<table[c.w+x]; ++k) {
            int a = table[(2+k)*c.w+x];
            r += a * row[k*3]; g += a * row[k*3+1]; b += a * row[k*3+2];
        }
        tmp[c.tmp+p] = sat(r) | (sat(g)<<8) | (sat(b)<<16);
    }
}
__device__ __forceinline__ float norm(int value) {
    return (__fdiv_rn((float)sat(value), 255.f) - .5f) * 2.f;
}
extern "C" __global__ void cubic_v(const Crop* crops, const int* table,
                                    const unsigned* tmp, float* dst) {
    const Crop c = crops[blockIdx.y];
    table += c.yt;
    int plane = c.h*c.w;
    for (int p=blockIdx.x * blockDim.x + threadIdx.x; p<plane; p+=blockDim.x*gridDim.x) {
        if (c.sh < 2 || c.sw < 2) {
            dst[c.dst+p] = dst[c.dst+p+plane] = dst[c.dst+p+2*plane] = 1.f;
            continue;
        }
        int y=p/c.w, start=c.tmp + table[y]*c.w + p%c.w;
        int r=BIAS, g=BIAS, b=BIAS;
        for (int k=0; k<table[c.h+y]; ++k) {
            int a = table[(2+k)*c.h+y];
            unsigned v = tmp[start + k*c.w];
            r += a * (int)(v & 255); g += a * (int)((v>>8)&255); b += a * (int)(v>>16);
        }
        dst[c.dst+p] = norm(r);
        dst[c.dst+p+plane] = norm(g);
        dst[c.dst+p+2*plane] = norm(b);
    }
}
