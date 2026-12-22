// The skewed space interpolation together with the deskew/rotate warp of a uint16 volume (uint16
// result): the GPU form of cpp/deskew/ml/skewed_warp.hpp (the fused kernel of
// skewed_space_interp_volume_deskew_rotate_warp_mex.cpp), with its bits.
//
// The host computes everything that is in double there (the interpolation grid, the coordinates;
// petakit5d.kernels.deskew_gpu); here are the sums of ml/line_sums.hpp, in single, compiled
// without fused multiply-adds:
// - an interpolated row's values and the results are + 0.5f, truncated, saturated to uint16;
// - the CPU sums the first floor(n / 16) * 16 values of a line of n rows in pairs,
//   (a + b) + (c + d), the rest from left to right, ((a + b) + c) + d. A line is all rows of the
//   CPU kernel's input for the interpolated rows, and the rows it computes for the result: the
//   row's number in each line (ry, row) decides, not its place in the slab.

typedef unsigned short u16;
typedef long long i64;

// a slice of the interpolation grid (kernels.deskew_gpu._GRID): the raw slice zorg itself, or
// between zorg and zorg + 1, read s and t columns along
struct Slice {
    int zorg, original, s, t;
    float c00, c01, c10, c11;
};

__device__ __forceinline__ u16 to_u16(float v) {
    int i = (int)(v + 0.5f);
    return (u16)(i < 0 ? 0 : (i > 65535 ? 65535 : i));
}

__device__ __forceinline__ float sum4(float a, float b, float c, float d, bool pairs) {
    return pairs ? (a + b) + (c + d) : ((a + b) + c) + d;
}

// column x of a slice of the grid at one row (im: the row's values, sz and sx apart along z and
// x): skewed_space_interp_row's three ranges of columns
__device__ __forceinline__ float grid_value(const u16* im, i64 sz, i64 sx, const Slice& g, int x,
                                            int nx, int xa, bool reverse, bool pairs) {
    const u16* a = im + g.zorg * sz;
    if (g.original) return (float)a[x * sx];
    const u16* b = a + sz;
    const bool low = x < xa - g.s, high = !low && x >= nx - g.t - 1;
    const int ca = reverse ? x + g.s - xa : x + g.s, cb = reverse ? x + g.t : x + g.t - xa;
    const bool use_a = reverse ? !low : !high, use_b = reverse ? !high : !low;
    float a0 = 0, a1 = 0, b0 = 0, b1 = 0;
    if (use_a) {
        a0 = (float)a[ca * sx] * g.c00;
        a1 = (float)a[(ca + 1) * sx] * g.c01;
        if (!use_b) return (float)to_u16(a0 + a1);
    }
    b0 = (float)b[cb * sx] * g.c10;
    b1 = (float)b[(cb + 1) * sx] * g.c11;
    if (!use_a) return (float)to_u16(b0 + b1);
    return (float)to_u16(sum4(a0, a1, b0, b1, pairs));
}

// One block an output line along x (row blockIdx.x of the part, slice blockIdx.y and every
// gridDim.y-th after it), the line's voxels over its threads: neighbours read the same columns of
// the same or the next slices. im: row 0 of the part's input rows; strides in elements.
extern "C" __global__ void pk5d_skewed_warp_u16(
    const u16* __restrict__ im, i64 sz, i64 sy, i64 sx, int nx, int xa, int reverse,
    const Slice* __restrict__ grid, const int* __restrict__ cols, const float* __restrict__ wys,
    const int* __restrict__ z0s, const float* __restrict__ wzs, u16* __restrict__ out, i64 oz_,
    i64 oy_, i64 ox_, int oz, int oy, int ox,
    int row0,    // the part's first row in the CPU kernel's result
    int in0,     // the CPU kernel's input row of result row 0
    int in16,    // floor(rows / 16) * 16 of the CPU kernel's input
    int out16,   // floor(rows / 16) * 16 of the rows it computes
    int rows) {  // the rows it computes (the others are 0)
    const int y = blockIdx.x, row = row0 + y;
    for (int z = blockIdx.y; z < oz; z += gridDim.y) {
        u16* o = out + z * oz_ + y * oy_;
        const int c = cols[z];
        if (c < 0 || row >= rows) {
            for (int x = threadIdx.x; x < ox; x += blockDim.x) o[x * ox_] = 0;
            continue;
        }
        const u16* in = im + y * sy;
        const float wy = wys[z];
        const bool pin = in0 + row < in16, pout = row < out16;
        for (int x = threadIdx.x; x < ox; x += blockDim.x) {
            const i64 k = (i64)z * ox + x;
            const int z0 = z0s[k];
            if (z0 < 0) {
                o[x * ox_] = 0;
                continue;
            }
            const Slice g0 = grid[z0], g1 = grid[z0 + 1];
            const float wz = wzs[k];
            const float w00 = (1 - wy) * (1 - wz), w01 = (1 - wy) * wz;
            const float w10 = wy * (1 - wz), w11 = wy * wz;
            const float a = grid_value(in, sz, sx, g0, c, nx, xa, reverse, pin) * w00;
            const float b = grid_value(in, sz, sx, g1, c, nx, xa, reverse, pin) * w01;
            const float d = grid_value(in, sz, sx, g0, c + 1, nx, xa, reverse, pin) * w10;
            const float e = grid_value(in, sz, sx, g1, c + 1, nx, xa, reverse, pin) * w11;
            o[x * ox_] = to_u16(sum4(a, b, d, e, pout));
        }
    }
}
