// The mask erosion of decon_mask_edge_erosion_gpu_mex
// (microscopeDataProcessing/decon/mex/decon_mask_edge_erosion_gpu_mex.cu) for
// petakit5d.kernels.decon_gpu, on the port's (z, y, x) C arrays: each z slice padded with true by
// padUL and padLR, eroded by each 2D neighborhood in turn (pixels outside the padded slice count as
// true), cropped back, then eroded along z by a line of 2 * rz + 1 voxels (voxels outside the
// volume count as true). Logical AND only, so the result doesn't depend on the order in which voxels
// are visited, nor on how many are taken at once. No atomics.
//
// The mex's masks have a byte a voxel. Here they have a bit: 32 voxels are eroded by one AND, and a
// pass reads and writes an eighth of the memory. Two forms:
//
// - a mask (d, h, V): voxel x of a row is bit x % 32 of its word x / 32, V = ceil(w / 32), and the
//   bits after the row's end are 0;
// - the padded mask (d, hp, W): gl = ceil(padUL's columns / 32) words before the row, so that the
//   row starts at a word here too and is copied in and out without shifts. The bits that belong to
//   no pixel of the padded slice stay 1 (they count as true): those of `head` in the first word and
//   of `tail` in the last.
//
// offsets: (row, column) pairs of the nonzero elements of all neighborhoods (the mex kept them in
// constant memory).

typedef long long idx_t;
typedef unsigned int word_t;
#define ALL 0xffffffffu

// a grid-stride loop over n elements
#define LOOP(i, n) for (idx_t i = blockIdx.x * (idx_t)blockDim.x + threadIdx.x; i < (n); i += (idx_t)gridDim.x * blockDim.x)

// the bits of word q that are voxels of a row of w
__device__ __forceinline__ word_t row_bits(const int q, const int w) {
    const int left = w - 32 * q;
    return left >= 32 ? ALL : (1u << left) - 1u;
}

// the mask of the nonzero voxels of `rows` rows of w (NaN is not zero)
template <typename T>
__global__ void pack_kernel(word_t* __restrict__ bits, const T* __restrict__ a, const idx_t rows, const int w) {
    const int V = (w + 31) / 32;
    LOOP(i, rows * V) {
        const int q = (int)(i % V);
        const T* s = a + (i / V) * w + 32 * (idx_t)q;
        const int n = w - 32 * q < 32 ? w - 32 * q : 32;
        word_t v = 0;
        for (int b = 0; b < n; b++) v |= (word_t)(s[b] != 0) << b;
        bits[i] = v;
    }
}

// a mask as bytes 0 or 1
extern "C" __global__ void unpack_kernel(unsigned char* __restrict__ out, const word_t* __restrict__ bits,
                                         const idx_t rows, const int w) {
    const int V = (w + 31) / 32;
    LOOP(i, rows * w) {
        const int x = (int)(i % w);
        out[i] = (bits[(i / w) * V + (x >> 5)] >> (x & 31)) & 1u;
    }
}

// *any = 1 if a voxel of the mask is false (every thread that finds one writes the same value)
extern "C" __global__ void any_false_kernel(int* __restrict__ any, const word_t* __restrict__ bits, const idx_t rows,
                                            const int w) {
    const int V = (w + 31) / 32;
    bool found = false;
    LOOP(i, rows * V) {
        if (bits[i] != row_bits((int)(i % V), w)) found = true;
    }
    if (found) *any = 1;
}

// the padded mask p of the mask a, with the border cleared (load_kernel)
extern "C" __global__ void load_kernel(word_t* __restrict__ p, const word_t* __restrict__ a, const int d, const int h,
                                       const int w, const int pu0, const int hp, const int gl, const int W,
                                       const int clear_border) {
    const int V = (w + 31) / 32;
    LOOP(i, (idx_t)d * hp * W) {
        const int q = (int)(i % W) - gl, y = (int)((i / W) % hp) - pu0, z = (int)(i / ((idx_t)W * hp));
        word_t v = ALL;
        if (y >= 0 && y < h && q >= 0 && q < V) {
            v = a[((idx_t)z * h + y) * V + q];
            if (clear_border) {
                if (y == 0 || y == h - 1 || (d > 1 && (z == 0 || z == d - 1))) v = 0;
                if (q == 0) v &= ~1u;
                if (q == (w - 1) >> 5) v &= ~(1u << ((w - 1) & 31));
            }
            v |= ~row_bits(q, w);
        }
        p[i] = v;
    }
}

// b = a eroded by the neighborhood with the offsets off[i0 .. i0 + n - 1], in the padded mask
// (erode_kernel)
extern "C" __global__ void erode_kernel(word_t* __restrict__ b, const word_t* __restrict__ a,
                                        const int2* __restrict__ off, const int i0, const int n, const int d,
                                        const int hp, const int W, const word_t head, const word_t tail) {
    LOOP(i, (idx_t)d * hp * W) {
        const int q = (int)(i % W), r = (int)((i / W) % hp);
        const word_t* slice = a + (i / ((idx_t)W * hp)) * hp * W;
        word_t v = ALL;
        for (int k = 0; k < n; k++) {
            const int2 o = off[i0 + k];
            const int rr = r + o.x;
            if (rr < 0 || rr >= hp) continue;
            // the 32 pixels from o.y on: the end of one word and the start of the next
            const word_t* s = slice + (idx_t)rr * W;
            const int f = q + (o.y >> 5), g = o.y & 31;
            const word_t lo = f >= 0 && f < W ? s[f] : ALL;
            if (g == 0) {
                v &= lo;
            } else {
                const word_t hi = f + 1 >= 0 && f + 1 < W ? s[f + 1] : ALL;
                v &= (lo >> g) | (hi << (32 - g));
            }
        }
        if (q == 0) v |= head;
        if (q == W - 1) v |= tail;
        b[i] = v;
    }
}

// the mask out = the cropped slices of p eroded along z by 2 * rz + 1 voxels (z_kernel)
extern "C" __global__ void z_kernel(word_t* __restrict__ out, const word_t* __restrict__ p, const int rz, const int d,
                                    const int h, const int w, const int pu0, const int hp, const int gl, const int W) {
    const int V = (w + 31) / 32;
    LOOP(i, (idx_t)d * h * V) {
        const int q = (int)(i % V), y = (int)((i / V) % h), z = (int)(i / ((idx_t)V * h));
        const word_t* s = p + (idx_t)(y + pu0) * W + gl + q;
        const int z0 = z > rz ? z - rz : 0, z1 = z < d - 1 - rz ? z + rz : d - 1;
        word_t v = row_bits(q, w);
        for (int k = z0; k <= z1; k++) v &= s[(idx_t)k * hp * W];
        out[i] = v;
    }
}
