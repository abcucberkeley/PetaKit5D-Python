// Feather blending of the tiles of a stitching batch: feather_blending_3d_mex.cpp and
// feather_blending_3d_with_indexing_mex.cpp. Per voxel, the tiles with a nonzero value are
// averaged with their distance-map weights, in tile order and in single precision:
//   for each tile t: if f != 0 { sum_w += d; nv += (float)f * d; }   then nv / sum_w
// with integer results rounded by + 0.5 in double and a truncating conversion. Voxels without a
// weight keep the output's value (0 in a new output).
//
// tiles, weights: (t, z, y, x), C order; out: (oz, oy, ox), the region written at offset
// (z0, y0, x0). Each voxel is computed as in the mex (the tile loop inside, in tile order); the
// work is split by (z, y) lines, statically, each thread running a plain function on its share
// (an OpenMP region around the loop kept GCC from optimizing it: 1.24x the mex at 1 thread), and
// the tile loop has a fixed trip count for 1 to 8 tiles (unrolled; any count runs the same
// operations).
#include "stitch.hpp"

#include <cstring>
#include <type_traits>

// (GCC, Clang and MSVC spell C99's restrict so in C++)
#define PK5D_RESTRICT __restrict

namespace {

using namespace pk5d_stitch;

// (uint16_t) of a double as the x86-64 mex computes it (cvttsd2si: truncation to int32,
// INT32_MIN for NaN and values outside int32, then the low 16 bits), written out so that other
// processors give the same values for weights that leave [0, 65535]
inline uint16_t x86_double_to_uint16(double v) {
    const int32_t i = (v > -2147483649.0 && v < 2147483648.0) ? (int32_t)v : INT32_MIN;
    return (uint16_t)(uint32_t)i;
}

// the mex's round_output: integer classes get + 0.5 (in double) and a truncating conversion
template <typename T>
inline T round_output(float value) {
    if constexpr (std::is_same<T, uint16_t>::value) {
        return x86_double_to_uint16(value + 0.5);
    } else {
        return static_cast<T>(value);
    }
}

// lines [l0, l1) of the region; NT > 0: that many tiles, fixed at compile time
template <typename T, int NT>
NB_NOINLINE void feather_lines(const T *fmat, const float *dmat, T *nmat, const uint64_t nT_rt,
                               const uint64_t nY, const uint64_t nX, const uint64_t nZYX,
                               const uint64_t oY, const uint64_t oX, const uint64_t oz,
                               const uint64_t oy, const uint64_t ox, const int64_t l0,
                               const int64_t l1) {
    const uint64_t nT = NT > 0 ? (uint64_t)NT : nT_rt;
    for (int64_t l = l0; l < l1; l++) {
        const uint64_t z = (uint64_t)l / nY, y = (uint64_t)l % nY;
        const uint64_t line = (uint64_t)l * nX;
        T *o = nmat + ((z + oz) * oY + (y + oy)) * oX + ox;
        for (uint64_t x = 0; x < nX; x++) {
            float sum_w = 0;
            float nv = 0;
            const T *f_ptr = fmat + line + x;
            const float *d_ptr = dmat + line + x;
            for (uint64_t t = 0; t < nT; t++) {
                if (*f_ptr != 0) {
                    // Inf * 0, Inf / Inf: MATLAB's NaN on every processor (fpexact.hpp)
                    const float fv = static_cast<float>(*f_ptr), d = *d_ptr;
                    sum_w = PK5D_X86_NAN(sum_w + d, sum_w, d);
                    const float p = PK5D_X86_NAN(fv * d, fv, d);
                    nv = PK5D_X86_NAN(nv + p, nv, p);
                }
                f_ptr += nZYX;
                d_ptr += nZYX;
            }
            if (sum_w != 0) {
                o[x] = round_output<T>(PK5D_X86_NAN(nv / sum_w, nv, sum_w));
            }
        }
    }
}

template <typename T>
void feather_range(const T *fmat, const float *dmat, T *nmat, const uint64_t *dims,
                   const uint64_t *odims, const uint64_t *offset, const int64_t l0,
                   const int64_t l1) {
    const uint64_t nT = dims[0], nY = dims[2], nX = dims[3];
    const uint64_t nZYX = dims[1] * nY * nX;
    const uint64_t oY = odims[1], oX = odims[2];
#define PK5D_FEATHER(N)                                                                      \
    feather_lines<T, N>(fmat, dmat, nmat, nT, nY, nX, nZYX, oY, oX, offset[0], offset[1], \
                        offset[2], l0, l1)
    switch (nT) {
        case 1: PK5D_FEATHER(1); break;
        case 2: PK5D_FEATHER(2); break;
        case 3: PK5D_FEATHER(3); break;
        case 4: PK5D_FEATHER(4); break;
        case 5: PK5D_FEATHER(5); break;
        case 6: PK5D_FEATHER(6); break;
        case 7: PK5D_FEATHER(7); break;
        case 8: PK5D_FEATHER(8); break;
        default: PK5D_FEATHER(0); break;
    }
#undef PK5D_FEATHER
}

template <typename T>
void feather_blending_3d(const T *fmat, const float *dmat, T *nmat, const uint64_t *dims,
                         const uint64_t *odims, const uint64_t *offset, int nthread) {
    const int64_t nLines = (int64_t)(dims[1] * dims[2]);
    if (nthread <= 1) {
        feather_range<T>(fmat, dmat, nmat, dims, odims, offset, 0, nLines);
        return;
    }
#pragma omp parallel num_threads(nthread)
    {
        // OpenMP's static split of the lines among the team
        int64_t k = 0, m = 1;
#ifdef _OPENMP
        k = omp_get_thread_num();
        m = omp_get_num_threads();
#endif
        const int64_t q = nLines / m, r = nLines % m;
        const int64_t l0 = k * q + (k < r ? k : r), l1 = l0 + q + (k < r ? 1 : 0);
        feather_range<T>(fmat, dmat, nmat, dims, odims, offset, l0, l1);
    }
}

// dims: the tiles' (t, z, y, x) sizes; odims: the output's (z, y, x) sizes; offset: 0-based
// start of the region in the output
template <typename T>
void bind_feather(nb::module_ &m) {
    m.def(
        "feather_blending_3d",
        [](in1d<T> f, in1d<float> d, out1d<T> out, std::vector<uint64_t> dims,
           std::vector<uint64_t> odims, std::vector<uint64_t> offset, int num_threads) {
            pk5d::check_threads(num_threads);
            need_dims(dims, 4, "dims");
            need_dims(odims, 3, "odims");
            need_dims(offset, 3, "offset");
            need_size(f, prod(dims), "tiles");
            need_size(d, prod(dims), "distance map");
            need_size(out, prod(odims), "output");
            for (int i = 0; i < 3; i++)
                need(offset[i] + dims[i + 1] <= odims[i] || prod(dims) == 0,
                     "the region does not fit in the output");
            nb::gil_scoped_release release;
            feather_blending_3d<T>(f.data(), d.data(), out.data(), dims.data(), odims.data(),
                                   offset.data(), num_threads);
        },
        nb::arg("f").noconvert(), nb::arg("d").noconvert(), nb::arg("out").noconvert(),
        nb::arg("dims"), nb::arg("odims"), nb::arg("offset"), nb::arg("num_threads"),
        "Feather blending of the tiles f ((t, z, y, x) sizes dims) with weights d into out "
        "((z, y, x) sizes odims) at offset (0-based).");
}

// ---------------------------------------------------------------------------------------------
// a batch blended from its tiles where they lie: no stacks of tiles and weights
// ---------------------------------------------------------------------------------------------

// a tile's part of the batch: its voxels and weights as places in larger arrays
template <typename T>
struct Part {
    const T *f;                       // the voxel at (z0, y0, x0) of the part
    uint64_t f_line, f_plane;         // voxels from one line, one slice, to the next
    uint64_t z0, y0, x0, z1, y1, x1;  // the part in the batch
    const float *d;                   // the weight at (cz0, cy0, cx0)
    uint64_t d_line, d_plane;
    uint64_t cz0, cy0, cx0, cx1;      // the part in the blended region
};

// v where the mask is all ones, +0 where it is 0
inline float masked(const float v, const uint32_t mask) {
    uint32_t u;
    std::memcpy(&u, &v, sizeof u);
    u &= mask;
    float r;
    std::memcpy(&r, &u, sizeof r);
    return r;
}

// sum_w += d and nv += f * d where f != 0, along a line. (Elsewhere + 0, which changes no sum:
// they start at +0 and an addition gives -0 only from two -0. So the loop has no branch and runs
// in vectors.)
template <typename T>
inline void add_tile(const T *PK5D_RESTRICT f, const float *PK5D_RESTRICT d,
                     float *PK5D_RESTRICT sum_w, float *PK5D_RESTRICT nv, const int64_t n) {
    for (int64_t x = 0; x < n; x++) {
        const float fv = static_cast<float>(f[x]), s0 = sum_w[x], v0 = nv[x];
        const uint32_t mask = 0u - static_cast<uint32_t>(f[x] != 0);
        const float w = masked(d[x], mask);
        const float p = masked(PK5D_X86_NAN(fv * d[x], fv, d[x]), mask);
        sum_w[x] = PK5D_X86_NAN(s0 + w, s0, w);
        nv[x] = PK5D_X86_NAN(v0 + p, v0, p);
    }
}

// o = nv / sum_w where sum_w != 0 (elsewhere o keeps its value)
template <typename T>
inline void finish_line(const float *PK5D_RESTRICT sum_w, const float *PK5D_RESTRICT nv,
                        T *PK5D_RESTRICT o, const int64_t n) {
    if constexpr (std::is_same<T, uint16_t>::value) {
        // 0 <= q < 65535.5: trunc(q + 0.5) in double is q's integer part, plus 1 from a fraction
        // of 0.5 on, both exact in single; a line with another q is done again value by value
        uint32_t odd = 0;
        for (int64_t x = 0; x < n; x++) {
            const float w = sum_w[x], q = nv[x] / w;
            const uint32_t has = 0u - static_cast<uint32_t>(w != 0);
            const uint32_t in = (0u - static_cast<uint32_t>(q >= 0.0f)) &
                                (0u - static_cast<uint32_t>(q < 65535.5f));
            const float r = masked(q, in);
            const int32_t i = static_cast<int32_t>(r);
            const uint32_t v = static_cast<uint32_t>(i) +
                               static_cast<uint32_t>(r - static_cast<float>(i) >= 0.5f);
            const uint32_t m = has & in;
            odd |= has & ~in;
            o[x] = static_cast<uint16_t>((v & m) | (o[x] & ~m));
        }
        if (!odd) return;
    }
    for (int64_t x = 0; x < n; x++) {
        const float w = sum_w[x], v = nv[x];
        if (w != 0) o[x] = round_output<T>(PK5D_X86_NAN(v / w, v, w));
    }
}

// a voxel blended as in a stack of the tiles, by the kernel for stacks: a NaN's sign and payload
// follow the order in which the compiler gives that code's sums their operands. f, d: a value for
// each tile
template <typename T>
NB_NOINLINE T stack_voxel(const std::vector<Part<T>> &parts, const uint64_t z, const uint64_t y,
                          const uint64_t x, T *f, float *d) {
    const uint64_t n = parts.size(), dims[4] = {n, 1, 1, 1}, one[3] = {1, 1, 1}, at[3] = {0, 0, 0};
    for (uint64_t j = 0; j < n; j++) {
        const Part<T> &p = parts[j];
        f[j] = 0;
        d[j] = 0;
        if (z < p.z0 || z >= p.z1 || y < p.y0 || y >= p.y1 || x < p.cx0 || x >= p.cx1) continue;
        f[j] = p.f[(z - p.z0) * p.f_plane + (y - p.y0) * p.f_line + (x - p.x0)];
        d[j] = p.d[(z - p.cz0) * p.d_plane + (y - p.cy0) * p.d_line + (x - p.cx0)];
    }
    T o = 0;
    feather_range<T>(f, d, &o, dims, one, at, 0, 1);
    return o;
}

// lines [l0, l1) of the batch: the tiles pasted in order (the last one wins) or, if not paste,
// zeros, and in the region c the blend where a weight is; sum_w, nv: a line of floats each (nv's
// with two more for every tile)
template <typename T>
NB_NOINLINE void tile_lines(const std::vector<Part<T>> &parts, const uint64_t *c, const bool paste,
                            T *out, const uint64_t oY, const uint64_t oX, float *sum_w, float *nv,
                            const int64_t l0, const int64_t l1) {
    for (int64_t l = l0; l < l1; l++) {
        const uint64_t z = (uint64_t)l / oY, y = (uint64_t)l % oY;
        T *o = out + (uint64_t)l * oX;
        bool whole = false;
        if (paste)
            for (const Part<T> &p : parts)
                whole |= z >= p.z0 && z < p.z1 && y >= p.y0 && y < p.y1 && p.x0 == 0 && p.x1 == oX;
        if (!whole) std::memset(o, 0, oX * sizeof(T));
        const bool blend = z >= c[0] && z < c[3] && y >= c[1] && y < c[4];
        if (blend) {
            std::memset(sum_w, 0, (c[5] - c[2]) * sizeof(float));
            std::memset(nv, 0, (c[5] - c[2]) * sizeof(float));
        }
        bool any = false;
        for (const Part<T> &p : parts) {
            if (z < p.z0 || z >= p.z1 || y < p.y0 || y >= p.y1) continue;
            const T *f = p.f + (z - p.z0) * p.f_plane + (y - p.y0) * p.f_line;
            if (paste) std::memcpy(o + p.x0, f, (p.x1 - p.x0) * sizeof(T));
            if (blend && p.cx1 > p.cx0) {
                const float *d = p.d + (z - p.cz0) * p.d_plane + (y - p.cy0) * p.d_line;
                add_tile<T>(f + (p.cx0 - p.x0), d, sum_w + (p.cx0 - c[2]), nv + (p.cx0 - c[2]),
                            (int64_t)(p.cx1 - p.cx0));
                any = true;
            }
        }
        if (!any) continue;
        finish_line<T>(sum_w, nv, o + c[2], (int64_t)(c[5] - c[2]));
        if constexpr (!std::is_same<T, uint16_t>::value)
            for (uint64_t x = c[2]; x < c[5]; x++)
                if (o[x] != o[x] && sum_w[x - c[2]] != 0)
                    o[x] = stack_voxel<T>(parts, z, y, x, nv + (c[5] - c[2]),
                                          nv + (c[5] - c[2]) + parts.size());
    }
}

template <typename T>
void bind_tiles(nb::module_ &m) {
    m.def(
        "feather_blend_tiles",
        [](std::vector<in1d<T>> f, std::vector<in1d<float>> d, std::vector<uint64_t> geometry,
           out1d<T> out, std::vector<uint64_t> odims, std::vector<uint64_t> region, bool paste,
           int num_threads) {
            pk5d::check_threads(num_threads);
            const size_t n = f.size();
            need(d.size() == n, "as many weights as tiles are needed");
            // per tile: its box in the batch, its array's sizes (z, y, x) and the start in it of
            // the box, its weights' array's sizes and the start in it of the part in the region
            need_dims(geometry, 18 * n, "geometry");
            need_dims(odims, 3, "odims");
            need_dims(region, 6, "region");
            need_size(out, prod(odims), "output");
            const std::vector<uint64_t> &c = region;
            for (int q = 0; q < 3; q++)
                need(c[q] <= c[q + 3] && c[q + 3] <= odims[q],
                     "the region does not fit in the output");
            std::vector<Part<T>> parts;
            for (size_t j = 0; j < n; j++) {
                const uint64_t *b = geometry.data() + 18 * j;
                const uint64_t *g = b + 6, *a = b + 9, *w = b + 12, *s = b + 15;
                need_size(f[j], g[0] * g[1] * g[2], "tile");
                need_size(d[j], w[0] * w[1] * w[2], "distance map");
                uint64_t lo[3], hi[3];
                for (int q = 0; q < 3; q++) {
                    need(b[q] <= b[q + 3] && b[q + 3] <= odims[q],
                         "the tile does not fit in the output");
                    need(a[q] <= g[q] && b[q + 3] - b[q] <= g[q] - a[q],
                         "the box does not fit in the tile's array");
                    lo[q] = b[q] > c[q] ? b[q] : c[q];
                    hi[q] = b[q + 3] < c[q + 3] ? b[q + 3] : c[q + 3];
                    if (hi[q] < lo[q]) hi[q] = lo[q];
                    need(s[q] <= w[q] && hi[q] - lo[q] <= w[q] - s[q],
                         "the region does not fit in the distance map");
                }
                parts.push_back({f[j].data() + (a[0] * g[1] + a[1]) * g[2] + a[2], g[2],
                                 g[1] * g[2], b[0], b[1], b[2], b[3], b[4], b[5],
                                 d[j].data() + (s[0] * w[1] + s[1]) * w[2] + s[2], w[2],
                                 w[1] * w[2], lo[0], lo[1], lo[2], hi[2]});
            }
            T *o = out.data();
            const int64_t nLines = (int64_t)(odims[0] * odims[1]);
            const uint64_t nC = c[5] - c[2];
            // (allocated here: no exception may leave a parallel region)
            const int nt = num_threads < 1 ? 1 : num_threads;
            const uint64_t line = nC + 2 * n + 32;
            std::vector<float> sums(2 * line * (uint64_t)nt);
            nb::gil_scoped_release release;
#pragma omp parallel num_threads(nt)
            {
                int64_t k = 0, team = 1;
#ifdef _OPENMP
                k = omp_get_thread_num();
                team = omp_get_num_threads();
#endif
                const int64_t q = nLines / team, r = nLines % team;
                const int64_t l0 = k * q + (k < r ? k : r), l1 = l0 + q + (k < r ? 1 : 0);
                float *s = sums.data() + 2 * line * (uint64_t)k;
                tile_lines<T>(parts, c.data(), paste, o, odims[1], odims[2], s, s + line, l0, l1);
            }
        },
        nb::arg("f").noconvert(), nb::arg("d").noconvert(), nb::arg("geometry"),
        nb::arg("out").noconvert(), nb::arg("odims"), nb::arg("region"), nb::arg("paste"),
        nb::arg("num_threads"),
        "Feather blending of a batch from the tiles f and weights d where they lie, into out.");
}

}  // namespace

PK5D_BINDINGS(bind_feather_blending) {
    bind_feather<uint16_t>(m);
    bind_feather<float>(m);
    bind_tiles<uint16_t>(m);
    bind_tiles<float>(m);
}
