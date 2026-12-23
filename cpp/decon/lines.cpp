// The line fill of petakit5d.decon.edges (edge_fill 'lines', Python-only; parity row DC5): the empty voxels of
// a padded array, and its pads, get values from the data at both ends of the lines through them, along z
// (moved in x by the PSF's slant), then y, then x. A pass fills voxels that still have none.
//
// On a line, an empty voxel takes from each side the mean of the up to 3 voxels where the nearest run of
// voxels with a value begins (never past the run's end), if that is within `reach`; the two sides are weighted
// by 1 / distance. A data voxel counts as the mean of the data voxels in the 5 x 5 (y, x) around it, one that
// an earlier pass filled as it is, one filled in this pass never. With `ring` the axis is closed: a pad is one
// more gap, between the data's two ends; a z line that leaves the last plane goes on in the first one, further
// along the slant.
//
// The values depend on the state before the pass only, so the threads (whole sheets each) give the same bytes
// in any number. Every sum is taken in double in a fixed order, without fused multiply-adds: cpp/cuda/decon/
// edge_lines.cu gives the same bytes on a GPU.
#include <algorithm>
#include <cmath>
#include <vector>

#include <omp.h>

#include "decon.hpp"

namespace pk5d::decon {
namespace {

constexpr int kRun = 3;  // the voxels of a side whose mean counts
constexpr int kBox = 2;  // half the width of the square around a data voxel

inline double above(double v, double bg) {
    const double t = v - bg;
    return t > 0 ? t : 0.0;  // (NaN: 0)
}
// the background and a value above it: whole counts by rounding, or as it is
inline void put(uint16_t& o, double bg, double v) { o = static_cast<uint16_t>(std::floor(bg + 0.5 + v)); }
inline void put(float& o, double bg, double v) { o = static_cast<float>(bg + v); }
inline void put(double& o, double bg, double v) { o = bg + v; }

// what a thread needs for its lines
struct Scratch {
    std::vector<uint8_t> sheet, have;
    std::vector<idx_t> at;
    std::vector<int> next;
};

template <typename T>
struct Fill {
    T* a;          // the padded array
    const T* raw;  // the data
    const LineGeom& g;
    double bg;
    bool real;  // the data's zeros are values: only the pads are empty

    bool data_at(idx_t z, idx_t y, idx_t x) const {  // (of the data's own coordinates)
        return real || raw[(z * g.n[1] + y) * g.n[2] + x] != 0;
    }
    bool inside(idx_t z, idx_t y, idx_t x) const {
        return z >= 0 && z < g.n[0] && y >= 0 && y < g.n[1] && x >= 0 && x < g.n[2];
    }

    // the value (above the background) of the voxel q of the padded array, which has one
    double value(idx_t q) const {
        const idx_t x = q % g.d[2] - g.o[2], y = q / g.d[2] % g.d[1] - g.o[1], z = q / g.d[2] / g.d[1] - g.o[0];
        if (!inside(z, y, x) || !data_at(z, y, x)) return above(static_cast<double>(a[q]), bg);
        const T* p = raw + z * g.n[1] * g.n[2];
        const idx_t j1 = std::min(g.n[1] - 1, y + kBox), i1 = std::min(g.n[2] - 1, x + kBox);
        double s = 0;
        int c = 0;
        for (idx_t j = std::max<idx_t>(0, y - kBox); j <= j1; j++) {
            for (idx_t i = std::max<idx_t>(0, x - kBox); i <= i1; i++) {
                const T u = p[j * g.n[2] + i];
                if (real || u != 0) {
                    s += above(static_cast<double>(u), bg);
                    c++;
                }
            }
        }
        return s / c;
    }

    // which voxels of sheet s (z and y lines: of one y and one z; x lines: of one z) have a value; false if
    // none has, or none lacks one
    bool mark(int axis, idx_t s, std::vector<uint8_t>& h) const {
        const idx_t rows = axis == 0 ? g.d[0] : g.d[1], nx = g.d[2];
        size_t n = 0;
        for (idx_t r = 0; r < rows; r++) {
            uint8_t* __restrict o = h.data() + r * nx;
            const idx_t z = (axis == 0 ? r : s) - g.o[0], y = (axis == 0 ? s : r) - g.o[1];
            const bool in = z >= 0 && z < g.n[0] && y >= 0 && y < g.n[1];
            const T* __restrict v = a + (axis == 0 ? r * g.d[1] + s : s * g.d[1] + r) * nx;
            for (idx_t x = 0; x < nx; x++) o[x] = v[x] != 0;
            if (real && in) std::fill(o + g.o[2], o + g.o[2] + g.n[2], static_cast<uint8_t>(1));
            idx_t m = 0;
            for (idx_t x = 0; x < nx; x++) m += o[x];
            n += static_cast<size_t>(m);
        }
        return n > 0 && n < static_cast<size_t>(rows * nx);
    }

    // the lines of one sheet; returns the voxels filled inside the data
    idx_t sheet(int axis, idx_t s, const int* off, Scratch& t) const {
        if (!mark(axis, s, t.sheet)) return 0;
        const idx_t nx = g.d[2], L = g.d[axis];
        const int reach = g.reach[axis], w = reach + kRun, E = static_cast<int>(L) + 2 * w;
        const bool ring = g.ring[axis];
        idx_t c0 = 0, c1 = axis == 1 ? nx : g.d[1];
        if (axis == 0) {
            c0 = -*std::max_element(off, off + E);
            c1 = nx - *std::min_element(off, off + E);
        }
        uint8_t* h = t.have.data();
        idx_t* at = t.at.data();
        int* next = t.next.data();
        idx_t filled = 0;
        for (idx_t c = c0; c < c1; c++) {
            bool need = false, any = false;
            for (int e = 0; e < E; e++) {
                at[e] = -1;
                h[e] = 0;
                idx_t k = e - w;
                if (k < 0 || k >= L) {
                    if (!ring) continue;
                    k = (k % L + L) % L;
                }
                idx_t p;  // (the voxel in the sheet)
                if (axis == 0) {
                    const idx_t x = c + off[e];
                    if (x < 0 || x >= nx) continue;
                    p = k * nx + x;
                    at[e] = (k * g.d[1] + s) * nx + x;
                } else {
                    p = axis == 1 ? k * nx + c : c * nx + k;
                    at[e] = s * g.d[1] * nx + p;
                }
                h[e] = t.sheet[static_cast<size_t>(p)];
                any = any || h[e];
                need = need || (!h[e] && e >= w && e < w + L);
            }
            if (!need || !any) continue;
            for (int e = E - 1, n = -1; e >= 0; e--) {
                if (h[e]) n = e;
                next[e] = n;
            }
            auto side = [&](int e, int step) {
                double v = 0;
                int n = 0;
                for (; n < kRun && e >= 0 && e < E && h[e]; n++, e += step) v += value(at[e]);
                return v / n;
            };
            int last = -1, l0 = -2, r0 = -2;
            double m1 = 0, m2 = 0;
            for (int e = 0; e < w + L; e++) {
                if (h[e]) {
                    last = e;
                    continue;
                }
                if (e < w || at[e] < 0) continue;
                const int r = next[e], dl = e - last, dr = r - e;
                const bool u1 = last >= 0 && dl <= reach, u2 = r >= 0 && dr <= reach;
                if (!u1 && !u2) continue;
                if (u1 && l0 != last) {
                    m1 = side(last, -1);
                    l0 = last;
                }
                if (u2 && r0 != r) {
                    m2 = side(r, 1);
                    r0 = r;
                }
                put(a[at[e]], bg, u1 && u2 ? (m1 * dr + m2 * dl) / (dl + dr) : u1 ? m1 : m2);
                const idx_t q = at[e];
                filled += inside(q / nx / g.d[1] - g.o[0], q / nx % g.d[1] - g.o[1], q % nx - g.o[2]);
            }
        }
        return filled;
    }
};

}  // namespace

template <typename T>
idx_t fill_lines(T* a, const T* raw, const LineGeom& g, const std::vector<int>& off, double bg, bool real, int nt) {
    if (g.d[0] * g.d[1] * g.d[2] == 0 || g.n[0] * g.n[1] * g.n[2] == 0) return 0;
    const Fill<T> f{a, raw, g, bg, real};
    std::vector<Scratch> scratch(static_cast<size_t>(nt));
    idx_t E = 0;
    for (int k = 0; k < 3; k++) E = std::max<idx_t>(E, g.d[k] + 2 * (g.reach[k] + kRun));
    for (Scratch& t : scratch) {  // (allocated here: an exception must not leave a parallel region)
        t.sheet.resize(static_cast<size_t>(std::max(g.d[0], g.d[1]) * g.d[2]));
        t.have.resize(static_cast<size_t>(E));
        t.at.resize(static_cast<size_t>(E));
        t.next.resize(static_cast<size_t>(E));
    }
    idx_t filled = 0;
    for (int axis = 0; axis < 3; axis++) {
        if (g.reach[axis] < 1) continue;
        // (z lines: only the data's rows y have a value before the first pass)
        const idx_t s0 = axis == 0 ? g.o[1] : 0, s1 = axis == 0 ? g.o[1] + g.n[1] : g.d[0];
#pragma omp parallel for num_threads(nt) schedule(dynamic, 1) reduction(+ : filled)
        for (idx_t s = s0; s < s1; s++) filled += f.sheet(axis, s, off.data(), scratch[omp_get_thread_num()]);
    }
    return filled;
}

template idx_t fill_lines<uint16_t>(uint16_t*, const uint16_t*, const LineGeom&, const std::vector<int>&, double,
                                    bool, int);
template idx_t fill_lines<float>(float*, const float*, const LineGeom&, const std::vector<int>&, double, bool, int);
template idx_t fill_lines<double>(double*, const double*, const LineGeom&, const std::vector<int>&, double, bool,
                                  int);

}  // namespace pk5d::decon
