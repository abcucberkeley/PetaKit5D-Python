// The resize passes, compiled once per instruction set (module.cpp includes this file with
// PK5D_RS_NS, the namespace, and PK5D_RS_ISA, the target attribute). Each output value is one
// sum in double, in tap order, from +0: acc = ((0 + w0 x0) + w1 x1) + ..., every tap
// multiplied (a weight of 0 included, so Inf * 0 gives NaN as in MATLAB), then rounded to the
// class (single: to nearest; integers: floor(acc + 0.5), or ceil(acc - 0.5) below 0, saturated,
// NaN to 0). No fused multiply-adds (-ffp-contract=off): the vector width changes no bits.
// A sum that comes out NaN is computed again by nan_sum, which gives MATLAB's NaN payload
// whatever the compiler's operand order and the processor's NaN rules.
namespace PK5D_RS_NS {

// MATLAB's NaN of a NaN sum (measured on R2024b): the first NaN in tap order stays, as the
// sum's first operand keeps its NaN: a NaN input's payload (quieted), MATLAB's NaN
// (0xFFF8000000000000) for Inf * 0 and for Inf - Inf. s points at the line's first value,
// stride apart.
template <typename T>
PK5D_RS_ISA double nan_sum(const T *s, i64 stride, const double *wi, const i64 *ii, i64 P) {
    double acc = 0.0;
    for (i64 k = 0; k < P; k++) {
        const double x = static_cast<double>(s[ii[k] * stride]);
        if (x != x) return quiet_nan(x);
        if (wi[k] == 0 && std::isinf(x)) return matlab_nan();
        const double r = acc + wi[k] * x;
        if (r != r) return matlab_nan();
        acc = r;
    }
    return acc;
}

template <typename T>
PK5D_RS_ISA inline T to_class(double a) {
    if constexpr (std::is_same_v<T, double>) {
        return a;
    } else if constexpr (std::is_same_v<T, float>) {
        return static_cast<float>(a);
    } else {
        constexpr double lo = static_cast<double>(std::numeric_limits<T>::min());
        constexpr double hi = static_cast<double>(std::numeric_limits<T>::max());
        if (!(a == a)) return T(0);
        const double r = a >= 0 ? std::floor(a + 0.5) : std::ceil(a - 0.5);
        if (r <= lo) return std::numeric_limits<T>::min();
        if (r >= hi) return std::numeric_limits<T>::max();
        return static_cast<T>(r);
    }
}

// along an axis of an array viewed as (outer, n_in, inner) -> (outer, n_out, inner); w and ind
// are n_out x P (ind 0-based along the axis)
template <typename T>
PK5D_RS_ISA void resize_lines(const T *src, T *dst, i64 outer, i64 n_in, i64 inner, i64 n_out,
                              const double *w, const i64 *ind, i64 P, int nt) {
    if (outer == 0 || n_out == 0 || inner == 0) return;
    if (inner == 1) {
        // along the contiguous axis: a gather per output value
#pragma omp parallel for schedule(static) num_threads(nt)
        for (i64 o = 0; o < outer; o++) {
            const T *s = src + o * n_in;
            T *d = dst + o * n_out;
            for (i64 i = 0; i < n_out; i++) {
                const double *wi = w + i * P;
                const i64 *ii = ind + i * P;
                double acc = 0.0;
                for (i64 k = 0; k < P; k++) acc = acc + wi[k] * static_cast<double>(s[ii[k]]);
                if (acc != acc) acc = nan_sum(s, 1, wi, ii, P);
                d[i] = to_class<T>(acc);
            }
        }
        return;
    }
    // along a strided axis: whole rows of `inner` values, in blocks that fit the cache
    constexpr i64 B = 1024;
    const i64 nb = (inner + B - 1) / B;
    const i64 total = outer * n_out * nb;
#pragma omp parallel num_threads(nt)
    {
        alignas(64) double acc[B];
#pragma omp for schedule(static)
        for (i64 t = 0; t < total; t++) {
            const i64 b = t % nb;
            const i64 oi = t / nb;
            const i64 i = oi % n_out;
            const i64 o = oi / n_out;
            const i64 j0 = b * B;
            const i64 len = std::min(B, inner - j0);
            for (i64 j = 0; j < len; j++) acc[j] = 0.0;
            const double *wi = w + i * P;
            const i64 *ii = ind + i * P;
            for (i64 k = 0; k < P; k++) {
                const double wk = wi[k];
                const T *s = src + (o * n_in + ii[k]) * inner + j0;
                for (i64 j = 0; j < len; j++) acc[j] = acc[j] + wk * static_cast<double>(s[j]);
            }
            bool nan = false;
            for (i64 j = 0; j < len; j++) nan |= acc[j] != acc[j];
            if (nan) {
                const T *line = src + o * n_in * inner + j0;
                for (i64 j = 0; j < len; j++)
                    if (acc[j] != acc[j]) acc[j] = nan_sum(line + j, inner, wi, ii, P);
            }
            T *d = dst + (o * n_out + i) * inner + j0;
            for (i64 j = 0; j < len; j++) d[j] = to_class<T>(acc[j]);
        }
    }
}

// index copies along an axis (the passes whose weights are one-hot): out(i) = in(idx[i])
template <typename T>
PK5D_RS_ISA void gather_lines(const T *src, T *dst, i64 outer, i64 n_in, i64 inner, i64 n_out,
                              const i64 *idx, int nt) {
    if (outer == 0 || n_out == 0 || inner == 0) return;
    if (inner == 1) {
#pragma omp parallel for schedule(static) num_threads(nt)
        for (i64 o = 0; o < outer; o++) {
            const T *s = src + o * n_in;
            T *d = dst + o * n_out;
            for (i64 i = 0; i < n_out; i++) d[i] = s[idx[i]];
        }
        return;
    }
    const i64 total = outer * n_out;
#pragma omp parallel for schedule(static) num_threads(nt)
    for (i64 t = 0; t < total; t++) {
        const i64 i = t % n_out;
        const i64 o = t / n_out;
        std::memcpy(dst + (o * n_out + i) * inner, src + (o * n_in + idx[i]) * inner,
                    static_cast<size_t>(inner) * sizeof(T));
    }
}

// The mean of each block of rz x ry x rx voxels of a (nz, ny, nx) C array in single, as
// MATLAB's sums give it (matlabcompat.resize.imresize3_average): the values converted to
// single, each y line of a block added in index order, then the line sums along x, then those
// along z, every addition in single from the first term on; the sum divided in double by the
// block's voxels inside the image and rounded to single. Every output has its own additions in
// that one order, so neither the vector width nor the thread count changes a bit. The caller
// keeps to the block sizes for which MATLAB adds in index order.

// the sums of the R neighbours in the n groups of a line, each in index order; add: added to d
template <int R>
PK5D_RS_ISA inline void add_groups_of(const float *s, float *d, i64 n, bool add) {
    if (add) {
        for (i64 i = 0; i < n; i++) {
            float a = s[i * R];
            for (int k = 1; k < R; k++) a = a + s[i * R + k];
            d[i] = d[i] + a;
        }
    } else {
        for (i64 i = 0; i < n; i++) {
            float a = s[i * R];
            for (int k = 1; k < R; k++) a = a + s[i * R + k];
            d[i] = a;
        }
    }
}

PK5D_RS_ISA inline void add_groups(const float *s, i64 rx, float *d, i64 n, bool add) {
    switch (rx) {
        case 1: return add_groups_of<1>(s, d, n, add);
        case 2: return add_groups_of<2>(s, d, n, add);
        case 3: return add_groups_of<3>(s, d, n, add);
        case 4: return add_groups_of<4>(s, d, n, add);
        default: break;
    }
    for (i64 i = 0; i < n; i++) {
        float a = s[i * rx];
        for (i64 k = 1; k < rx; k++) a = a + s[i * rx + k];
        d[i] = add ? d[i] + a : a;
    }
}

// line = the sums of ny rows (stride nx) of n values, each in index order
template <typename T>
PK5D_RS_ISA inline void add_rows(const T *s, i64 nx, i64 ny, i64 n, float *line) {
    for (i64 j = 0; j < n; j++) line[j] = static_cast<float>(s[j]);
    for (i64 y = 1; y < ny; y++) {
        const T *r = s + y * nx;
        for (i64 j = 0; j < n; j++) line[j] = line[j] + static_cast<float>(r[j]);
    }
}

template <typename T>
PK5D_RS_ISA void block_mean(const T *src, float *dst, i64 nz, i64 ny, i64 nx, i64 rz, i64 ry,
                            i64 rx, int nt) {
    const i64 mz = (nz + rz - 1) / rz, my = (ny + ry - 1) / ry, mx = (nx + rx - 1) / rx;
    // the groups of a line in tiles of about 2,048 values, which stay in the first cache
    const i64 tile = std::max<i64>(1, 2048 / rx);
#pragma omp parallel num_threads(nt)
    {
        std::vector<float> buf(static_cast<size_t>(tile * rx));
        float *line = buf.data();
#pragma omp for schedule(static)
        for (i64 t = 0; t < mz * my; t++) {
            const i64 z0 = t / my * rz, y0 = t % my * ry;
            const i64 bz = std::min(rz, nz - z0), by = std::min(ry, ny - y0);
            float *d = dst + t * mx;
            for (i64 i0 = 0; i0 < mx; i0 += tile) {
                const i64 i1 = std::min(mx, i0 + tile);
                const i64 whole = std::min(i1, nx / rx);  // the groups that lie in the image
                const i64 x0 = i0 * rx, n = std::min(nx, i1 * rx) - x0;
                for (i64 z = 0; z < bz; z++) {
                    add_rows(src + ((z0 + z) * ny + y0) * nx + x0, nx, by, n, line);
                    add_groups(line, rx, d + i0, whole - i0, z > 0);
                    if (whole < i1) {
                        const float *l = line + (whole - i0) * rx;
                        float a = l[0];
                        for (i64 k = 1; k < nx - whole * rx; k++) a = a + l[k];
                        d[whole] = z > 0 ? d[whole] + a : a;
                    }
                }
            }
            bool nan = false;
            for (i64 i = 0; i < mx; i++) nan |= d[i] != d[i];
            if (nan)
                for (i64 i = 0; i < mx; i++)
                    if (d[i] != d[i])
                        d[i] = nan_block_sum(src + (z0 * ny + y0) * nx + i * rx, ny, nx, bz, by,
                                             std::min(rx, nx - i * rx));
            for (i64 i = 0; i < mx; i++) {
                const i64 bx = std::min(rx, nx - i * rx);
                // (MATLAB adds a partial block's padding, which makes a sum of -0 a +0)
                if (bz < rz || by < ry || bx < rx) d[i] = d[i] + 0.0f;
                d[i] = static_cast<float>(static_cast<double>(d[i]) /
                                          static_cast<double>(bz * by * bx));
            }
        }
    }
}

}  // namespace PK5D_RS_NS
