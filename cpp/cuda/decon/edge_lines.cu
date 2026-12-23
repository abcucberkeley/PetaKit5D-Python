// The line fill of petakit5d.decon.edges (edge_fill 'lines') on a GPU: cpp/decon/lines.cpp's rules, and its
// bytes (double sums in the same order; compiled without fused multiply-adds). One thread takes one line. The
// z lines read what has a value from the data alone (nothing is filled before them), so that no thread sees
// another's voxels; a y or x line is a closed ring, or ends at the array's, and is one thread's own.
typedef long long idx_t;
typedef unsigned long long cnt_t;
#define LOOP(i, n) for (idx_t i = blockIdx.x * (idx_t)blockDim.x + threadIdx.x; i < (n); \
                        i += (idx_t)blockDim.x * gridDim.x)
#define RUN 3
#define BOX 2

__device__ __forceinline__ double above(const double v, const double bg) {
    const double t = v - bg;
    return t > 0.0 ? t : 0.0;
}
__device__ __forceinline__ void put(unsigned short* o, const double bg, const double v) {
    *o = (unsigned short)floor(bg + 0.5 + v);
}
__device__ __forceinline__ void put(float* o, const double bg, const double v) { *o = (float)(bg + v); }
__device__ __forceinline__ void put(double* o, const double bg, const double v) { *o = bg + v; }

template <typename T>
struct Fill {
    T* a;          // the padded array of dz x dy x dx
    const T* raw;  // the data, of nz x ny x nx, from the voxel (oz, oy, ox) on
    int oz, oy, ox, nz, ny, nx, dz, dy, dx;
    int real;
    double bg;

    __device__ __forceinline__ bool inside(int z, int y, int x) const {
        z -= oz; y -= oy; x -= ox;
        return z >= 0 && z < nz && y >= 0 && y < ny && x >= 0 && x < nx;
    }
    __device__ __forceinline__ T data(int z, int y, int x) const {
        return raw[((idx_t)(z - oz) * ny + (y - oy)) * nx + (x - ox)];
    }
    __device__ __forceinline__ bool is_data(int z, int y, int x) const {
        return inside(z, y, x) && (real || data(z, y, x) != 0);
    }
    __device__ __forceinline__ T* at(int z, int y, int x) const { return a + ((idx_t)z * dy + y) * dx + x; }
    __device__ double value(int z, int y, int x) const {
        if (!is_data(z, y, x)) return above((double)*at(z, y, x), bg);
        const int j0 = max(oy, y - BOX), j1 = min(oy + ny - 1, y + BOX);
        const int i0 = max(ox, x - BOX), i1 = min(ox + nx - 1, x + BOX);
        double s = 0.0;
        int c = 0;
        for (int j = j0; j <= j1; j++)
            for (int i = i0; i <= i1; i++) {
                const T u = data(z, j, i);
                if (real || u != 0) {
                    s += above((double)u, bg);
                    c++;
                }
            }
        return s / c;
    }
};

__device__ __forceinline__ double mix(const bool u1, const bool u2, const double m1, const double m2, const int dl,
                                      const int dr) {
    return u1 && u2 ? (m1 * dr + m2 * dl) / (dl + dr) : u1 ? m1 : m2;
}

// off: the x offsets of the planes -(reach + RUN) .. dz + reach + RUN - 1; the lines c0 .. c1 - 1 of each row y
template <typename T>
__global__ void lines_z(T* a, const T* raw, const int* off, cnt_t* count, const int oz, const int oy, const int ox,
                        const int nz, const int ny, const int nx, const int dz, const int dy, const int dx,
                        const int real, const double bg, const int reach, const int ring, const int c0,
                        const int c1) {
    const Fill<T> f = {a, raw, oz, oy, ox, nz, ny, nx, dz, dy, dx, real, bg};
    const int w = reach + RUN, E = dz + 2 * w, nc = c1 - c0;
    cnt_t filled = 0;
    LOOP(i, (idx_t)ny * nc) {
        const int y = oy + (int)(i / nc), c = c0 + (int)(i % nc);
        auto plane = [&](const int e) {
            const int k = e - w;
            return k >= 0 && k < dz ? k : ring ? (k % dz + dz) % dz : -1;
        };
        auto have = [&](const int e) {
            const int k = plane(e);
            return k >= 0 && f.is_data(k, y, c + off[e]);
        };
        auto side = [&](int e, const int step) {
            double v = 0.0;
            int n = 0;
            for (; n < RUN && e >= 0 && e < E && have(e); n++, e += step) v += f.value(plane(e), y, c + off[e]);
            return v / n;
        };
        int last = -1;
        for (int e = 0; e < w + dz;) {
            if (have(e)) {
                last = e++;
                continue;
            }
            int r = e + 1;
            while (r < E && !have(r)) r++;
            const int t0 = max(e, w), t1 = min(r, w + dz);
            if (t0 < t1) {
                const bool l = last >= 0 && t0 - last <= reach, g = r < E && r - (t1 - 1) <= reach;
                const double m1 = l ? side(last, -1) : 0.0, m2 = g ? side(r, 1) : 0.0;
                for (int t = t0; (l || g) && t < t1; t++) {
                    const int x = c + off[t], dl = t - last, dr = r - t;
                    const bool u1 = l && dl <= reach, u2 = g && dr <= reach;
                    if (x < 0 || x >= dx || !(u1 || u2)) continue;
                    put(f.at(t - w, y, x), bg, mix(u1, u2, m1, m2, dl, dr));
                    filled += f.inside(t - w, y, x);
                }
            }
            e = r;
        }
    }
    if (filled) atomicAdd(count, filled);
}

// the lines along y (axis 1) or x (axis 2) of every plane
template <typename T>
__global__ void lines_yx(T* a, const T* raw, cnt_t* count, const int oz, const int oy, const int ox, const int nz,
                         const int ny, const int nx, const int dz, const int dy, const int dx, const int real,
                         const double bg, const int reach, const int ring, const int axis) {
    const Fill<T> f = {a, raw, oz, oy, ox, nz, ny, nx, dz, dy, dx, real, bg};
    const int L = axis == 1 ? dy : dx, across = axis == 1 ? dx : dy;
    cnt_t filled = 0;
    LOOP(i, (idx_t)dz * across) {
        const int z = (int)(i / across), c = (int)(i % across);
        auto have = [&](const int k) {
            const int y = axis == 1 ? k : c, x = axis == 1 ? c : k;
            return *f.at(z, y, x) != 0 || (real && f.inside(z, y, x));
        };
        auto value = [&](const int k) { return axis == 1 ? f.value(z, k, c) : f.value(z, c, k); };
        // a ring is walked from the first voxel of a run on; its last gap ends at that run, whose length
        // (up to RUN) is taken first: the gap after it is filled before the last one
        int base = 0, n0 = 0;
        if (ring) {
            base = -1;
            bool before = have(L - 1);
            for (int k = 0; k < L && base < 0; k++) {
                const bool now = have(k);
                if (now && !before) base = k;
                before = now;
            }
            if (base < 0) continue;  // (no voxel has a value, or all have)
            while (n0 < RUN && have((base + n0) % L)) n0++;
        }
        auto at = [&](const int k) { return base + k < L ? base + k : base + k - L; };
        int last = -1, run = 0;
        for (int k = 0; k < L;) {
            if (have(at(k))) {
                last = k++;
                run++;
                continue;
            }
            int r = k + 1;
            while (r < L && !have(at(r))) r++;
            const bool l = last >= 0 && k - last <= reach, g = (r < L || ring) && 1 <= reach;
            double m1 = 0.0, m2 = 0.0;
            if (l) {
                const int n = min(run, RUN);
                for (int q = 0; q < n; q++) m1 += value(at(last - q));
                m1 /= n;
            }
            if (g) {
                int n = 0;
                if (r < L)
                    for (; n < RUN && r + n < L && have(at(r + n)); n++) m2 += value(at(r + n));
                else
                    for (; n < n0; n++) m2 += value((base + n) % L);
                m2 /= n;
            }
            for (int t = k; (l || g) && t < r; t++) {
                const int dl = t - last, dr = r - t;
                const bool u1 = l && dl <= reach, u2 = g && dr <= reach;
                if (!(u1 || u2)) continue;
                const int q = at(t), y = axis == 1 ? q : c, x = axis == 1 ? c : q;
                put(f.at(z, y, x), bg, mix(u1, u2, m1, m2, dl, dr));
                filled += f.inside(z, y, x);
            }
            run = 0;
            k = r;
        }
    }
    if (filled) atomicAdd(count, filled);
}
