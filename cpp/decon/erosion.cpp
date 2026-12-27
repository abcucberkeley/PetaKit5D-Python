// decon_mask_edge_erosion_mex on (z, y, x) masks, with the mex's result (that of MATLAB's imerode): each z
// slice of a mask is eroded by a sequence of 2D neighborhoods as imerode applies a decomposed structuring
// element (e.g., the periodic lines of strel('disk', r)): the slice is padded with true by pad_ul and pad_lr
// (morphop's padding for decompositions), eroded by each neighborhood in turn with pixels outside the padded
// slice counting as true, and cropped back. Then the mask is eroded along z by a line of 2 * rz + 1 voxels
// (voxels outside the volume count as true), as imerode with true(2 * rz + 1, 1) along z. The erosion by a
// neighborhood is B(y, x) = all of A(y + i - cy, x + j - cx) over its nonzero elements (i, j), with the
// center (cy, cx) = floor((size + 1) / 2), as imerode's. With clear_border the first and last rows and
// columns (3D: and slices) are false first.
//
// An AND does not depend on the order it is taken in, nor on how many voxels it takes at once: the masks are
// eroded on bits, 64 voxels a word, so that a pass touches an eighth of the memory and one operation erodes 64
// voxels. The slices are eroded row by row along x (the mex: column by column along y), and the threads split
// whole slices or the rows of a slice. All operations are on integers, so the results are the same on every
// platform; SSE2 (part of x86-64) only packs and unpacks 16 voxels instead of 8 at a time.
//
// Voxel x of a row is bit x % 64 of its word x / 64. A padded row has words of its own for the padding before
// the row, so that the row starts at a word there too and is copied in and out without shifts. The bits that
// belong to no pixel of the padded slice stay 1, as they count as true.
#include <omp.h>

#include <algorithm>
#include <atomic>
#include <cstring>
#include <utility>
#include <vector>

#include "decon.hpp"

#if defined(__SSE2__) || defined(_M_X64)
#include <emmintrin.h>
#define PK5D_EROSION_SSE2 1
#endif

namespace pk5d::decon {
namespace {

using word_t = uint64_t;
constexpr word_t ALL = ~static_cast<word_t>(0);
constexpr idx_t BITS = 64;

inline idx_t words_of(idx_t n) { return (n + BITS - 1) / BITS; }
// the lowest n bits (0 .. 64)
inline word_t low_bits(idx_t n) { return n >= BITS ? ALL : (static_cast<word_t>(1) << n) - 1; }

struct Geom {
    const ErosionPlan* p;
    idx_t h, w, d;      // mask size: rows (y), columns (x), slices
    idx_t nw;           // words of a mask's row
    idx_t hp;           // rows of the padded slice
    idx_t gl, wp;       // words before the row, and of the whole padded row
    word_t head, tail;  // the bits of the padded row's first and last word that are outside the padded slice
    idx_t gc, wg;       // guard words on each side of a padded row (true, never written), and the buffer's row
    int ns;
};

// row r of a buffer of the padded slice
inline word_t* row_of(const Geom& g, word_t* a, idx_t r) { return a + r * g.wg + g.gc; }
inline const word_t* row_of(const Geom& g, const word_t* a, idx_t r) { return a + r * g.wg + g.gc; }

// 8 voxels as the lowest 8 bits: bytes that aren't 0 are made 1, and the product moves byte k's bit to bit
// 56 + k (the shifts put the bytes in order whatever the machine's byte order)
inline word_t pack8(const uint8_t* s) {
    constexpr word_t LOW7 = 0x7f7f7f7f7f7f7f7fULL, ONES = 0x0101010101010101ULL;
    word_t b = 0;
    for (int k = 0; k < 8; k++) b |= static_cast<word_t>(s[k]) << (8 * k);
    b = ((((b & LOW7) + LOW7) | b) >> 7) & ONES;
    return (b * 0x0102040810204080ULL) >> 56;
}

// the lowest 8 bits as 8 bytes 0 or 1
inline void unpack8(word_t v, uint8_t* o) {
    constexpr word_t LOW7 = 0x7f7f7f7f7f7f7f7fULL, ONES = 0x0101010101010101ULL;
    word_t b = ((v & 0xff) * ONES) & 0x8040201008040201ULL;  // bit k alone in byte k
    b = ((((b & LOW7) + LOW7) | b) >> 7) & ONES;
    for (int k = 0; k < 8; k++) o[k] = static_cast<uint8_t>(b >> (8 * k));
}

// n voxels (at most 64) as a word, the bits after them 0
word_t pack_word(const uint8_t* s, idx_t n) {
    word_t v = 0;
    idx_t k = 0;
#ifdef PK5D_EROSION_SSE2
    const __m128i zero = _mm_setzero_si128();
    for (; k + 16 <= n; k += 16) {
        const __m128i b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + k));
        v |= static_cast<word_t>(0xffff ^ _mm_movemask_epi8(_mm_cmpeq_epi8(b, zero))) << k;
    }
#endif
    for (; k + 8 <= n; k += 8) v |= pack8(s + k) << k;
    for (; k < n; k++) v |= static_cast<word_t>(s[k] != 0) << k;
    return v;
}

// stream: written past the caches, which saves reading a large result's memory before it is overwritten
void unpack_row(const word_t* a, idx_t w, uint8_t* o, [[maybe_unused]] bool stream) {
    idx_t x = 0;
#ifdef PK5D_EROSION_SSE2
    const __m128i bit = _mm_set1_epi64x(static_cast<long long>(0x8040201008040201ULL)), one = _mm_set1_epi8(1);
    stream = stream && reinterpret_cast<uintptr_t>(o) % 16 == 0;
    for (; x + 16 <= w; x += 16) {
        // 16 bits, the first 8 in the lower 8 bytes: bit k alone in byte k, and then 1 where it is set
        __m128i v = _mm_cvtsi32_si128(static_cast<int>((a[x / BITS] >> (x % BITS)) & 0xffff));
        v = _mm_unpacklo_epi8(v, v);
        v = _mm_shufflelo_epi16(v, 0x50);
        v = _mm_and_si128(_mm_shuffle_epi32(v, 0x50), bit);
        v = _mm_and_si128(_mm_cmpeq_epi8(v, bit), one);
        if (stream) {
            _mm_stream_si128(reinterpret_cast<__m128i*>(o + x), v);
        } else {
            _mm_storeu_si128(reinterpret_cast<__m128i*>(o + x), v);
        }
    }
#endif
    for (; x + 8 <= w; x += 8) unpack8(a[x / BITS] >> (x % BITS), o + x);
    for (; x < w; x++) o[x] = static_cast<uint8_t>((a[x / BITS] >> (x % BITS)) & 1);
}

// rows r0 .. r1 - 1 of the padded slice from slice z of A (clear: the whole slice false)
void load_rows(const Geom& g, const uint8_t* src, bool clear, word_t* a, idx_t r0, idx_t r1) {
    const ErosionPlan& p = *g.p;
    for (idx_t r = r0; r < r1; r++) {
        word_t* row = row_of(g, a, r);
        std::fill(row, row + g.wp, ALL);
        const idx_t y = r - p.pu[0];
        if (y < 0 || y >= g.h) continue;
        word_t* cc = row + g.gl;
        const bool clear_row = clear || (p.clear_border && (y == 0 || y == g.h - 1));
        const uint8_t* s = src + y * g.w;
        for (idx_t q = 0; q < g.nw; q++) {
            const idx_t n = std::min(BITS, g.w - q * BITS);
            cc[q] = (clear_row ? 0 : pack_word(s + q * BITS, n)) | ~low_bits(n);
        }
        if (p.clear_border) {
            cc[0] &= ~static_cast<word_t>(1);
            cc[(g.w - 1) / BITS] &= ~(static_cast<word_t>(1) << ((g.w - 1) % BITS));
        }
    }
}

// erosion by neighborhood k of rows r0 .. r1 - 1 of the padded slice, from a to b
void erode_rows(const Geom& g, int k, const word_t* a, word_t* b, idx_t r0, idx_t r1) {
    const ErosionPlan& p = *g.p;
    const idx_t wp = g.wp;
    for (idx_t r = r0; r < r1; r++) {
        word_t* __restrict o = row_of(g, b, r);
        std::fill(o, o + wp, ALL);
        for (int i = p.start[k]; i < p.start[k + 1]; i++) {
            const idx_t rr = r + p.dr[i], dc = p.dc[i];
            if (rr < 0 || rr >= g.hp) continue;
            // the 64 pixels from dc on: the end of one word and the start of the next
            const idx_t f = dc >= 0 ? dc / BITS : -((-dc + BITS - 1) / BITS);
            const int lo = static_cast<int>(dc - f * BITS), hi = static_cast<int>(BITS) - lo;
            const word_t* __restrict s = row_of(g, a, rr) + f;
            if (lo == 0) {
                for (idx_t c = 0; c < wp; c++) o[c] &= s[c];
            } else {
                for (idx_t c = 0; c < wp; c++) o[c] &= (s[c] >> lo) | (s[c + 1] << hi);
            }
        }
        o[0] |= g.head;
        o[wp - 1] |= g.tail;
    }
}

// rows y0 .. y1 - 1 of the cropped slice from the padded slice a to a slice of the eroded bits
void store_rows(const Geom& g, const word_t* a, word_t* dst, idx_t y0, idx_t y1) {
    for (idx_t y = y0; y < y1; y++) {
        std::memcpy(dst + y * g.nw, row_of(g, a, g.p->pu[0] + y) + g.gl, sizeof(word_t) * static_cast<size_t>(g.nw));
    }
}

bool cleared(const Geom& g, idx_t z) { return g.p->clear_border && g.d > 1 && (z == 0 || z == g.d - 1); }

// the 2D erosions of slice z from A to its bits in B with the buffers a and b (guards true); serial
void erode_slice(const Geom& g, const uint8_t* A, word_t* B, idx_t z, word_t* a, word_t* b) {
    load_rows(g, A + z * g.h * g.w, cleared(g, z), a, 0, g.hp);
    for (int k = 0; k < g.ns; k++) {
        erode_rows(g, k, a, b, 0, g.hp);
        std::swap(a, b);
    }
    store_rows(g, a, B + z * g.h * g.nw, 0, g.h);
}

// the same with the rows split among the threads (for few slices)
void erode_slice_parallel(const Geom& g, const uint8_t* A, word_t* B, idx_t z, word_t* a, word_t* b, int nt) {
    const bool clear = cleared(g, z);
#pragma omp parallel num_threads(nt)
    {
        word_t* ta = a;
        word_t* tb = b;
#pragma omp for schedule(static)
        for (idx_t r = 0; r < g.hp; r++) load_rows(g, A + z * g.h * g.w, clear, ta, r, r + 1);
        for (int k = 0; k < g.ns; k++) {
#pragma omp for schedule(static)
            for (idx_t r = 0; r < g.hp; r++) erode_rows(g, k, ta, tb, r, r + 1);
            std::swap(ta, tb);
        }
#pragma omp for schedule(static)
        for (idx_t y = 0; y < g.h; y++) store_rows(g, ta, B + z * g.h * g.nw, y, y + 1);
    }
}

// erosion of the bits B along z by 2 * rz + 1 voxels, in place: a row of all slices at a time, in a thread's
// buffer. v[z] is first the AND of the slices z .. z + m - 1, with m doubled up to the window's length (the
// slices after the last are true); two of them that overlap make a window.
void erode_z(const Geom& g, word_t* B, idx_t rz, int nt) {
    const idx_t nw = g.nw, d = g.d, plane = g.h * nw;
    rz = std::min(rz, d - 1);
    const idx_t len = 2 * rz + 1;
    const idx_t n = d + rz;  // (rz slices of true before the first, where the first windows begin)
    const size_t row = sizeof(word_t) * static_cast<size_t>(nw);
    std::vector<std::vector<word_t>> bufs(static_cast<size_t>(nt), std::vector<word_t>(static_cast<size_t>(n * nw)));
#pragma omp parallel for num_threads(nt) schedule(static)
    for (idx_t y = 0; y < g.h; y++) {
        word_t* v = bufs[static_cast<size_t>(omp_get_thread_num())].data();
        std::fill(v, v + rz * nw, ALL);
        for (idx_t z = 0; z < d; z++) std::memcpy(v + (rz + z) * nw, B + z * plane + y * nw, row);
        // v[i] &= v[i + by] for the slices that have one (upwards: v[i + by] is not changed yet)
        const auto join = [&](idx_t by) {
            for (idx_t i = 0; i < (n - by) * nw; i++) v[i] &= v[i + by * nw];
        };
        idx_t m = 1;
        for (; 2 * m <= len; m *= 2) join(m);
        if (m < len) join(len - m);
        for (idx_t z = 0; z < d; z++) std::memcpy(B + z * plane + y * nw, v + z * nw, row);
    }
}

}  // namespace

bool all_true(const uint8_t* a, idx_t n, int nt) {
    constexpr idx_t block = static_cast<idx_t>(1) << 18;
    std::atomic<bool> hole{false};
#pragma omp parallel for num_threads(nt) schedule(static)
    for (idx_t i = 0; i < (n + block - 1) / block; i++) {
        if (hole.load(std::memory_order_relaxed)) continue;
        const size_t len = static_cast<size_t>(std::min(block, n - i * block));
        if (std::memchr(a + i * block, 0, len) != nullptr) hole.store(true, std::memory_order_relaxed);
    }
    return !hole.load();
}

void mask_edge_erosion(const uint8_t* A, uint8_t* B, idx_t nz, idx_t ny, idx_t nx, const ErosionPlan& p, int nt) {
    Geom g;
    g.p = &p;
    g.h = ny;
    g.w = nx;
    g.d = nz;
    if (g.h * g.w * g.d == 0) return;
    g.ns = static_cast<int>(p.start.size()) - 1;
    idx_t reach = 0;
    for (const int dc : p.dc) reach = std::max<idx_t>(reach, dc < 0 ? -static_cast<idx_t>(dc) : dc);
    g.nw = words_of(g.w);
    g.hp = g.h + p.pu[0] + p.pl[0];
    g.gl = words_of(p.pu[1]);
    const idx_t columns = g.gl * BITS + g.w + p.pl[1];
    g.wp = words_of(columns);
    g.head = low_bits(g.gl * BITS - p.pu[1]);
    g.tail = ~low_bits(columns - (g.wp - 1) * BITS);
    g.gc = words_of(reach) + 1;
    g.wg = g.wp + 2 * g.gc;
    // (B is written only after the whole of A is read: B may be A)
    Owned<word_t> bits(static_cast<size_t>(g.d * g.h * g.nw));
    const size_t bsz = static_cast<size_t>(g.hp * g.wg);
    // slices: per thread with whole slices when there are enough of them, otherwise the rows split
    const size_t held = 2 * bsz * sizeof(word_t) * static_cast<size_t>(nt);
    const bool per_thread = nt == 1 || (g.d >= 2 * static_cast<idx_t>(nt) && held <= (static_cast<size_t>(1) << 32));
    if (per_thread) {
        std::vector<std::vector<word_t>> bufs(static_cast<size_t>(2 * nt), std::vector<word_t>(bsz, ALL));
#pragma omp parallel for num_threads(nt) schedule(dynamic, 1)
        for (idx_t z = 0; z < g.d; z++) {
            const size_t t = static_cast<size_t>(omp_get_thread_num());
            erode_slice(g, A, bits.p, z, bufs[2 * t].data(), bufs[2 * t + 1].data());
        }
    } else {
        std::vector<word_t> a(bsz, ALL), b(bsz, ALL);
        for (idx_t z = 0; z < g.d; z++) erode_slice_parallel(g, A, bits.p, z, a.data(), b.data(), nt);
    }
    if (g.d > 1 && p.rz > 0) erode_z(g, bits.p, p.rz, nt);
    const bool stream = g.d * g.h * g.w >= (static_cast<idx_t>(1) << 26);  // (more than the caches hold)
#pragma omp parallel num_threads(nt)
    {
#pragma omp for schedule(static)
        for (idx_t r = 0; r < g.d * g.h; r++) unpack_row(bits.p + r * g.nw, g.w, B + r * g.w, stream);
#ifdef PK5D_EROSION_SSE2
        _mm_sfence();
#endif
    }
}

}  // namespace pk5d::decon
