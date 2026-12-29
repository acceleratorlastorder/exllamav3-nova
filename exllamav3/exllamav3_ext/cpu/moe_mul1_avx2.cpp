#if (defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || defined(_M_IX86))

#include "moe_mul1_avx2_planar.h"
#include <cstdio>
#include <cstdlib>

namespace exl3_moe_cpu {

namespace {

// -------------------------------------------------------------------------------------------
//   AVX2
// -------------------------------------------------------------------------------------------

// maddubs saturates its i16 pair sums (2 * 255 * 127 > 32767), so the product bytes are split
// even/odd; each masked pair then holds a single u8 x s8 product

// State decode: AVX2 has no cross-lane permute wider than one 256-bit (8-lane) register, unlike
// AVX-512's vpermt2var (16-wide, spanning 2 registers = 32 lanes). A row's 8-column half can draw
// from any of the `bits` registers a k-tile occupies (packed_size = 16*bits u16 = bits registers
// of 8 u32 each), so instead of the VNNI path's fixed two-register-pair span, this walks every
// candidate register and blends in only the ones that actually contribute for a given (bits,
// row, half) -- resolved entirely at compile time via row/half/word-selector being template
// parameters, exactly mirroring how VNNI's hi/lo masks are compile-time per row. Requires the
// row loop itself to be compile-time-unrolled (below), not the runtime loop the gather-based
// first cut of this used: a runtime row made the blend masks runtime values too, which needs a
// variable blend (or a gather) instead of a free compile-time-immediate blend, and benchmarking
// showed AVX2 gather is not a win on this hardware (a modest 1.7x over the scalar-decode
// baseline, vs the several-x this register-permute version gets).

constexpr int avx2_regs(int bits, bool hb) { return (tile_words32(bits, hb) + 7) / 8; }

template <int bits, bool hb, int row, bool second_word, int half, int Reg>
constexpr uint8_t avx2_reg_mask()
{
    constexpr auto idx16 = make_row_indices<bits, hb, row, second_word>();
    uint8_t mask = 0;
    for (int i = 0; i < 8; ++i)
        if (idx16[half * 8 + i] / 8 == Reg) mask |= uint8_t(1) << i;
    return mask;
}

template <int bits, bool hb, int row, bool second_word, int half>
constexpr std::array<int32_t, 8> avx2_lane_idx()
{
    constexpr auto idx16 = make_row_indices<bits, hb, row, second_word>();
    std::array<int32_t, 8> out{};
    for (int i = 0; i < 8; ++i) out[i] = idx16[half * 8 + i] % 8;
    return out;
}

// Permutes+blends together only the registers that actually contribute a lane to this half, in
// increasing Reg order (skipped candidates cost nothing -- if constexpr eliminates them, so low
// bitrates collapse to a single unconditional permute, same as VNNI's cheapest case)
template <int bits, bool hb, int row, bool second_word, int half, int Reg = 0>
M1_TARGET_AVX2
M1_ALWAYS_INLINE __m256i avx2_gather_half(const __m256i (&preg)[avx2_regs(bits, hb)])
{
    // All-compile-time-constant arguments: the compiler folds this to a single constant load,
    // same as a hand-written lookup table. No lambda (this function is target-attributed, and
    // GCC does not propagate the target to a lambda's closure -- see moe_mul1_common.h note).
    constexpr auto li = avx2_lane_idx<bits, hb, row, second_word, half>();
    const __m256i lane_idx_v = _mm256_setr_epi32(li[0], li[1], li[2], li[3], li[4], li[5], li[6], li[7]);
    if constexpr (Reg + 1 >= avx2_regs(bits, hb))
    {
        // last candidate: every column not already claimed must come from here
        return _mm256_permutevar8x32_epi32(preg[Reg], lane_idx_v);
    }
    else
    {
        constexpr uint8_t mask = avx2_reg_mask<bits, hb, row, second_word, half, Reg>();
        if constexpr (mask == 0)
        {
            return avx2_gather_half<bits, hb, row, second_word, half, Reg + 1>(preg);
        }
        else
        {
            const __m256i cur = _mm256_permutevar8x32_epi32(preg[Reg], lane_idx_v);
            const __m256i rest = avx2_gather_half<bits, hb, row, second_word, half, Reg + 1>(preg);
            return _mm256_blend_epi32(rest, cur, mask);
        }
    }
}

// Decodes row `row`'s 16 states into two 8-wide registers (cols 0-7, cols 8-15) from the k-tile's
// pre-loaded registers; no scalar decode_state_scalar calls. b0/b1 and the funnel shift follow
// the same bit layout as decode_state_scalar; the shift is shared across each 8-column half (by
// construction of the tile's tensor-core permutation, the same invariant the VNNI path relies on
// for its single per-half s0/s1).
template <int bits, bool hb, int row>
M1_TARGET_AVX2
M1_ALWAYS_INLINE void avx2_row_codes(const __m256i (&preg)[avx2_regs(bits, hb)], __m256i& codes_lo, __m256i& codes_hi)
{
    const __m256i a_lo = avx2_gather_half<bits, hb, row, false, 0>(preg);
    const __m256i b_lo = avx2_gather_half<bits, hb, row, true, 0>(preg);
    const __m256i a_hi = avx2_gather_half<bits, hb, row, false, 1>(preg);
    const __m256i b_hi = avx2_gather_half<bits, hb, row, true, 1>(preg);
    const __m256i mask16 = _mm256_set1_epi32(0xffff);
    if constexpr (hb)
    {
        // The shift alternates between columns at the half-integer rates (see make_col_shifts)
        constexpr auto sh = make_col_shifts<bits, hb, row, 0, false>();
        constexpr auto shc = make_col_shifts<bits, hb, row, 0, true>();
        const __m256i sh_lo = _mm256_setr_epi32(sh[0], sh[1], sh[2], sh[3], sh[4], sh[5], sh[6], sh[7]);
        const __m256i sh_hi = _mm256_setr_epi32(sh[8], sh[9], sh[10], sh[11], sh[12], sh[13], sh[14], sh[15]);
        const __m256i shc_lo = _mm256_setr_epi32(shc[0], shc[1], shc[2], shc[3], shc[4], shc[5], shc[6], shc[7]);
        const __m256i shc_hi = _mm256_setr_epi32(shc[8], shc[9], shc[10], shc[11], shc[12], shc[13], shc[14], shc[15]);
        // When all shifts are <= 16, mask16 discards the left-shifted term (shift 32 is zero).
        if constexpr (*std::max_element(sh.begin(), sh.begin() + 8) <= 16)
            codes_lo = _mm256_and_si256(_mm256_srlv_epi32(b_lo, sh_lo), mask16);
        else
            codes_lo = _mm256_and_si256(_mm256_or_si256(
                _mm256_srlv_epi32(b_lo, sh_lo), _mm256_sllv_epi32(a_lo, shc_lo)), mask16);
        if constexpr (*std::max_element(sh.begin() + 8, sh.end()) <= 16)
            codes_hi = _mm256_and_si256(_mm256_srlv_epi32(b_hi, sh_hi), mask16);
        else
            codes_hi = _mm256_and_si256(_mm256_or_si256(
                _mm256_srlv_epi32(b_hi, sh_hi), _mm256_sllv_epi32(a_hi, shc_hi)), mask16);
        return;
    }
    constexpr int s0 = row_shift<bits, hb, row>(0);
    constexpr int s1 = row_shift<bits, hb, row>(8);
    codes_lo = _mm256_and_si256(_mm256_or_si256(
        _mm256_srli_epi32(b_lo, s0), _mm256_slli_epi32(a_lo, 32 - s0)), mask16);
    codes_hi = _mm256_and_si256(_mm256_or_si256(
        _mm256_srli_epi32(b_hi, s1), _mm256_slli_epi32(a_hi, 32 - s1)), mask16);
}

// Rows == MAX_M retains the runtime bound for existing AVX2 callers.
template <int Rows = MAX_M>
M1_TARGET_AVX2
M1_ALWAYS_INLINE void avx2_accum_row(__m256i codes_lo, __m256i codes_hi, const int32_t* splat_dup, int k,
    int m, __m256i (&acc)[Rows][2], const __m256i& mult, const __m256i& ones32, int row)
{
    static_assert(Rows > 0 && Rows <= MAX_M, "AVX2 row extent");
    // Bytesum-first accumulate: maddubs(prod, 0x01010101) sums each product-byte pair into an
    // i16 lane ((b0+b1), (b2+b3), <= 510). x is OUTSIDE the pair so vpmaddubsw cannot saturate
    // at full +-127 activations; one vpmaddwd per token row against splat_dup (x8 in both 16-bit
    // slots) then folds (b0+b1)*x+(b2+b3)*x into a single i32. 4 shared + 4 per-row ops,
    // bit-exact vs the 16-op masked accumulate it replaces (verified K1-K8 x m1-4 against an
    // exact scalar reference). The token loop is unrolled by hand: with a runtime-bounded loop
    // GCC spills the pair sums and pays per-iteration overhead (~1.4x on Zen 3).
    const __m256i p_lo = _mm256_maddubs_epi16(_mm256_mullo_epi32(codes_lo, mult), ones32);
    const __m256i p_hi = _mm256_maddubs_epi16(_mm256_mullo_epi32(codes_hi, mult), ones32);
    #define ACC_ROW(i) \
        if constexpr ((i) < Rows) \
        if (Rows != MAX_M || (i) < m) { \
            const __m256i xs = _mm256_set1_epi32(splat_dup[static_cast<size_t>(i) * k + row]); \
            acc[i][0] = _mm256_add_epi32(acc[i][0], _mm256_madd_epi16(p_lo, xs)); \
            acc[i][1] = _mm256_add_epi32(acc[i][1], _mm256_madd_epi16(p_hi, xs)); \
        }
    ACC_ROW(0) ACC_ROW(1) ACC_ROW(2) ACC_ROW(3)
    #undef ACC_ROW
}

// Word-level row pairing on AVX2 is gated to bits == 8 ONLY: measured +11% there (each gather
// walks all 8 candidate registers, so halving gathers wins even though the 4 shared word
// registers staying live across the even row's accumulate spills -- AVX2 has 16 architectural
// ymm registers). At every other K the same restructure measured neutral-to-negative
// (K3 -5% 1T / -14% 24T-cold on the 7960X); do not widen the gate without re-measuring.
template <int bits, bool hb, int row = 0, int Rows = MAX_M>
M1_TARGET_AVX2
M1_ALWAYS_INLINE void avx2_rows_accum(
    const __m256i (&preg)[avx2_regs(bits, hb)], const int32_t* splat_dup, int k, int m, __m256i (&acc)[Rows][2],
    const __m256i& mult, const __m256i& ones32)
{
    if constexpr (bits == 8 && !hb)
    {
        if constexpr (row < 16)
        {
            static_assert(word_pair_ok<bits, hb, row>(), "K8 pairs are fully eligible by layout");
            const __m256i a_lo = avx2_gather_half<bits, hb, row, false, 0>(preg);
            const __m256i b_lo = avx2_gather_half<bits, hb, row, true, 0>(preg);
            const __m256i a_hi = avx2_gather_half<bits, hb, row, false, 1>(preg);
            const __m256i b_hi = avx2_gather_half<bits, hb, row, true, 1>(preg);
            constexpr int s0 = row_shift<bits, hb, row>(0);
            constexpr int s1 = row_shift<bits, hb, row>(8);
            const __m256i mask16 = _mm256_set1_epi32(0xffff);
            __m256i codes_lo = _mm256_and_si256(_mm256_or_si256(
                _mm256_srli_epi32(b_lo, s0), _mm256_slli_epi32(a_lo, 32 - s0)), mask16);
            __m256i codes_hi = _mm256_and_si256(_mm256_or_si256(
                _mm256_srli_epi32(b_hi, s1), _mm256_slli_epi32(a_hi, 32 - s1)), mask16);
            avx2_accum_row<Rows>(codes_lo, codes_hi, splat_dup, k, m, acc, mult, ones32, row);
            // Odd row: same gathered words, shifted by an extra `bits` (>= 32 shifts are
            // well-defined zero, so the slli term drops out cleanly when s - bits == 0)
            codes_lo = _mm256_and_si256(_mm256_or_si256(
                _mm256_srli_epi32(b_lo, s0 - bits), _mm256_slli_epi32(a_lo, 32 - (s0 - bits))), mask16);
            codes_hi = _mm256_and_si256(_mm256_or_si256(
                _mm256_srli_epi32(b_hi, s1 - bits), _mm256_slli_epi32(a_hi, 32 - (s1 - bits))), mask16);
            avx2_accum_row<Rows>(codes_lo, codes_hi, splat_dup, k, m, acc, mult, ones32, row + 1);
            avx2_rows_accum<bits, hb, row + 2, Rows>(preg, splat_dup, k, m, acc, mult, ones32);
        }
    }
    else if constexpr (row < 16)
    {
        __m256i codes_lo, codes_hi;
        avx2_row_codes<bits, hb, row>(preg, codes_lo, codes_hi);
        avx2_accum_row<Rows>(codes_lo, codes_hi, splat_dup, k, m, acc, mult, ones32, row);
        avx2_rows_accum<bits, hb, row + 1, Rows>(preg, splat_dup, k, m, acc, mult, ones32);
    }
}

template <int bits, bool hb, int Rows = MAX_M>
M1_TARGET_AVX2
void avx2_tiles(const MoeCpuMatrix& mat, const PreparedIn& in, float* tout, int m, int tn0, int tn1)
{
    const int rows = Rows == MAX_M ? m : Rows;
    const int tiles_k = mat.k / 16;
    const int tiles_n = mat.n / 16;
    constexpr int packed_size = tile_u16(bits, hb);
    const __m256i mult = _mm256_set1_epi32(static_cast<int32_t>(MUL1_MULT));
    const __m256i ones32 = _mm256_set1_epi32(0x01010101);
    const int32_t* splat_dup = in.splat_dup;

    // The k-major stream strides row_stride (>= 8 KB) per step, beyond what the HW prefetcher
    // tracks (swizzled AVX2 matrices skip this kernel: they run the prefetch-free band-2
    // avx2_swz2). Cold-stack (offloaded expert) microbench: +20..70% at K>=4, largest at K8,
    // warm-neutral, so always on. Distance 4 measured best cold (>= 2 everywhere within noise,
    // 4 adds another +10..35% at K5-K8 cold); prefetching past the allocation end is
    // architecturally safe.
    constexpr int pf_lines = (packed_size * 2 + 63) / 64;   // cache lines per tile row
    // bits==6 (96B rows) collapses at distance 4 when cold (reproducibly ~2x slower on both
    // the 7960X and this Zen5 box; the 3-line window from 4 rows out interacts badly with the
    // 96B stride). Distance 2 measures >= everywhere else for K6 while costing <2% warm.
    constexpr int pf_dist = (bits == 6) ? 2 : 4;

    for (int tile_n = tn0; tile_n < tn1; ++tile_n)
    {
        __m256i acc[Rows][2];
        for (int i = 0; i < rows; ++i)
        {
            acc[i][0] = _mm256_setzero_si256();
            acc[i][1] = _mm256_setzero_si256();
        }

        const uint16_t* packed = mat.trellis + static_cast<size_t>(tile_n) * packed_size;
        const size_t row_stride = static_cast<size_t>(tiles_n) * packed_size;
        for (int tile_k = 0; tile_k < tiles_k; ++tile_k, packed += row_stride)
        {
            const uint16_t* pf = packed + row_stride * pf_dist;
            #pragma unroll
            for (int l = 0; l < pf_lines; ++l)
                _mm_prefetch(reinterpret_cast<const char*>(pf) + l * 64, _MM_HINT_T0);

            const int32_t* splat_k = splat_dup + tile_k * 16;
            // One 256-bit (8xu32) register per 8 packed words. Integer rates fill `bits`
            // registers exactly; the half-integer rates end on a 4-word remainder, loaded as such
            // (the tile may be the last one of the allocation)
            constexpr int nreg = avx2_regs(bits, hb);
            __m256i preg[nreg];
            for (int i = 0; i < nreg - 1; ++i)
                preg[i] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(packed + i * 16));
            if constexpr (hb)
                preg[nreg - 1] = _mm256_zextsi128_si256(_mm_loadu_si128(
                    reinterpret_cast<const __m128i*>(packed + (nreg - 1) * 16)));
            else
                preg[nreg - 1] = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(packed + (nreg - 1) * 16));
            avx2_rows_accum<bits, hb, 0, Rows>(preg, splat_k, mat.k, rows, acc, mult, ones32);
        }

        for (int i = 0; i < rows; ++i)
        {
            const float scale = mul1_k_inv() * in.q[i];
            const __m256 corr = _mm256_set1_ps(-510.0f * static_cast<float>(in.sum_x8[i]) * scale);
            float* out = tout + static_cast<size_t>(i) * mat.n + tile_n * 16;
            _mm256_storeu_ps(out, _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc[i][0]), _mm256_set1_ps(scale), corr));
            _mm256_storeu_ps(out + 8, _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc[i][1]), _mm256_set1_ps(scale), corr));
        }
    }
}

// -------------------------------------------------------------------------------------------
//   AVX2 swizzle: band-2 kernel over the group-2 + planar layout (shared helpers in moe_mul1_avx2_planar.h)
// -------------------------------------------------------------------------------------------

template <int bits, int row>
M1_TARGET_AVX2
M1_ALWAYS_INLINE void avx2_row_codes_planar(const __m256i (&preg)[bits], __m256i& codes_lo, __m256i& codes_hi)
{
    const __m256i a_lo = avx2_gather_half_planar<bits, row, false, 0>(preg);
    const __m256i b_lo = avx2_gather_half_planar<bits, row, true, 0>(preg);
    const __m256i a_hi = avx2_gather_half_planar<bits, row, false, 1>(preg);
    const __m256i b_hi = avx2_gather_half_planar<bits, row, true, 1>(preg);
    const __m256i mask16 = _mm256_set1_epi32(0xffff);
    constexpr int s0 = row_shift<bits, false, row>(0);
    constexpr int s1 = row_shift<bits, false, row>(8);
    codes_lo = _mm256_and_si256(_mm256_or_si256(
        _mm256_srli_epi32(b_lo, s0), _mm256_slli_epi32(a_lo, 32 - s0)), mask16);
    codes_hi = _mm256_and_si256(_mm256_or_si256(
        _mm256_srli_epi32(b_hi, s1), _mm256_slli_epi32(a_hi, 32 - s1)), mask16);
}

template <int bits, int row = 0, int Rows = MAX_M, bool hb = false>
M1_TARGET_AVX2
M1_ALWAYS_INLINE void avx2_rows_accum_planar(
    const __m256i (&preg)[avx2_planar_regs(bits, hb)], const int32_t* splat_dup, int k, int m, __m256i (&acc)[Rows][2],
    const __m256i& mult, const __m256i& ones32)
{
    if constexpr (row < 16)
    {
        __m256i codes_lo, codes_hi;
        if constexpr (hb)
        {
            const __m256i lo = avx2_half_state_halfword<bits, row, 0, false>(preg);
            const __m256i hi = avx2_half_state_halfword<bits, row, 1, false>(preg);
            const __m256i mask16 = _mm256_set1_epi32(0xffff);
            codes_lo = _mm256_and_si256(lo, mask16);
            codes_hi = _mm256_and_si256(hi, mask16);
        }
        else
            avx2_row_codes_planar<bits, row>(preg, codes_lo, codes_hi);
        avx2_accum_row<Rows>(codes_lo, codes_hi, splat_dup, k, m, acc, mult, ones32, row);
        avx2_rows_accum_planar<bits, row + 1, Rows, hb>(preg, splat_dup, k, m, acc, mult, ones32);
    }
}

// The AVX2 analogue of the AVX-512 band kernels: two adjacent n-tiles per k-step, each
// accumulated with the production per-tile body, so output is bit-identical to avx2_tiles.
// On the group-2 tile order (tile (kt, nt) at (nt/2, kt, nt%2)) the pair's k-stream is one
// sequential run: no software prefetch needed, and the native layout's row_stride-sized
// k-step (tens of KB, a new page every step) collapses to one page per 8-16 steps. Group 2
// is the widest band that pays: 2 tiles x 2 ymm accumulators plus the tile registers already
// use most of the 16 ymm at m=1 (the AVX-512 group-8 order cannot be banded here at all),
// and a band-4 kernel over a group-4 order was measured anyway -- spill-free, yet slower at
// every rate on Zen 3 and Zen 5: band-2 already runs the kernel at its throughput ceiling,
// and a wider band removes no per-weight work.
//
// The tile dwords are additionally planar-repacked by the loader: native dword w of a tile
// moves to 8 * (w % bits) + w / bits. Under the tc-perm layout a half-row's 8 source dwords
// advance by exactly `bits` per column, i.e. they form one residue class mod bits, and the
// planar order puts that class in a single 8-dword register. Every gather then collapses to
// one vpermd (or nothing) instead of avx2_tiles' O(bits) register walk with blends. That
// removes the rate-proportional ALU wall of the walk (every rate lands at the accumulate
// ceiling) and frees the registers the walk needed -- without planar the band-2 body spills
// at the odd and high rates, which would lock those rates out of the swizzle. Fractional
// rates instead use Q = 2*bits+1 chronological halfword planes (see avx2_load_planar),
// enabled separately and sharing only the band traversal and accumulation. K1's dword
// permutation is the identity, so "planar" is a no-op repack there and the gathers
// degenerate to the walking gather of a single-register tile anyway.
//
// tn0/tn1 are always even: assign_gemvs splits in 8-tile groups (2-tile aligned) and
// tiles_n is a multiple of 8. There is no per-tile edge handling.
template <int bits, int Rows = MAX_M, bool hb = false>
M1_TARGET_AVX2
void avx2_swz2(const MoeCpuMatrix& mat, const PreparedIn& in, float* tout, int m, int tn0, int tn1)
{
    const int rows = Rows == MAX_M ? m : Rows;
    const int tiles_k = mat.k / 16;
    constexpr int packed_size = tile_u16(bits, hb);
    const __m256i mult = _mm256_set1_epi32(static_cast<int32_t>(MUL1_MULT));
    const __m256i ones32 = _mm256_set1_epi32(0x01010101);
    const int32_t* splat_dup = in.splat_dup;
    const size_t step = static_cast<size_t>(2) * packed_size;

    for (int pair = tn0; pair < tn1; pair += 2)
    {
        __m256i accA[Rows][2], accB[Rows][2];
        for (int i = 0; i < rows; ++i)
        {
            accA[i][0] = _mm256_setzero_si256(); accA[i][1] = _mm256_setzero_si256();
            accB[i][0] = _mm256_setzero_si256(); accB[i][1] = _mm256_setzero_si256();
        }
        const uint16_t* pA = mat.trellis
            + static_cast<size_t>(pair >> 1) * tiles_k * 2 * packed_size;
        const uint16_t* pB = pA + packed_size;
        for (int tile_k = 0; tile_k < tiles_k; ++tile_k, pA += step, pB += step)
        {
            const int32_t* dup = splat_dup + tile_k * 16;
            __m256i preg[avx2_planar_regs(bits, hb)];
            avx2_load_planar<bits, hb>(pA, preg);
            avx2_rows_accum_planar<bits, 0, Rows, hb>(preg, dup, mat.k, rows, accA, mult, ones32);
            avx2_load_planar<bits, hb>(pB, preg);
            avx2_rows_accum_planar<bits, 0, Rows, hb>(preg, dup, mat.k, rows, accB, mult, ones32);
        }
        for (int i = 0; i < rows; ++i)
        {
            const float scale = mul1_k_inv() * in.q[i];
            const __m256 corr = _mm256_set1_ps(-510.0f * static_cast<float>(in.sum_x8[i]) * scale);
            float* outA = tout + static_cast<size_t>(i) * mat.n + pair * 16;
            float* outB = outA + 16;
            _mm256_storeu_ps(outA, _mm256_fmadd_ps(_mm256_cvtepi32_ps(accA[i][0]), _mm256_set1_ps(scale), corr));
            _mm256_storeu_ps(outA + 8, _mm256_fmadd_ps(_mm256_cvtepi32_ps(accA[i][1]), _mm256_set1_ps(scale), corr));
            _mm256_storeu_ps(outB, _mm256_fmadd_ps(_mm256_cvtepi32_ps(accB[i][0]), _mm256_set1_ps(scale), corr));
            _mm256_storeu_ps(outB + 8, _mm256_fmadd_ps(_mm256_cvtepi32_ps(accB[i][1]), _mm256_set1_ps(scale), corr));
        }
    }
}

// Paired-row variant of avx2_swz2 on the same band-2 + planar layout, the AVX2 tier's kernel
// whenever the caller prepared the paired activations (PreparedIn::splat_pair). Tile rows 2p and
// 2p+1 share one register, each 8-lane half-row's 16-bit state in the low (row 2p) or high
// (2p+1) half of each dword, and are hashed with 16-bit multiplies. Same integer sums, so the
// outputs match avx2_swz2 bitwise.

struct Avx2PairConsts
{
    __m256i c1, c2, one8;
};

// Bytesum of the mul1 hash of 16 16-bit states, one per i16 lane
M1_TARGET_AVX2
M1_ALWAYS_INLINE __m256i avx2_bytesum16(__m256i st, const Avx2PairConsts& C)
{
    const __m256i lo = _mm256_mullo_epi16(st, C.c1);
    const __m256i hi = _mm256_add_epi16(_mm256_mulhi_epu16(st, C.c1), _mm256_mullo_epi16(st, C.c2));
    return _mm256_add_epi16(_mm256_maddubs_epi16(lo, C.one8), _mm256_maddubs_epi16(hi, C.one8));
}

#if defined(__linux__) && defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
// Nova: optional Zen 2 specialization for NemoChonk's two integer 2-bit projections.
// Two states 16 bits apart share one complete dword. In the tensor-core order
// those are rows r and r+2, with r+2 in the low half. Both column halves use
// the same activation pair.
template <int Rows, int j = 0>
M1_TARGET_AVX2
M1_ALWAYS_INLINE void nova_plane(__m256i prev, __m256i cur, const int32_t* x, int kh,
                                __m256i (&acc)[Rows][2], const Avx2PairConsts& C)
{
    if constexpr (j < 8)
    {
        constexpr int half = j & 1;
        constexpr int r = (j / 2) % 2 + 8 * (j / 4);
        constexpr int shift = row_shift<2, false, r + 2>(half * 8);
        static_assert(row_shift<2, false, r>(half * 8) == shift + 16);
        __m256i st = cur;
        if constexpr (shift)
            st = _mm256_or_si256(_mm256_srli_epi32(cur, shift), _mm256_slli_epi32(prev, 32 - shift));

        // Same mul1 bytesum as avx2_bytesum16. Sum the low two bytes with
        // shift/mask/add to leave a multiply slot free for the dot product.
        const __m256i lo = _mm256_mullo_epi16(st, C.c1);
        const __m256i hi = _mm256_add_epi16(_mm256_mulhi_epu16(st, C.c1), _mm256_mullo_epi16(st, C.c2));
        const __m256i low_sum = _mm256_add_epi16(_mm256_srli_epi16(lo, 8),
                                                 _mm256_and_si256(lo, _mm256_set1_epi16(255)));
        const __m256i w = _mm256_add_epi16(low_sum, _mm256_maddubs_epi16(hi, C.one8));
        #pragma GCC unroll 4
        for (int i = 0; i < Rows; ++i)
        {
            const __m256i xs = _mm256_set1_epi32(x[i * kh + (r / 8) * 4 + (r & 1)]);
            acc[i][half] = _mm256_add_epi32(acc[i][half], _mm256_madd_epi16(w, xs));
        }
        if constexpr (half)
        {
            // Compiler dependencies only. Limit the number of live partial
            // sums across an unrolled pair without a hardware fence.
            for (int i = 0; i < Rows; ++i)
                __asm__("" : "+x"(acc[i][0]), "+x"(acc[i][1]));
        }
        nova_plane<Rows, j + 1>(prev, cur, x, kh, acc, C);
    }
}

template <int Rows, bool Direct>
M1_TARGET_AVX2
M1_NOINLINE void nova_k2(const MoeCpuMatrix& mat, const PreparedIn& in, float* tout, int tn0, int tn1,
                         const KSlice* ks)
{
    const int tiles_k = mat.k / 16, kh = mat.k / 2;
    const int kt0 = ks ? ks->kt0 : 0, kt1 = ks ? ks->kt1 : tiles_k;
    const Avx2PairConsts C {
        _mm256_set1_epi16(static_cast<short>(MUL1_MULT & 0xffff)),
        _mm256_set1_epi16(static_cast<short>(MUL1_MULT >> 16)),
        _mm256_set1_epi8(1)
    };

    // Each group of four signed i16 activations becomes [2, 0, 3, 1].
    // At most 32 KiB, bounded by the dispatch below. Shuffle only our K slice.
    alignas(32) int32_t scratch[Direct ? 1 : Rows * (4096 / 2)];
    const int32_t* pairs = Direct ? in.splat_pair : scratch;
    if constexpr (!Direct)
    {
        const __m256i order = _mm256_broadcastsi128_si256(_mm_setr_epi8(
            4, 5, 0, 1, 6, 7, 2, 3, 12, 13, 8, 9, 14, 15, 10, 11));
        for (int i = 0; i < Rows; ++i)
            for (int k = kt0; k < kt1; ++k)
            {
                const int off = i * kh + k * 8;
                const __m256i src = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in.splat_pair + off));
                _mm256_store_si256(reinterpret_cast<__m256i*>(scratch + off), _mm256_shuffle_epi8(src, order));
            }
    }

    // One 16-column tile at a time within the original interleaved band.
    for (int tn = tn0; tn < tn1; ++tn)
    {
        __m256i acc[Rows][2] = {};
        const uint16_t* base = mat.trellis + (static_cast<size_t>(tn / 2) * tiles_k + kt0) * 64 + (tn % 2) * 32;
        for (int k = kt0; k < kt1; ++k)
        {
            const int32_t* x = pairs + k * 8;
            __m256i ab[2];
            avx2_load_planar<2, false>(base + (k - kt0) * 64, ab);
            const __m256i prev = _mm256_permutevar8x32_epi32(ab[1], _mm256_setr_epi32(7, 0, 1, 2, 3, 4, 5, 6));
            nova_plane<Rows>(prev, ab[0], x, kh, acc, C);
            for (int i = 0; i < Rows; ++i)
                __asm__("" : "+x"(ab[0]), "+x"(ab[1]) : "x"(acc[i][0]), "x"(acc[i][1]));
            nova_plane<Rows>(ab[0], ab[1], x + 2, kh, acc, C);
        }

        for (int i = 0; i < Rows; ++i)
            for (int h = 0; h < 2; ++h)
            {
                if (ks)
                {
                    int32_t* dst = ks->raw + i * 128 + (tn - ks->n_base) * 16 + h * 8;
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst), acc[i][h]);
                }
                else
                {
                    const float scale = mul1_k_inv() * in.q[i];
                    const __m256 corr = _mm256_set1_ps(-510.0f * static_cast<float>(in.sum_x8[i]) * scale);
                    float* dst = tout + static_cast<size_t>(i) * mat.n + tn * 16 + h * 8;
                    _mm256_storeu_ps(dst, _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc[i][h]), _mm256_set1_ps(scale), corr));
                }
            }
    }
}
#endif

// splat_pair: this tile's 8 pairs of the first token row, rows kh apart
template <int bits, int Rows, bool hb = false, int p = 0>
M1_TARGET_AVX2
M1_ALWAYS_INLINE void avx2_pair_rows_accum(const __m256i (&preg)[avx2_planar_regs(bits, hb)],
    const int32_t* splat_pair, int kh, __m256i (&acc)[Rows][2], const Avx2PairConsts& C)
{
    if constexpr (p < 8)
    {
        // Clang's _mm256_blend_epi16 is a macro: the template argument commas would split its
        // arguments, so the halves are named first
        const __m256i lo_even = avx2_half_state_planar<bits, 2 * p, 0, false, hb>(preg);
        const __m256i lo_odd = avx2_half_state_planar<bits, 2 * p + 1, 0, true, hb>(preg);
        const __m256i hi_even = avx2_half_state_planar<bits, 2 * p, 1, false, hb>(preg);
        const __m256i hi_odd = avx2_half_state_planar<bits, 2 * p + 1, 1, true, hb>(preg);
        const __m256i st_lo = _mm256_blend_epi16(lo_even, lo_odd, 0xAA);
        const __m256i st_hi = _mm256_blend_epi16(hi_even, hi_odd, 0xAA);
        const __m256i s_lo = avx2_bytesum16(st_lo, C);
        const __m256i s_hi = avx2_bytesum16(st_hi, C);
        #pragma GCC unroll 4
        for (int i = 0; i < Rows; ++i)
        {
            const __m256i xs = _mm256_set1_epi32(splat_pair[static_cast<size_t>(i) * kh + p]);
            acc[i][0] = _mm256_add_epi32(acc[i][0], _mm256_madd_epi16(s_lo, xs));
            acc[i][1] = _mm256_add_epi32(acc[i][1], _mm256_madd_epi16(s_hi, xs));
        }
        avx2_pair_rows_accum<bits, Rows, hb, p + 1>(preg, splat_pair, kh, acc, C);
    }
}

template <int bits, int Rows, bool hb = false>
M1_TARGET_AVX2
void avx2_swz2_pair(const MoeCpuMatrix& mat, const PreparedIn& in, float* tout, int tn0, int tn1,
                    const KSlice* ks = nullptr)
{
    const int tiles_k = mat.k / 16;
    const int kh = mat.k / 2;
    const int kt0 = ks ? ks->kt0 : 0;
    const int kt1 = ks ? ks->kt1 : tiles_k;
    constexpr int packed_size = tile_u16(bits, hb);
    const Avx2PairConsts C {
        _mm256_set1_epi16(static_cast<short>(MUL1_MULT & 0xffff)),
        _mm256_set1_epi16(static_cast<short>(MUL1_MULT >> 16)),
        _mm256_set1_epi8(1)
    };
    const size_t step = static_cast<size_t>(2) * packed_size;

    for (int pair = tn0; pair < tn1; pair += 2)
    {
        const uint16_t* pA0 = mat.trellis
            + static_cast<size_t>(pair >> 1) * tiles_k * 2 * packed_size
            + static_cast<size_t>(kt0) * step;
        const uint16_t* pB0 = pA0 + packed_size;
        if constexpr (Rows <= 2)
        {
            __m256i accA[Rows][2], accB[Rows][2];
            for (int i = 0; i < Rows; ++i)
            {
                accA[i][0] = _mm256_setzero_si256(); accA[i][1] = _mm256_setzero_si256();
                accB[i][0] = _mm256_setzero_si256(); accB[i][1] = _mm256_setzero_si256();
            }
            const uint16_t* pA = pA0;
            const uint16_t* pB = pB0;
            for (int tile_k = kt0; tile_k < kt1; ++tile_k, pA += step, pB += step)
            {
                const int32_t* px = in.splat_pair + tile_k * 8;
                __m256i preg[avx2_planar_regs(bits, hb)];
                avx2_load_planar<bits, hb>(pA, preg);
                avx2_pair_rows_accum<bits, Rows, hb>(preg, px, kh, accA, C);
                avx2_load_planar<bits, hb>(pB, preg);
                avx2_pair_rows_accum<bits, Rows, hb>(preg, px, kh, accB, C);
            }
            if (ks)
            {
                for (int i = 0; i < Rows; ++i)
                {
                    int32_t* dst = ks->raw + i * 128 + (pair - ks->n_base) * 16;
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + 0), accA[i][0]);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + 8), accA[i][1]);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + 16), accB[i][0]);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + 24), accB[i][1]);
                }
            }
            else
            {
                for (int i = 0; i < Rows; ++i)
                {
                    const float scale = mul1_k_inv() * in.q[i];
                    const __m256 vscale = _mm256_set1_ps(scale);
                    const __m256 corr = _mm256_set1_ps(-510.0f * static_cast<float>(in.sum_x8[i]) * scale);
                    float* outA = tout + static_cast<size_t>(i) * mat.n + pair * 16;
                    float* outB = outA + 16;
                    _mm256_storeu_ps(outA, _mm256_fmadd_ps(_mm256_cvtepi32_ps(accA[i][0]), vscale, corr));
                    _mm256_storeu_ps(outA + 8, _mm256_fmadd_ps(_mm256_cvtepi32_ps(accA[i][1]), vscale, corr));
                    _mm256_storeu_ps(outB, _mm256_fmadd_ps(_mm256_cvtepi32_ps(accB[i][0]), vscale, corr));
                    _mm256_storeu_ps(outB + 8, _mm256_fmadd_ps(_mm256_cvtepi32_ps(accB[i][1]), vscale, corr));
                }
            }
        }
        else
        {
            // Rows >= 3: single-column pass avoids 16-YMM accumulator spilling; second pass hits L1/L2.
            // Split-K partials only ever carry Rows <= 2 (ch.m == 1).
            for (int col = 0; col < 2; ++col)
            {
                __m256i acc[Rows][2];
                for (int i = 0; i < Rows; ++i)
                {
                    acc[i][0] = _mm256_setzero_si256();
                    acc[i][1] = _mm256_setzero_si256();
                }
                const uint16_t* p = col == 0 ? pA0 : pB0;
                for (int tile_k = kt0; tile_k < kt1; ++tile_k, p += step)
                {
                    const int32_t* px = in.splat_pair + tile_k * 8;
                    __m256i preg[avx2_planar_regs(bits, hb)];
                    avx2_load_planar<bits, hb>(p, preg);
                    avx2_pair_rows_accum<bits, Rows, hb>(preg, px, kh, acc, C);
                }
                for (int i = 0; i < Rows; ++i)
                {
                    const float scale = mul1_k_inv() * in.q[i];
                    const __m256 vscale = _mm256_set1_ps(scale);
                    const __m256 corr = _mm256_set1_ps(-510.0f * static_cast<float>(in.sum_x8[i]) * scale);
                    float* out = tout + static_cast<size_t>(i) * mat.n + (pair + col) * 16;
                    _mm256_storeu_ps(out, _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc[i][0]), vscale, corr));
                    _mm256_storeu_ps(out + 8, _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc[i][1]), vscale, corr));
                }
            }
        }
    }
}

// Without splat_pair, use the unpaired kernel for the same packed fractional layout.
template <int bits, int Rows>
void avx2_swz2_half_tiles(const MoeCpuMatrix& mat, const PreparedIn& in, float* tout, int tn0, int tn1)
{
    if (in.splat_pair)
        avx2_swz2_pair<bits, Rows, true>(mat, in, tout, tn0, tn1);
    else
        avx2_swz2<bits, Rows, true>(mat, in, tout, Rows, tn0, tn1);
}

} // namespace

M1_TARGET_AVX2
void finish_partials_avx2(const int32_t* raw, int parts, const PreparedIn& in, float* tout, int n, int n_base)
{
    for (int i = 0; i < in.rows; ++i)
    {
        const float scale = mul1_k_inv() * in.q[i];
        const __m256 vscale = _mm256_set1_ps(scale);
        const __m256 corr = _mm256_set1_ps(-510.0f * static_cast<float>(in.sum_x8[i]) * scale);
        for (int col = 0; col < 128; col += 8)
        {
            __m256i acc = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(raw + i * 128 + col));
            for (int part = 1; part < parts; ++part)
                acc = _mm256_add_epi32(acc, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(raw + part * 256 + i * 128 + col)));
            const __m256 out = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc), vscale, corr);
            _mm256_storeu_ps(tout + static_cast<size_t>(i) * n + n_base * 16 + col, out);
        }
    }
}

void run_tiles_avx2(const MoeCpuMatrix& mat, const PreparedIn& in, float* tout, int m, int tn0, int tn1,
                    const KSlice* ks)
{
    // The shared selectors couple group-2 with planar packing. Fractional planes
    // contain halfwords, not dwords: dispatch them before any integer swz branch.
    if (mat.hb && mat.swz)
    {
        #define AVX2_HB_SWZ2_ROWS(B) \
            switch (m) { \
                case 1: avx2_swz2_half_tiles<B, 1>(mat, in, tout, tn0, tn1); return; \
                case 2: avx2_swz2_half_tiles<B, 2>(mat, in, tout, tn0, tn1); return; \
                case 3: avx2_swz2_half_tiles<B, 3>(mat, in, tout, tn0, tn1); return; \
                default: avx2_swz2_half_tiles<B, 4>(mat, in, tout, tn0, tn1); return; }
        switch (mat.bits)
        {
            case 1: AVX2_HB_SWZ2_ROWS(1)
            case 2: AVX2_HB_SWZ2_ROWS(2)
            default: AVX2_HB_SWZ2_ROWS(3)
        }
        #undef AVX2_HB_SWZ2_ROWS
    }
    if (mat.swz && in.splat_pair)
    {
#if defined(__linux__) && defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
        if (nova_avx2_matrix(mat))
        {
            static const int logged = std::fprintf(stderr, " -- Nova AVX2 2-bit expert kernel active\n");
            (void)logged;
            const bool direct = nova_direct_pairs(mat);
            if (direct)
            {
                static const int announced = std::fprintf(stderr, " -- Nova AVX2 active | direct activation pairs\n");
                (void) announced;
            }
            switch (m)
            {
                case 1: return (direct ? nova_k2<1, true> : nova_k2<1, false>)(mat, in, tout, tn0, tn1, ks);
                case 2: return (direct ? nova_k2<2, true> : nova_k2<2, false>)(mat, in, tout, tn0, tn1, ks);
                case 3: return (direct ? nova_k2<3, true> : nova_k2<3, false>)(mat, in, tout, tn0, tn1, ks);
                case 4: return (direct ? nova_k2<4, true> : nova_k2<4, false>)(mat, in, tout, tn0, tn1, ks);
            }
        }
#endif
        #define AVX2_SWZ2P_ROWS(B) \
            switch (m) { \
                case 1: avx2_swz2_pair<B, 1>(mat, in, tout, tn0, tn1, ks); return; \
                case 2: avx2_swz2_pair<B, 2>(mat, in, tout, tn0, tn1, ks); return; \
                case 3: avx2_swz2_pair<B, 3>(mat, in, tout, tn0, tn1, ks); return; \
                default: avx2_swz2_pair<B, 4>(mat, in, tout, tn0, tn1, ks); return; }
        switch (mat.bits)
        {
            case 1: AVX2_SWZ2P_ROWS(1)
            case 2: AVX2_SWZ2P_ROWS(2)
            case 3: AVX2_SWZ2P_ROWS(3)
            case 4: AVX2_SWZ2P_ROWS(4)
            case 5: AVX2_SWZ2P_ROWS(5)
            case 6: AVX2_SWZ2P_ROWS(6)
            case 7: AVX2_SWZ2P_ROWS(7)
            default: AVX2_SWZ2P_ROWS(8)
        }
        #undef AVX2_SWZ2P_ROWS
    }
    if (mat.swz)
    {
        // Compile-time row count for two and three rows (two tokens, or one token split
        // into a wide pair), which lets the row guards and accumulator extent fold away.
        // Four rows keep the runtime bound, where the fully unrolled accumulators spill.
        // One row: GCC already folds the runtime guards into its best code and loses a
        // little to the constant; Clang needs it (its single-row runtime code keeps the
        // accumulators in memory)
        #if defined(__clang__)
        #define AVX2_SWZ2_ROW1(B) case 1: avx2_swz2<B, 1>(mat, in, tout, m, tn0, tn1); return;
        #else
        #define AVX2_SWZ2_ROW1(B)
        #endif
        #define AVX2_SWZ2_ROWS(B) \
            switch (m) { \
                AVX2_SWZ2_ROW1(B) \
                case 2: avx2_swz2<B, 2>(mat, in, tout, m, tn0, tn1); return; \
                case 3: avx2_swz2<B, 3>(mat, in, tout, m, tn0, tn1); return; \
                default: avx2_swz2<B>(mat, in, tout, m, tn0, tn1); return; }
        switch (mat.bits)
        {
            case 1: AVX2_SWZ2_ROWS(1)
            case 2: AVX2_SWZ2_ROWS(2)
            case 3: AVX2_SWZ2_ROWS(3)
            case 4: AVX2_SWZ2_ROWS(4)
            case 5: AVX2_SWZ2_ROWS(5)
            case 6: AVX2_SWZ2_ROWS(6)
            case 7: AVX2_SWZ2_ROWS(7)
            default: AVX2_SWZ2_ROWS(8)
        }
        #undef AVX2_SWZ2_ROWS
        #undef AVX2_SWZ2_ROW1
    }
    if (mat.hb)
    {
        // Specialize up to three prepared rows (including wide tokens' high/low pairs);
        // four-row passes keep the runtime bound.
        #define AVX2_HB_ROWS(B) \
            switch (m) { \
                case 1: avx2_tiles<B, true, 1>(mat, in, tout, m, tn0, tn1); return; \
                case 2: avx2_tiles<B, true, 2>(mat, in, tout, m, tn0, tn1); return; \
                case 3: avx2_tiles<B, true, 3>(mat, in, tout, m, tn0, tn1); return; \
                default: avx2_tiles<B, true>(mat, in, tout, m, tn0, tn1); return; }
        switch (mat.bits)
        {
            case 1: AVX2_HB_ROWS(1)
            case 2: AVX2_HB_ROWS(2)
            case 3: AVX2_HB_ROWS(3)
        }
        #undef AVX2_HB_ROWS
        return;
    }
    switch (mat.bits)
    {
        case 1: avx2_tiles<1, false>(mat, in, tout, m, tn0, tn1); return;
        case 2: avx2_tiles<2, false>(mat, in, tout, m, tn0, tn1); return;
        case 3: avx2_tiles<3, false>(mat, in, tout, m, tn0, tn1); return;
        case 4: avx2_tiles<4, false>(mat, in, tout, m, tn0, tn1); return;
        case 5: avx2_tiles<5, false>(mat, in, tout, m, tn0, tn1); return;
        case 6: avx2_tiles<6, false>(mat, in, tout, m, tn0, tn1); return;
        case 7: avx2_tiles<7, false>(mat, in, tout, m, tn0, tn1); return;
        default: avx2_tiles<8, false>(mat, in, tout, m, tn0, tn1); return;
    }
}

} // namespace exl3_moe_cpu

#endif
