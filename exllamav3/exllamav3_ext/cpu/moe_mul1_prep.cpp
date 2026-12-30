#if (defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || defined(_M_IX86))

#include "moe_mul1_common.h"

#include <cmath>
#include <cstdlib>

namespace exl3_moe_cpu {

// EXL3_MOE_CPU_WIDE=0: plain int8 activations for every row (testing)
const bool g_wide_rows = []{
    const char* e = std::getenv("EXL3_MOE_CPU_WIDE");
    return !(e && e[0] == '0');
}();

// -------------------------------------------------------------------------------------------
//   Transforms
// -------------------------------------------------------------------------------------------

void hadamard_128_scalar(float* v)
{
    #pragma unroll
    for (int width = 1; width < 128; width *= 2)
        #pragma unroll
        for (int base = 0; base < 128; base += 2 * width)
            #pragma unroll
            for (int i = 0; i < width; ++i) {
                const float a = v[base + i];
                const float b = v[base + width + i];
                v[base + i] = a + b;
                v[base + width + i] = a - b;
            }
}

M1_TARGET_AVX2
void hadamard_128_avx2(float* v)
{
    __m256 r[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) r[i] = _mm256_loadu_ps(v + i * 8);

    // width 1: butterfly within adjacent pairs
    #pragma unroll
    for (int i = 0; i < 16; ++i)
    {
        const __m256 t = _mm256_permute_ps(r[i], 0b10110001);
        r[i] = _mm256_blend_ps(_mm256_add_ps(r[i], t), _mm256_sub_ps(t, r[i]), 0b10101010);
    }

    // width 2: butterfly between 64-bit pairs
    #pragma unroll
    for (int i = 0; i < 16; ++i)
    {
        const __m256 t = _mm256_permute_ps(r[i], 0b01001110);
        r[i] = _mm256_blend_ps(_mm256_add_ps(r[i], t), _mm256_sub_ps(t, r[i]), 0b11001100);
    }

    // width 4: butterfly between 128-bit halves
    #pragma unroll
    for (int i = 0; i < 16; ++i)
    {
        const __m256 t = _mm256_permute2f128_ps(r[i], r[i], 0x01);
        r[i] = _mm256_blend_ps(_mm256_add_ps(r[i], t), _mm256_sub_ps(t, r[i]), 0b11110000);
    }

    // widths 8..64: whole-register butterflies
    #pragma unroll
    for (int width = 1; width < 16; width *= 2)
        #pragma unroll
        for (int base = 0; base < 16; base += 2 * width)
            #pragma unroll
            for (int i = 0; i < width; ++i)
            {
                const __m256 a = r[base + i];
                const __m256 b = r[base + width + i];
                r[base + i] = _mm256_add_ps(a, b);
                r[base + width + i] = _mm256_sub_ps(a, b);
            }

    #pragma unroll
    for (int i = 0; i < 16; ++i) _mm256_storeu_ps(v + i * 8, r[i]);
}

namespace {

inline void hadamard_128(float* v)
{
    if (active_tier_desc().uses_avx2_prep) hadamard_128_avx2(v);
    else                                   hadamard_128_scalar(v);
}

M1_TARGET_AVX2
float row_absmax_avx2(const float* dst, int k)
{
    __m256 vmax = _mm256_setzero_ps();
    const __m256 sign = _mm256_set1_ps(-0.0f);
    for (int i = 0; i < k; i += 8)
        vmax = _mm256_max_ps(vmax, _mm256_andnot_ps(sign, _mm256_loadu_ps(dst + i)));
    alignas(32) float mx[8];
    _mm256_store_ps(mx, vmax);
    float amax = 0.0f;
    for (int i = 0; i < 8; ++i) amax = std::max(amax, mx[i]);
    return amax;
}

M1_TARGET_AVX2
inline int32_t hsum_epi32_avx2(__m256i v)
{
    alignas(32) int32_t sm[8];
    _mm256_store_si256(reinterpret_cast<__m256i*>(sm), v);
    return sm[0] + sm[1] + sm[2] + sm[3] + sm[4] + sm[5] + sm[6] + sm[7];
}

// Nova's two expert projections have K = 768 or 4096 and consume only
// splat_pair. Reduce the maximum over independent 32-float blocks.
M1_TARGET_AVX2
M1_ALWAYS_INLINE float nova_absmax(const float* src, int k)
{
    const __m256i mask = _mm256_set1_epi32(0x7fffffff);
    __m256i acc[4] = {};
    for (int i = 0; i < k; i += 32)
    {
        #pragma GCC unroll 4
        for (int j = 0; j < 4; ++j)
        {
            const __m256i bits = _mm256_castps_si256(_mm256_loadu_ps(src + i + j * 8));
            acc[j] = _mm256_max_epi32(acc[j], _mm256_and_si256(bits, mask));
        }
    }
    // Nonnegative finite IEEE-754 values sort in integer order. Keep the
    // original reduction for non-finite and subnormal maxima.
    const __m256i v = _mm256_max_epi32(_mm256_max_epi32(acc[0], acc[1]), _mm256_max_epi32(acc[2], acc[3]));
    __m128i t = _mm_max_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    t = _mm_max_epi32(t, _mm_shuffle_epi32(t, 0x4e));
    t = _mm_max_epi32(t, _mm_shuffle_epi32(t, 0xb1));
    const int bits = _mm_cvtsi128_si32(t);
    if (bits >= 0x7f800000 || (bits && bits < 0x00800000)) return row_absmax_avx2(src, k);
    return _mm_cvtss_f32(_mm_castsi128_ps(t));
}

// Each lane adds at most 256 signed activations with magnitude <= 127.
// The horizontal reduction widens pairs before summing across lanes.
M1_TARGET_AVX2
M1_ALWAYS_INLINE int nova_sum_i16(__m256i v)
{
    return hsum_epi32_avx2(_mm256_madd_epi16(v, _mm256_set1_epi16(1)));
}

template<bool Direct>
M1_TARGET_AVX2
M1_ALWAYS_INLINE void nova_store_pairs(__m256i v, int32_t* dst)
{
    // PACKSSDW interleaves 64-bit groups from the two input vectors.
    if constexpr (Direct)
    {
        const auto order = _mm256_broadcastsi128_si256(_mm_setr_epi8(
            4, 5, 0, 1, 6, 7, 2, 3, 12, 13, 8, 9, 14, 15, 10, 11));
        v = _mm256_shuffle_epi8(v, order);
    }
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst), _mm256_permute4x64_epi64(v, 0xd8));
}

template<bool Direct, bool Wide>
M1_TARGET_AVX2
M1_ALWAYS_INLINE int nova_quantize_pairs(const float* src, int k, float amax, int32_t* pairs,
                                         float* scales, int32_t* sums)
{
    static_assert(WIDE_LEVELS == 127 * 128);
    static_assert(4096 / 16 * 127 <= INT16_MAX);
    constexpr int limit = Wide ? WIDE_LEVELS : 127;
    const float q = amax > 0.0f ? amax * (1.0f / limit) : 1.0f;
    const __m256 rq = _mm256_set1_ps(amax > 0.0f ? static_cast<float>(limit) / amax : 1.0f);
    const __m256i lo = _mm256_set1_epi16(-limit), hi = _mm256_set1_epi16(limit);
    __m256i sum = _mm256_setzero_si256(), extra = _mm256_setzero_si256();
    for (int i = 0; i < k; i += 16)
    {
        const __m256i a = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(src + i), rq));
        const __m256i b = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(src + i + 8), rq));
        // Saturating to i16 before clamping preserves every value in [-limit, limit].
        __m256i v = _mm256_min_epi16(hi, _mm256_max_epi16(lo, _mm256_packs_epi32(a, b)));
        if constexpr (Wide)
        {
            const __m256i high = _mm256_srai_epi16(_mm256_add_epi16(v, _mm256_set1_epi16(64)), 7);
            const __m256i low = _mm256_sub_epi16(v, _mm256_slli_epi16(high, 7));
            nova_store_pairs<Direct>(low, pairs + k / 2 + i / 2);
            extra = _mm256_add_epi16(extra, low);
            v = high;
        }
        else
            extra = _mm256_sub_epi16(extra, _mm256_cmpeq_epi16(v, _mm256_setzero_si256()));
        sum = _mm256_add_epi16(sum, v);
        nova_store_pairs<Direct>(v, pairs + i / 2);
    }
    sums[0] = nova_sum_i16(sum);
    if constexpr (Wide)
    {
        scales[0] = q * 128.0f;
        scales[1] = q;
        sums[1] = nova_sum_i16(extra);
        return 0;
    }
    scales[0] = q;
    return nova_sum_i16(extra);
}

template<bool Direct>
M1_TARGET_AVX2
int nova_prepare_pairs(const float* src, int k, int32_t* pairs, PreparedIn& p, int r, int slot)
{
    const float amax = nova_absmax(src, k);
    const int zeros = nova_quantize_pairs<Direct, false>(src, k, amax, pairs, p.q + slot, p.sum_x8 + slot);
    if (g_wide_rows && amax > 0.0f && zeros * WIDE_ZERO_DIV > k)
    {
        nova_quantize_pairs<Direct, true>(src, k, amax, pairs, p.q + slot, p.sum_x8 + slot);
        p.wide[r] = 1;
        return slot + 2;
    }
    return slot + 1;
}

// The activation layouts of one int8 row (see PreparedIn); splat_pair takes the 8 values as 4 pairs
M1_TARGET_AVX2
M1_ALWAYS_INLINE void store_x8_avx2(__m256i v, int32_t* splat, int32_t* splat_dup, int32_t* splat_pair = nullptr)
{
    if (splat_pair)
    {
        // Per qword (x[2j], x[2j+1]): the odd dword's low 16 bits shifted down next to the even
        // one's, then the even dwords compacted into the low 128 bits
        const __m256i low16 = _mm256_and_si256(v, _mm256_set1_epi32(0xffff));
        const __m256i pairs = _mm256_or_si256(low16, _mm256_srli_epi64(low16, 16));
        const __m256i packed = _mm256_permutevar8x32_epi32(pairs, _mm256_setr_epi32(0, 2, 4, 6, 0, 2, 4, 6));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(splat_pair), _mm256_castsi256_si128(packed));
    }
    if (splat)
    {
        const __m256i b = _mm256_and_si256(v, _mm256_set1_epi32(0xff));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(splat), _mm256_mullo_epi32(b, _mm256_set1_epi32(0x01010101)));
    }
    // x in both 16-bit slots: the low 16 bits of v are already the two's-complement i16
    // activation; replicate into the high slot
    if (splat_dup)
    {
        const __m256i low16 = _mm256_and_si256(v, _mm256_set1_epi32(0xffff));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(splat_dup),
            _mm256_or_si256(low16, _mm256_slli_epi32(low16, 16)));
    }
}

// A row as two int8 rows, k apart in splat / splat_dup: the value in steps of amax / WIDE_LEVELS,
// split into a high part in steps of 128 and the remainder
M1_TARGET_AVX2
void quantize_row_wide_avx2(const float* dst, int32_t* splat, int32_t* splat_dup, int32_t* splat_pair,
    int k, float amax, float* q_out, int32_t* s_out)
{
    const float q = amax * (1.0f / WIDE_LEVELS);
    const __m256 rq = _mm256_set1_ps(static_cast<float>(WIDE_LEVELS) / amax);
    const __m256i lo = _mm256_set1_epi32(-WIDE_LEVELS), hi = _mm256_set1_epi32(WIDE_LEVELS);
    const __m256i half = _mm256_set1_epi32(64);
    __m256i vsum_h = _mm256_setzero_si256(), vsum_l = _mm256_setzero_si256();
    #pragma unroll
    for (int i = 0; i < k; i += 8)
    {
        __m256i v = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(dst + i), rq));
        v = _mm256_min_epi32(hi, _mm256_max_epi32(lo, v));
        const __m256i vh = _mm256_srai_epi32(_mm256_add_epi32(v, half), 7);
        const __m256i vl = _mm256_sub_epi32(v, _mm256_slli_epi32(vh, 7));
        vsum_h = _mm256_add_epi32(vsum_h, vh);
        vsum_l = _mm256_add_epi32(vsum_l, vl);
        store_x8_avx2(vh, splat ? splat + i : nullptr, splat_dup ? splat_dup + i : nullptr,
                      splat_pair ? splat_pair + i / 2 : nullptr);
        store_x8_avx2(vl, splat ? splat + k + i : nullptr, splat_dup ? splat_dup + k + i : nullptr,
                      splat_pair ? splat_pair + k / 2 + i / 2 : nullptr);
    }
    q_out[0] = q * 128.0f;
    q_out[1] = q;
    s_out[0] = hsum_epi32_avx2(vsum_h);
    s_out[1] = hsum_epi32_avx2(vsum_l);
}

// Returns the number of activations that came out zero
M1_TARGET_AVX2
int quantize_row_avx2(const float* dst, int32_t* splat, int32_t* splat_dup, int32_t* splat_pair,
    int k, float amax, float& q_out, int32_t& s_out)
{
    // Explicit scale / reciprocal order: the reassociation GCC emits under -Ofast, spelled
    // out so other builds quantize identically at the rounding boundaries
    const float q = amax > 0.0f ? amax * (1.0f / 127.0f) : 1.0f;
    const __m256 rq = _mm256_set1_ps(amax > 0.0f ? 127.0f / amax : 1.0f);
    const __m256i lo = _mm256_set1_epi32(-127), hi = _mm256_set1_epi32(127);
    __m256i vsum = _mm256_setzero_si256();
    __m256i vzero = _mm256_setzero_si256();
    #pragma unroll
    for (int i = 0; i < k; i += 8)
    {
        __m256i v = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(dst + i), rq));
        v = _mm256_min_epi32(hi, _mm256_max_epi32(lo, v));
        vsum = _mm256_add_epi32(vsum, v);
        vzero = _mm256_sub_epi32(vzero, _mm256_cmpeq_epi32(v, _mm256_setzero_si256()));
        store_x8_avx2(v, splat ? splat + i : nullptr, splat_dup ? splat_dup + i : nullptr,
                      splat_pair ? splat_pair + i / 2 : nullptr);
    }
    s_out = hsum_epi32_avx2(vsum);
    q_out = q;
    return hsum_epi32_avx2(vzero);
}

M1_TARGET_AVX2 M1_NOINLINE
void transform_out_avx2(const MoeCpuMatrix& mat, float* tout, int m)
{
    const __m256 hs = _mm256_set1_ps(HAD_SCALE);
    for (int r = 0; r < m; ++r)
        for (int block = 0; block < mat.n; block += 128)
        {
            float* v = tout + static_cast<size_t>(r) * mat.n + block;
            hadamard_128_avx2(v);
            for (int i = 0; i < 128; i += 8)
            {
                const __m256 s = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(
                    reinterpret_cast<const uint16_t*>(mat.svh) + block + i)));
                __m256 x = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(v + i), hs), s);
                if (mat.bias)
                    x = _mm256_add_ps(x, _mm256_cvtph_ps(_mm_loadu_si128(
                        reinterpret_cast<const __m128i*>(
                            reinterpret_cast<const uint16_t*>(mat.bias) + block + i))));
                _mm256_storeu_ps(v + i, x);
            }
        }
}

} // namespace

M1_TARGET_AVX2 M1_NOINLINE
void prepare_block_avx2(const void* srcv, bool f16, const at::Half* suh, float* dst, int k)
{
    const __m256 hs = _mm256_set1_ps(HAD_SCALE);
    for (int block = 0; block < k; block += 128)
    {
        #pragma unroll
        for (int i = 0; i < 128; i += 8)
        {
            __m256 x;
            if (f16)
                x = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(
                    static_cast<const uint16_t*>(srcv) + block + i)));
            else
                x = _mm256_loadu_ps(static_cast<const float*>(srcv) + block + i);
            const __m256 s = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(
                reinterpret_cast<const uint16_t*>(suh) + block + i)));
            _mm256_storeu_ps(dst + block + i, _mm256_mul_ps(x, s));
        }
        hadamard_128_avx2(dst + block);

        #pragma unroll
        for (int i = 0; i < 128; i += 8)
            _mm256_storeu_ps(dst + block + i,
                             _mm256_mul_ps(_mm256_loadu_ps(dst + block + i), hs));
    }
}

// int8 quantization of token row r (transformed, in dst) into GEMV row `slot`, one scale per
// GEMV row; two rows for a token that goes wide. Returns the next free slot.
int quantize_row(const float* dst, const MoeCpuMatrix& mat, PreparedIn& p, int r, int slot)
{
    const int k = mat.k;
    const bool swz_int = mat.swz && !mat.hb;
    const TierDesc& td = active_tier_desc();
    const bool avx2_swz_int = swz_int && td.uses_avx2_swz_int;
    const bool use_vnni256 = avx2_swz_int && td.uses_vnni256_swz_int;
    const bool need_s32 = td.needs_splat32 || use_vnni256;
    const bool need_dup = !avx2_swz_int && td.needs_splat_dup;
    const bool need_pair = !use_vnni256 && td.needs_splat_pair;
    int32_t* splat = (p.splat32 && need_s32) ? p.splat32 + static_cast<size_t>(slot) * k : nullptr;
    int32_t* splat_dup = (p.splat_dup && need_dup) ? p.splat_dup + static_cast<size_t>(slot) * k : nullptr;
    int32_t* splat_pair = (p.splat_pair && need_pair) ? p.splat_pair + static_cast<size_t>(slot) * (k / 2) : nullptr;
    p.slot[r] = static_cast<uint8_t>(slot);
    p.wide[r] = 0;
    float q;
    int32_t s;
    if (td.uses_avx2_prep)
    {
        // The Nova matrix predicate bounds K to 768 or 4096. Both AVX2
        // schedules use only pairs on these swizzled integer projections.
        if (avx2_swz_int && splat_pair && !splat && !splat_dup && nova_avx2_matrix(mat))
        {
            const auto prepare = nova_direct_pairs(mat) ? nova_prepare_pairs<true> : nova_prepare_pairs<false>;
            return prepare(dst, k, splat_pair, p, r, slot);
        }
        const float amax = row_absmax_avx2(dst, k);
        const int zeros = quantize_row_avx2(dst, splat, splat_dup, splat_pair, k, amax, q, s);
        if (g_wide_rows && amax > 0.0f && zeros * WIDE_ZERO_DIV > k)
        {
            quantize_row_wide_avx2(dst, splat, splat_dup, splat_pair, k, amax, p.q + slot, p.sum_x8 + slot);
            p.wide[r] = 1;
            return slot + 2;
        }
    }
    else
    {
        float amax = 0.0f;
        for (int i = 0; i < k; ++i) amax = std::max(amax, std::fabs(dst[i]));
        q = amax > 0.0f ? amax / 127.0f : 1.0f;
        const float rq = 1.0f / q;
        s = 0;
        if (splat)
        {
            for (int i = 0; i < k; ++i)
            {
                int v = static_cast<int>(std::lround(dst[i] * rq));
                v = std::clamp(v, -127, 127);
                s += v;
                splat[i] = static_cast<int32_t>(static_cast<uint8_t>(static_cast<int8_t>(v))) * 0x01010101;
            }
        }
    }
    p.q[slot] = q;
    p.sum_x8[slot] = s;
    return slot + 1;
}

// src_f16 / src_f32: one of them non-null; rows gathered by token index
void prepare_rows
(
    const MoeCpuMatrix& mat,
    const at::Half* src_f16, const float* src_f32, int src_stride,
    const int* token_idx, int m,
    PreparedIn& p
)
{
    const int k = mat.k;
    int slot = 0;
    for (int r = 0; r < m; ++r)
    {
        float* dst = p.tin + static_cast<size_t>(slot) * k;
        const size_t src_off = static_cast<size_t>(token_idx[r]) * src_stride;
        if (active_tier_desc().uses_avx2_prep)
        {
            prepare_block_avx2(src_f16 ? reinterpret_cast<const void*>(src_f16 + src_off)
                                       : reinterpret_cast<const void*>(src_f32 + src_off),
                               src_f16 != nullptr, mat.suh, dst, k);
        }
        else
        {
            for (int block = 0; block < k; block += 128)
            {
                float vals[128];
                for (int i = 0; i < 128; ++i)
                {
                    const float xv = src_f16 ? half_to_float(src_f16[src_off + block + i])
                                             : src_f32[src_off + block + i];
                    vals[i] = xv * half_to_float(mat.suh[block + i]);
                }
                hadamard_128(vals);
                for (int i = 0; i < 128; ++i)
                    dst[block + i] = vals[i] * HAD_SCALE;
            }
        }

        slot = quantize_row(dst, mat, p, r, slot);
    }
    p.rows = slot;
}

void transform_out(const MoeCpuMatrix& mat, float* tout, int m)
{
    if (active_tier_desc().uses_avx2_prep) { transform_out_avx2(mat, tout, m); return; }

    for (int r = 0; r < m; ++r)
        for (int block = 0; block < mat.n; block += 128)
        {
            float* v = tout + static_cast<size_t>(r) * mat.n + block;
            hadamard_128(v);
            if (mat.bias)
                for (int i = 0; i < 128; ++i)
                    v[i] = v[i] * HAD_SCALE * half_to_float(mat.svh[block + i])
                           + half_to_float(mat.bias[block + i]);
            else
                for (int i = 0; i < 128; ++i)
                    v[i] *= HAD_SCALE * half_to_float(mat.svh[block + i]);
        }
}

} // namespace exl3_moe_cpu

#endif
