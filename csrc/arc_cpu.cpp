// ARC-SQ v5 fused CPU GEMV for H4 (4D hyperspherical) codes.
//
// Build variants (see scripts/build_cpu_kernels.sh):
//   scalar : g++ -O3 -fopenmp -shared -fPIC
//   avx2   : g++ -O3 -fopenmp -shared -fPIC -mavx2 -mfma -DARC_CPU_AVX2
//   avx512 : g++ -O3 -fopenmp -shared -fPIC -mavx512f -mavx512vl -mavx512dq -mavx2 -mfma -DARC_CPU_AVX2
//
// The AVX2 path decodes 8 four-dimensional vectors at a time with
// _mm256_i32gather_ps on the tiny cos/sin tables. No fp16 weight matrix is
// materialised: codes are decoded in registers and accumulated in fp32.
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <omp.h>

#ifdef ARC_CPU_AVX2
#include <immintrin.h>
#endif

static inline void unpack_mode(int code_bits, int &bt1, int &bt2, int &bp, int &br) {
    if (code_bits == 16) { bt1 = 4; bt2 = 4; bp = 4; br = 4; }
    else if (code_bits == 19) { bt1 = 5; bt2 = 5; bp = 4; br = 5; }
    else if (code_bits == 20) { bt1 = 5; bt2 = 5; bp = 5; br = 5; }
    else { bt1 = 4; bt2 = 4; bp = 4; br = 4; }
}

static inline uint32_t load_code(const uint16_t *stream, const uint8_t *hi, int64_t j, int hbits) {
    uint32_t code = (uint32_t)stream[j] & 0xFFFFu;
    if (hbits == 3) {
        int64_t bit = j * 3;
        int64_t byte = bit >> 3;
        uint32_t sh = (uint32_t)(bit & 7);
        uint32_t u = (uint32_t)hi[byte] | ((uint32_t)hi[byte + 1] << 8);
        code |= (((u >> sh) & 7u) << 16);
    } else if (hbits == 4) {
        int64_t byte = j >> 1;
        uint32_t sh = (uint32_t)((j & 1) * 4);
        code |= ((((uint32_t)hi[byte] >> sh) & 0xFu) << 16);
    }
    return code;
}

extern "C" {

int arc_cpu_isa() {
#ifdef ARC_CPU_AVX2
    return 1;
#else
    return 0;
#endif
}

// out[out_dim] = W[out_dim, in_dim] @ x[in_dim] for H4 codes (out_dim % 4 == 0)
void arc_h4_gemv(const uint16_t *stream, const uint8_t *hi, const float *rmax,
                 const float *t1c, const float *t1s, const float *t2c, const float *t2s,
                 const float *pc, const float *ps, const float *x, float *out,
                 int out_dim, int in_dim, int code_bits) {
    int bt1, bt2, bp, br;
    unpack_mode(code_bits, bt1, bt2, bp, br);
    const int hbits = code_bits > 16 ? code_bits - 16 : 0;
    const int n1 = 1 << bt1, n2 = 1 << bt2, npb = 1 << bp, nr = 1 << br;
    const float inv_r = 1.0f / (float)(nr - 1);
    const int o4 = out_dim / 4;
    const int sh_t2 = bt1, sh_p = bt1 + bt2, sh_r = bt1 + bt2 + bp;

#ifdef ARC_CPU_AVX2
    const int BLK = 256;
    const int nblk = (o4 + BLK - 1) / BLK;
    #pragma omp parallel for schedule(static)
    for (int b = 0; b < nblk; ++b) {
        int v0 = b * BLK;
        int vn = std::min(BLK, o4 - v0);
        std::vector<float> acc(4 * vn, 0.0f);
        int v = 0;
        const __m256i mask7 = _mm256_set1_epi32(7);
        const __m256i mask3 = _mm256_set1_epi32(3);
        const __m256i mask1 = _mm256_set1_epi32(1);
        for (; v + 8 <= vn; v += 8) {
            int64_t j = (int64_t)v0 + v;
            __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
            __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
            for (int i = 0; i < in_dim; ++i, j += o4) {
                __m256i code = _mm256_setr_epi32(
                    (int)load_code(stream, hi, j + 0, hbits),
                    (int)load_code(stream, hi, j + 1, hbits),
                    (int)load_code(stream, hi, j + 2, hbits),
                    (int)load_code(stream, hi, j + 3, hbits),
                    (int)load_code(stream, hi, j + 4, hbits),
                    (int)load_code(stream, hi, j + 5, hbits),
                    (int)load_code(stream, hi, j + 6, hbits),
                    (int)load_code(stream, hi, j + 7, hbits));
                __m256i t1i = _mm256_and_si256(code, _mm256_set1_epi32(n1 - 1));
                __m256i t2i = _mm256_and_si256(_mm256_srli_epi32(code, sh_t2), _mm256_set1_epi32(n2 - 1));
                __m256i pi = _mm256_and_si256(_mm256_srli_epi32(code, sh_p), _mm256_set1_epi32(npb - 1));
                __m256i ri = _mm256_and_si256(_mm256_srli_epi32(code, sh_r), _mm256_set1_epi32(nr - 1));
                // rmax per group of 32 vectors (all 8 lanes share group when aligned; gather anyway)
                __m256 rm = _mm256_i32gather_ps(rmax, _mm256_set1_epi32((int)(j >> 5)), 4);
                __m256 R = _mm256_mul_ps(_mm256_cvtepi32_ps(ri), _mm256_set1_ps(inv_r));
                R = _mm256_mul_ps(R, rm);
                __m256 aa = _mm256_mul_ps(R, _mm256_i32gather_ps(pc, pi, 4));
                __m256 bb = _mm256_mul_ps(R, _mm256_i32gather_ps(ps, pi, 4));
                __m256 xv = _mm256_set1_ps(x[i]);
                a0 = _mm256_fmadd_ps(_mm256_mul_ps(aa, _mm256_i32gather_ps(t1c, t1i, 4)), xv, a0);
                a1 = _mm256_fmadd_ps(_mm256_mul_ps(aa, _mm256_i32gather_ps(t1s, t1i, 4)), xv, a1);
                a2 = _mm256_fmadd_ps(_mm256_mul_ps(bb, _mm256_i32gather_ps(t2c, t2i, 4)), xv, a2);
                a3 = _mm256_fmadd_ps(_mm256_mul_ps(bb, _mm256_i32gather_ps(t2s, t2i, 4)), xv, a3);
            }
            float tmp[8];
            _mm256_storeu_ps(tmp, a0); for (int k = 0; k < 8; ++k) acc[4 * (v + k) + 0] = tmp[k];
            _mm256_storeu_ps(tmp, a1); for (int k = 0; k < 8; ++k) acc[4 * (v + k) + 1] = tmp[k];
            _mm256_storeu_ps(tmp, a2); for (int k = 0; k < 8; ++k) acc[4 * (v + k) + 2] = tmp[k];
            _mm256_storeu_ps(tmp, a3); for (int k = 0; k < 8; ++k) acc[4 * (v + k) + 3] = tmp[k];
        }
        for (; v < vn; ++v) {
            int64_t j = (int64_t)v0 + v;
            float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
            for (int i = 0; i < in_dim; ++i, j += o4) {
                uint32_t code = load_code(stream, hi, j, hbits);
                int t1i = code & (n1 - 1);
                int t2i = (code >> sh_t2) & (n2 - 1);
                int pi = (code >> sh_p) & (npb - 1);
                int ri = (code >> sh_r) & (nr - 1);
                float R = (float)ri * inv_r * rmax[j >> 5];
                float aa = R * pc[pi], bb = R * ps[pi], xv = x[i];
                a0 += aa * t1c[t1i] * xv;
                a1 += aa * t1s[t1i] * xv;
                a2 += bb * t2c[t2i] * xv;
                a3 += bb * t2s[t2i] * xv;
            }
            acc[4 * v + 0] = a0; acc[4 * v + 1] = a1;
            acc[4 * v + 2] = a2; acc[4 * v + 3] = a3;
        }
        for (int k = 0; k < 4 * vn; ++k) out[4 * v0 + k] = acc[k];
    }
#else
    const int BLK = 256;
    const int nblk = (o4 + BLK - 1) / BLK;
    #pragma omp parallel for schedule(static)
    for (int b = 0; b < nblk; ++b) {
        int v0 = b * BLK;
        int vn = std::min(BLK, o4 - v0);
        std::vector<float> acc(4 * vn, 0.0f);
        for (int v = 0; v < vn; ++v) {
            int64_t j = (int64_t)(v0 + v);
            float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
            for (int i = 0; i < in_dim; ++i, j += o4) {
                uint32_t code = load_code(stream, hi, j, hbits);
                int t1i = code & (n1 - 1);
                int t2i = (code >> sh_t2) & (n2 - 1);
                int pi = (code >> sh_p) & (npb - 1);
                int ri = (code >> sh_r) & (nr - 1);
                float R = (float)ri * inv_r * rmax[j >> 5];
                float aa = R * pc[pi], bb = R * ps[pi], xv = x[i];
                a0 += aa * t1c[t1i] * xv;
                a1 += aa * t1s[t1i] * xv;
                a2 += bb * t2c[t2i] * xv;
                a3 += bb * t2s[t2i] * xv;
            }
            acc[4 * v + 0] = a0; acc[4 * v + 1] = a1;
            acc[4 * v + 2] = a2; acc[4 * v + 3] = a3;
        }
        for (int k = 0; k < 4 * vn; ++k) out[4 * v0 + k] = acc[k];
    }
#endif
}
}  // extern "C"
