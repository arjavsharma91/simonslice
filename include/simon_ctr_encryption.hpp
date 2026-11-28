// this uses hackers delight chapter 7 bit matrix transposition

#ifndef SIMON_CTR_ENCRYPTION_HPP
#define SIMON_CTR_ENCRYPTION_HPP

#include <immintrin.h>
#include <cstdint>
#include <cstddef>
#include <cstring>
#include <type_traits>
#include <utility>

#define rotr8(x) (_mm256_shuffle_epi8(x, _mm256_set_epi32(0x0c0f0e0d,0x080b0a09,0x04070605,0x00030201,0x0c0f0e0d,0x080b0a09,0x04070605,0x00030201)))
#define rotl8(x) (_mm256_shuffle_epi8(x, _mm256_set_epi32(0x0e0d0c0f,0x0a09080b,0x06050407,0x02010003,0x0e0d0c0f,0x0a09080b,0x06050407,0x02010003)))

#if !defined(__AVX2__)
#error "SIMON Bitsliced Engine requires AVX2 support. Compile with flags: -O3 -mavx2"
#endif

namespace simon {

namespace detail {

inline constexpr uint8_t v_flags[40] = {
    1, 1, 0, 1, 1, 0, 1, 1, 1, 0, 1, 0, 1, 1, 0, 0,
    0, 1, 1, 0, 0, 1, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0,
    0, 1, 0, 0, 1, 0, 0, 0
};

template <int Start, int End, int Step = 1, typename Fn>
constexpr void unroll_range(Fn&& fn) noexcept {
    if constexpr (Start < End) {
        fn(std::integral_constant<int, Start>{});
        unroll_range<Start + Step, End, Step>(std::forward<Fn>(fn));
    }
}

} // namespace detail

struct alignas(32) Simon64128Engine {
    __m256i round_keys[44][8];

    private:

        static inline void transpose_from_linear(__m256i m[]) noexcept {
            const __m256i maskfour = _mm256_set1_epi32(0x0f0f0f0f);
            __m256i q[4];

            // Step one

            q[0] = _mm256_and_si256(_mm256_xor_si256(_mm256_srli_epi32(m[0], 4), m[4]), maskfour);
            m[4] = _mm256_xor_si256(m[4], q[0]);
            q[0] = _mm256_slli_epi32(q[0], 4);
            m[0] = _mm256_xor_si256(m[0], q[0]);

            q[1] = _mm256_and_si256(_mm256_xor_si256(_mm256_srli_epi32(m[1], 4), m[5]), maskfour);
            m[5] = _mm256_xor_si256(m[5], q[1]);
            q[1] = _mm256_slli_epi32(q[1], 4);
            m[1] = _mm256_xor_si256(m[1], q[1]);

            q[2] = _mm256_and_si256(_mm256_xor_si256(_mm256_srli_epi32(m[2], 4), m[6]), maskfour);
            m[6] = _mm256_xor_si256(m[6], q[2]);
            q[2] = _mm256_slli_epi32(q[2], 4);
            m[2] = _mm256_xor_si256(m[2], q[2]);

            q[3] = _mm256_and_si256(_mm256_xor_si256(_mm256_srli_epi32(m[3], 4), m[7]), maskfour);
            m[7] = _mm256_xor_si256(m[7], q[3]);
            q[3] = _mm256_slli_epi32(q[3], 4);
            m[3] = _mm256_xor_si256(m[3], q[3]);

            // Step two
            const __m256i masktwo = _mm256_set1_epi32(0x33333333);
    
            q[0] = _mm256_and_si256(_mm256_xor_si256(_mm256_srli_epi32(m[0], 2), m[2]), masktwo);
            m[2] = _mm256_xor_si256(m[2], q[0]);
            q[0] = _mm256_slli_epi32(q[0], 2);
            m[0] = _mm256_xor_si256(m[0], q[0]);

            q[1] = _mm256_and_si256(_mm256_xor_si256(_mm256_srli_epi32(m[1], 2), m[3]), masktwo);
            m[3] = _mm256_xor_si256(m[3], q[1]);
            q[1] = _mm256_slli_epi32(q[1], 2);
            m[1] = _mm256_xor_si256(m[1], q[1]);

            q[2] = _mm256_and_si256(_mm256_xor_si256(_mm256_srli_epi32(m[4], 2), m[6]), masktwo);
            m[6] = _mm256_xor_si256(m[6], q[2]);
            q[2] = _mm256_slli_epi32(q[2], 2);
            m[4] = _mm256_xor_si256(m[4], q[2]);

            q[3] = _mm256_and_si256(_mm256_xor_si256(_mm256_srli_epi32(m[5], 2), m[7]), masktwo);
            m[7] = _mm256_xor_si256(m[7], q[3]);
            q[3] = _mm256_slli_epi32(q[3], 2);
            m[5] = _mm256_xor_si256(m[5], q[3]);

            // Step three
            const __m256i maskone = _mm256_set1_epi32(0x55555555);
    
            q[0] = _mm256_and_si256(_mm256_xor_si256(_mm256_srli_epi32(m[0], 1), m[1]), maskone);
            m[1] = _mm256_xor_si256(m[1], q[0]);
            q[0] = _mm256_slli_epi32(q[0], 1);
            m[0] = _mm256_xor_si256(q[0], m[0]);

            q[1] = _mm256_and_si256(_mm256_xor_si256(_mm256_srli_epi32(m[2], 1), m[3]), maskone);
            m[3] = _mm256_xor_si256(m[3], q[1]);
            q[1] = _mm256_slli_epi32(q[1], 1);
            m[2] = _mm256_xor_si256(m[2], q[1]);

            q[2] = _mm256_and_si256(_mm256_xor_si256(_mm256_srli_epi32(m[4], 1), m[5]), maskone);
            m[5] = _mm256_xor_si256(q[2], m[5]);
            q[2] = _mm256_slli_epi32(q[2], 1);
            m[4] = _mm256_xor_si256(m[4], q[2]);

            q[3] = _mm256_and_si256(_mm256_xor_si256(_mm256_srli_epi32(m[6], 1), m[7]), maskone);
            m[7] = _mm256_xor_si256(q[3], m[7]);
            q[3] = _mm256_slli_epi32(q[3], 1);
            m[6] = _mm256_xor_si256(m[6], q[3]);
        }

        inline void roundkey(__m256i rk[44][8], int r, __m256i v, __m256i c, __m256i d) noexcept {
            rk[r][7] = _mm256_xor_si256(_mm256_xor_si256(_mm256_xor_si256(_mm256_xor_si256(_mm256_xor_si256(rotr8(rk[r-3][0]), rotr8(rk[r-1][3])), rotr8(rk[r-1][2])), rk[r-4][7]), rk[r-3][7]), d);
            rk[r][6] = _mm256_xor_si256(_mm256_xor_si256(_mm256_xor_si256(_mm256_xor_si256(_mm256_xor_si256(rotr8(rk[r-1][1]), rotr8(rk[r-1][2])), rk[r-4][6]), rk[r-3][6]), rk[r-3][7]), d);
            rk[r][5] = _mm256_xor_si256(_mm256_xor_si256(_mm256_xor_si256(_mm256_xor_si256(_mm256_xor_si256(rotr8(rk[r-1][0]), rotr8(rk[r-1][1])), rk[r-4][5]), rk[r-3][5]), rk[r-3][6]), d);
            rk[r][4] = _mm256_xor_si256(_mm256_xor_si256(_mm256_xor_si256(_mm256_xor_si256(_mm256_xor_si256(rk[r-4][4], rotr8(rk[r-1][0])), rk[r-1][7]), rk[r-3][4]), rk[r-3][5]), d);
            rk[r][3] = _mm256_xor_si256(_mm256_xor_si256(_mm256_xor_si256(_mm256_xor_si256(_mm256_xor_si256(rk[r-4][3], rk[r-1][6]), rk[r-3][3]), rk[r-1][7]), rk[r-3][4]), d);
            rk[r][2] = _mm256_xor_si256(_mm256_xor_si256(_mm256_xor_si256(_mm256_xor_si256(_mm256_xor_si256(rk[r-4][2], rk[r-1][5]), rk[r-3][2]), rk[r-1][6]), rk[r-3][3]), d);
            rk[r][1] = _mm256_xor_si256(_mm256_xor_si256(_mm256_xor_si256(_mm256_xor_si256(_mm256_xor_si256(rk[r-4][1], rk[r-1][4]), rk[r-3][1]), rk[r-1][5]), rk[r-3][2]), c);
            rk[r][0] = _mm256_xor_si256(_mm256_xor_si256(_mm256_xor_si256(_mm256_xor_si256(_mm256_xor_si256(rk[r-4][0], rk[r-1][3]), rk[r-3][0]), rk[r-1][4]), rk[r-3][1]), v);
        }

        inline void expandkey(__m256i rk[44][8], const uint32_t f[4]) noexcept {
            detail::unroll_range<0, 4>([&](auto i_idx) noexcept {
                constexpr int i = i_idx.value;
                const __m256i broadcast = _mm256_set1_epi32(f[i]);
                detail::unroll_range<0, 8>([&](auto j_idx) noexcept {
                    constexpr int j = j_idx.value;
                    rk[i][j] = broadcast;
                });
                transpose_from_linear(rk[i]);
            });

            static const uint8_t v_flags[40] = {
                1, 1, 0, 1, 1, 0, 1, 1, 1, 0, 1, 0, 1, 1, 0, 0,
                0, 1, 1, 0, 0, 1, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0,
                0, 1, 0, 0, 1, 0, 0, 0
            };

            const __m256i c = _mm256_set1_epi32(0xFFFFFF00);
            const __m256i d = _mm256_set1_epi32(0xFFFFFFFF);

            detail::unroll_range<4, 44>([&](auto idx) noexcept {
                constexpr int i = idx.value;
                __m256i V = v_flags[i - 4] ? d : c;
                roundkey(rk, i, V, c, d);
            });
        }

    public:

        explicit Simon64128Engine(const uint32_t master_key[4]) noexcept {
            expandkey(round_keys, master_key);
        }

        inline void core_encryption(__m256i a[8], __m256i b[8], const __m256i rk[44][8]) const noexcept {
            detail::unroll_range<0, 44, 2>([&](auto idx) noexcept {
                constexpr int i = idx.value;
                b[0] = _mm256_xor_si256(_mm256_xor_si256(rotl8(_mm256_xor_si256(_mm256_and_si256(a[0], a[7]), a[6])), rk[i][0]), b[0]);
                b[1] = _mm256_xor_si256(_mm256_xor_si256(_mm256_xor_si256(_mm256_and_si256(a[0], rotl8(a[1])), rk[i][1]), rotl8(a[7])), b[1]);

                detail::unroll_range<2, 8>([&](auto j_idx) noexcept {
                    constexpr int j = j_idx.value;
                    b[j] = _mm256_xor_si256(_mm256_xor_si256(_mm256_xor_si256(_mm256_and_si256(a[j-1], rotl8(a[j])), rk[i][j]), a[j-2]), b[j]);
                });

                detail::unroll_range<2, 8>([&](auto j_idx) noexcept {
                    constexpr int j = j_idx.value;
                    a[j] = _mm256_xor_si256(_mm256_xor_si256(_mm256_xor_si256(_mm256_and_si256(b[j-1], rotl8(b[j])), rk[i+1][j]), b[j-2]), a[j]);
                });

                a[0] = _mm256_xor_si256(_mm256_xor_si256(rotl8(_mm256_xor_si256(_mm256_and_si256(b[0], b[7]), b[6])), rk[i+1][0]), a[0]);
                a[1] = _mm256_xor_si256(_mm256_xor_si256(_mm256_xor_si256(_mm256_and_si256(b[0], rotl8(b[1])), rk[i+1][1]), rotl8(b[7])), a[1]);
            });
        }

        inline void encrypt_ctr(uint32_t once[2], uint8_t* out, const uint8_t* in = nullptr) const noexcept {
            __m256i a[8], b[8];
            __m256i vec_eight = _mm256_set1_epi32(8);

            __m256i once_upper = _mm256_set1_epi32(once[1]);
            detail::unroll_range<0, 8>([&](auto idx) noexcept {
                constexpr int i = idx.value;
                a[i] = once_upper;
            });

            b[0] = _mm256_set_epi32(once[0] + 7, once[0] + 6, once[0] + 5, once[0] + 4, once[0] + 3, once[0] + 2, once[0] + 1, once[0]);

            detail::unroll_range<1, 8>([&](auto idx) noexcept {
                constexpr int i = idx.value;
                b[i] = _mm256_add_epi32(b[i-1], vec_eight);
            });

            transpose_from_linear(a);
            transpose_from_linear(b);
            core_encryption(a, b, round_keys);
            transpose_from_linear(a);
            transpose_from_linear(b);

            once[0] += 64;

            alignas(32) uint32_t x_buf[8][8];
            alignas(32) uint32_t y_buf[8][8];
            detail::unroll_range<0, 8>([&](auto idx) noexcept {
                constexpr int i = idx.value;
                _mm256_store_si256(reinterpret_cast<__m256i*>(x_buf[i]), a[i]);
                _mm256_store_si256(reinterpret_cast<__m256i*>(y_buf[i]), b[i]);
            });

            detail::unroll_range<0, 8>([&](auto i_idx) noexcept {
                constexpr int i = i_idx.value;
                uint8_t* dst = out + (i * 64);
                const uint8_t* src = in ? (in + (i * 64)) : nullptr;

                alignas(32) uint32_t block_words[16];
                detail::unroll_range<0, 8>([&](auto j_idx) noexcept {
                    constexpr int j = j_idx.value;
                    block_words[2 * j] = y_buf[i][j];
                    block_words[2 * j + 1] = x_buf[i][j];
                });

                detail::unroll_range<0, 16>([&](auto j_idx) noexcept {
                    constexpr int j = j_idx.value;
                    uint32_t keystream_word = block_words[j];
                    if (src) {
                        uint32_t src_word = 0;
                        std::memcpy(&src_word, src + j * sizeof(uint32_t), sizeof(src_word));
                        uint32_t out_word = src_word ^ keystream_word;
                        std::memcpy(dst + j * sizeof(uint32_t), &out_word, sizeof(out_word));
                    } else {
                        std::memcpy(dst + j * sizeof(uint32_t), &keystream_word, sizeof(keystream_word));
                    }
                });
            });
        }

        void encrypt(const uint8_t* input, uint8_t* output, size_t length, uint64_t initial_counter, uint32_t session_id) const noexcept {
            //again all the branching here should be fine because its about the size not the encryption
            if (length == 0) return;

            uint32_t once[2];
            once[0] = static_cast<uint32_t>(initial_counter);
            once[1] = session_id;

            size_t offset = 0;

            while (length - offset >= 512) {
                encrypt_ctr(once, output + offset, input ? (input + offset) : nullptr);
                offset += 512;
            }

            size_t remaining = length - offset;

            if (remaining > 0) {
                alignas(32) uint8_t tailgate[512];
                encrypt_ctr(once, tailgate, nullptr);

                const uint8_t* src_tail = input ? (input + offset) : nullptr;

                uint8_t* dst_tail = output + offset;

                if (src_tail) {
                    for (size_t i = 0; i < remaining; ++i) {
                        dst_tail[i] = src_tail[i] ^ tailgate[i];
                    }
                } else {
                    for (size_t i = 0; i < remaining; ++i) {
                        dst_tail[i] = tailgate[i];
                    }
                }
            }
        }       
};

} // namespace simon

#endif //SIMON_CTR_ENCRYPTION_HPP
