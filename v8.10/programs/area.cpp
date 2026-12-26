#include <immintrin.h>
#include <cstdint>

// 输入为自底向上的无压缩灰度图。每个输出像素覆盖一个互不重叠的 4×4 区域。
// 和不超过 4080，先用 16 位整数累计四行，再合并相邻的两组，四舍六入五成双。
extern "C" void quarter(const std::uint8_t* src, std::uint8_t* dst) {
    constexpr int width = 4096, height = 3000;
    const auto ones8 = _mm256_set1_epi8(1);
    const auto ones16 = _mm256_set1_epi16(1);
    const auto ones32 = _mm256_set1_epi32(1);
    const auto seven = _mm256_set1_epi32(7);
    for (int y=0; y<height; y+=4) {
        auto row = dst + (height/4 - 1 - y/4)*(width/4);
        for(int x=0; x<width; x+=32) {
            auto partial = _mm256_setzero_si256();
            for(int dy=0;dy<4;++dy) {
                auto pixels = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + (y+dy)*width + x));
                partial = _mm256_add_epi16(partial,_mm256_maddubs_epi16(pixels,ones8));
            }
            const auto total = _mm256_madd_epi16(partial,ones16);
            const auto parity = _mm256_and_si256(_mm256_srli_epi32(total,4),ones32);
            const auto value = _mm256_srli_epi32(_mm256_add_epi32(total,_mm256_add_epi32(seven,parity)),4);
            const auto words = _mm_packs_epi32(_mm256_castsi256_si128(value),_mm256_extracti128_si256(value,1));
            _mm_storel_epi64(reinterpret_cast<__m128i*>(row+x/4),_mm_packus_epi16(words,words));
        }
    }
}
