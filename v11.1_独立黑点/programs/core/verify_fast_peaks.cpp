#include <cstddef>
#include <cstdint>
#include <cstring>

// 阈值由原 NumPy 表达式计算。每个可能极值仍检查全部空间邻居与前后两层。
// 输入由八位原始灰度和高斯差生成，三个平面均为有限浮点数。
static inline bool peak(const float* curr, const float* prev, const float* next,
                        std::ptrdiff_t i, std::ptrdiff_t width) {
    const float x = curr[i];
    if (!(x > prev[i] && x >= next[i])) return false;
    const std::ptrdiff_t offsets[8] = {-1,1,-width,width,-width-1,-width+1,width-1,width+1};
    for (auto j : offsets)
        if (!(x >= curr[i+j])) return false;
    for (auto j : offsets)
        if (!(x > prev[i+j] && x >= next[i+j])) return false;
    return true;
}

// 布尔掩码中连续八个值均为假时可直接跳过，边界像元从不参与输出。
// 逐行从左到右写回，返回次序与原先的 np.where 相同。
extern "C" std::ptrdiff_t enumerate_peaks(const float* curr, const float* prev,
        const float* next, const std::uint8_t* mask,
        std::ptrdiff_t height, std::ptrdiff_t width, std::ptrdiff_t* output,
        std::ptrdiff_t capacity) {
    if (!curr || !prev || !next || !mask || height<=0 || width<=0 || capacity<0) return -1;
    std::ptrdiff_t count = 0;
    for (std::ptrdiff_t r=1; r+1<height; ++r) {
        auto i = r*width+1;
        const auto end = (r+1)*width-1;
        while (i<end) {
            if (i+8<=end) {
                std::uint64_t flags;
                std::memcpy(&flags, mask+i, sizeof flags);
                if (flags==0) {
                    i+=8;
                    continue;
                }
            }
            if (mask[i] && peak(curr,prev,next,i,width)) {
                if (count>=capacity || !output) return -2;
                output[count++] = i;
            }
            ++i;
        }
    }
    return count;
}
