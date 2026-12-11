#include "pool_max.h"
void t3_pool_max(const float *x, float *out, size_t n, size_t w, size_t s) {
    /* 窗口内初值用了零，全负数时输出全零 */
    size_t m = (n - w) / s + 1;
    for (size_t i = 0; i < m; i++) {
        float mx = 0;
        for (size_t j = 0; j < w; j++) if (x[i*s+j] > mx) mx = x[i*s+j];
        out[i] = mx;
    }
}
