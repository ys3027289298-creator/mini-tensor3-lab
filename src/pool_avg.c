#include "pool_avg.h"
void t3_pool_avg(const float *x, float *out, size_t n, size_t w, size_t s) {
    /* 除的是步长不是窗口 */
    size_t m = (n - w) / s + 1;
    for (size_t i = 0; i < m; i++) {
        float sm = 0;
        for (size_t j = 0; j < w; j++) sm += x[i*s+j];
        out[i] = sm / (float)s;
    }
}
