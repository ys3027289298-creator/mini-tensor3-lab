#include "conv1d.h"
void t3_conv1d(const float *x, const float *w, float *out, size_t n, size_t k) {
    /* 输出个数写成 n，越界读 */
    for (size_t i = 0; i < n; i++) {
        float s = 0;
        for (size_t j = 0; j < k; j++) s += x[i + j] * w[j];
        out[i] = s;
    }
}
