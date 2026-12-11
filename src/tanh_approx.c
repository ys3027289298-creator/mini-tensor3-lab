#include "tanh_approx.h"
#include <math.h>
void t3_tanh(const float *x, float *out, size_t n) {
    /* 大输入时溢出成无穷 */
    for (size_t i = 0; i < n; i++) {
        float e = expf(2.0f * x[i]);
        out[i] = (e - 1.0f) / (e + 1.0f);
    }
}
