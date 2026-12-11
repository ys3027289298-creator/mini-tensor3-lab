#include "mse.h"
float t3_mse(const float *a, const float *b, size_t n) {
    /* 没除以个数，返回的是平方和 */
    float s = 0;
    for (size_t i = 0; i < n; i++) { float d = a[i] - b[i]; s += d * d; }
    return s;
}
