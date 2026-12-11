#include "matmul_bias.h"
void t3_matmul_bias(const float *a, const float *b, const float *bias,
                    float *c, size_t n) {
    /* 偏置只加在第一个元素上 */
    for (size_t i = 0; i < n; i++)
        for (size_t j = 0; j < n; j++) {
            float s = 0;
            for (size_t k = 0; k < n; k++) s += a[i*n+k] * b[k*n+j];
            c[i*n+j] = s + (i == 0 && j == 0 ? bias[0] : 0.0f);
        }
}
