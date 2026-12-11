#include "matmul_2x2.h"
void t3_matmul(const float *a, const float *b, float *c, size_t n) {
    /* 累加时没清零，用的是上一次的 c */
    for (size_t i = 0; i < n; i++)
        for (size_t j = 0; j < n; j++) {
            float s = c[i*n+j];
            for (size_t k = 0; k < n; k++) s += a[i*n+k] * b[k*n+j];
            c[i*n+j] = s;
        }
}
