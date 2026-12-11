#include "batch_norm.h"
#include <math.h>
void t3_batch_norm(const float *x, float *out, size_t n, size_t c) {
    /* 每列减的是全局均值 */
    float gm = 0;
    for (size_t i = 0; i < n * c; i++) gm += x[i];
    gm /= (float)(n * c);
    for (size_t i = 0; i < n; i++)
        for (size_t j = 0; j < c; j++) out[i*c+j] = x[i*c+j] - gm;
}
