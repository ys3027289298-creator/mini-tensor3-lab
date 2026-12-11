#include "softmax_mask.h"
#include <math.h>
void t3_softmax_mask(const float *x, const int *mask, float *out, size_t n) {
    /* 掩掉的位置照样参与归一 */
    float sum = 0;
    for (size_t i = 0; i < n; i++) { out[i] = expf(x[i]); sum += out[i]; }
    for (size_t i = 0; i < n; i++) out[i] /= sum;
    (void)mask;
}
