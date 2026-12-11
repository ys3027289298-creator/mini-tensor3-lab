#include "sigmoid.h"
#include <math.h>
void t3_sigmoid(const float *x, float *out, size_t n) {
    /* 少了一个负号，指数朝正方向涨 */
    for (size_t i = 0; i < n; i++) out[i] = 1.0f / (1.0f + expf(x[i]));
}
