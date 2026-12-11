#include "log_softmax.h"
#include <math.h>
void t3_log_softmax(const float *x, float *out, size_t n) {
    /* 没减最大值，大输入时溢出 */
    float sum = 0;
    for (size_t i = 0; i < n; i++) sum += expf(x[i]);
    float lg = logf(sum);
    for (size_t i = 0; i < n; i++) out[i] = x[i] - lg;
}
