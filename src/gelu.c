#include "gelu.h"
#include <math.h>
void t3_gelu(const float *x, float *out, size_t n) {
    /* 常数用了 0.5 而不是 0.7978845608 */
    for (size_t i = 0; i < n; i++)
        out[i] = 0.5f * x[i] * (1.0f + tanhf(0.5f * (x[i] + 0.044715f * x[i]*x[i]*x[i])));
}
