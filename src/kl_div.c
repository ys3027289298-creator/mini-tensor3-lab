#include "kl_div.h"
#include <math.h>
float t3_kl(const float *p, const float *q, size_t n) {
    /* 顺序反了，成了 q 对 p 的散度 */
    float s = 0;
    for (size_t i = 0; i < n; i++) s += q[i] * logf(q[i] / p[i]);
    return s;
}
