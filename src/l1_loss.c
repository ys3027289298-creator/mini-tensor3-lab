#include <math.h>
#include "l1_loss.h"

/* 平均绝对误差: mean(|a[i] - b[i]|)，逐项取绝对值，不能让正负差抵消 */
float t3_l1(const float *a, const float *b, size_t n) {
    if (n == 0) return 0.0f;
    float s = 0.0f;
    for (size_t i = 0; i < n; i++) {
        s += fabsf(a[i] - b[i]);
    }
    return s / (float)n;
}
