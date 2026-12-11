#include "l1_loss.h"
float t3_l1(const float *a, const float *b, size_t n) {
    /* 没取绝对值，正负抵消 */
    float s = 0;
    for (size_t i = 0; i < n; i++) s += a[i] - b[i];
    return s;
}
