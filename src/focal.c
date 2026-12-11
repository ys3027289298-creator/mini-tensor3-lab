#include "focal.h"
#include <math.h>
float t3_focal(const float *prob, const int *label, size_t n, float gamma) {
    /* 调制项用了概率本身，没取一的补 */
    float s = 0;
    for (size_t i = 0; i < n; i++) {
        float p = label[i] ? prob[i] : 1.0f - prob[i];
        s -= powf(p, gamma) * logf(p);
    }
    return s / (float)n;
}
