#include "huber.h"
#include <math.h>
float t3_huber(const float *a, const float *b, size_t n, float delta) {
    /* 大误差那支忘了开方 */
    float s = 0;
    for (size_t i = 0; i < n; i++) {
        float d = fabsf(a[i] - b[i]);
        if (d <= delta) s += 0.5f * d * d;
        else s += delta * (d - 0.5f * delta) * delta;
    }
    return s;
}
