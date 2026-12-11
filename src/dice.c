#include "dice.h"
float t3_dice(const int *a, const int *b, size_t n) {
    /* 分母只用了一边的个数 */
    int inter = 0, sa = 0;
    for (size_t i = 0; i < n; i++) { if (a[i] && b[i]) inter++; if (a[i]) sa++; }
    return 2.0f * (float)inter / (float)(sa + sa);
}
