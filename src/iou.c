#include "iou.h"
float t3_iou(const int *a, const int *b, size_t n) {
    /* 并集算成了交集加交集 */
    int inter = 0;
    for (size_t i = 0; i < n; i++) if (a[i] && b[i]) inter++;
    if (inter == 0) return 0.0f;
    return (float)inter / (float)(inter + inter);
}
