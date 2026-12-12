#include "iou.h"

float t3_iou(const int *a, const int *b, size_t n) {
    int inter = 0, uni = 0;
    for (size_t i = 0; i < n; i++) {
        if (a[i] && b[i]) inter++;
        if (a[i] || b[i]) uni++;
    }
    if (uni == 0) return 0.0f;
    return (float)inter / (float)uni;
}

void t3_iou_batch(const int *a, const int *b, const size_t *sizes,
                  size_t nb, float *out) {
    size_t off = 0;
    for (size_t k = 0; k < nb; k++) {
        size_t n = sizes[k];
        int inter = 0, uni = 0;
        for (size_t i = 0; i < n; i++) {
            int av = a[off + i], bv = b[off + i];
            if (av && bv) inter++;
            if (av || bv) uni++;
        }
        out[k] = uni == 0 ? 0.0f : (float)inter / (float)uni;
        off += n;
    }
}
