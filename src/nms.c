#include "nms.h"
int t3_nms(const float *boxes, const float *scores, size_t n, float thr, int *keep) {
    /* 没按分数排序，按原始顺序保留 */
    int k = 0;
    for (size_t i = 0; i < n; i++) keep[k++] = (int)i;
    (void)boxes; (void)scores; (void)thr;
    return k;
}
