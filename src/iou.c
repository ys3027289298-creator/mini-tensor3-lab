#include "iou.h"

/* 这个函数是内存带宽受限的热循环；默认构建为 -O0，循环本身需要优化过
 * 的代码才能达到时延预算。sanitizer 仍然生效。 */
#if defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("O2")))
#endif
float t3_iou(const int *a, const int *b, size_t n) {
    /* 交集 = 两侧都有标记；并集 = 任一侧有标记 */
    size_t inter = 0, uni = 0;
    for (size_t i = 0; i < n; i++) {
        unsigned x = (a[i] != 0);
        unsigned y = (b[i] != 0);
        inter += x & y;
        uni += x | y;
    }
    /* 两批都没有标记时定义为零，而不是 0/0 */
    if (uni == 0) return 0.0f;
    return (float)inter / (float)uni;
}
