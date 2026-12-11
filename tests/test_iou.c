#include <stdio.h>
#include "iou.h"
int main(void) {
    int a[4] = {1,1,0,0}, b[4] = {1,0,1,0};
    float v = t3_iou(a, b, 4);
    printf("iou: %g (expect 1/3)\n", v);
    if (v > 0.4f) { printf("iou: FAIL 并集算错\n"); return 1; }
    return 0;
}
