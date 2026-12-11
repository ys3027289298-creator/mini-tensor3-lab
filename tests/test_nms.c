#include <stdio.h>
#include "nms.h"
int main(void) {
    float bx[8] = {0,0,1,1, 0,0,1,1};
    float sc[2] = {0.5f, 0.9f};
    int keep[2];
    int k = t3_nms(bx, sc, 2, 0.5f, keep);
    printf("nms: k=%d first=%d (expect 1 和 1)\n", k, keep[0]);
    if (k != 1 || keep[0] != 1) { printf("nms: FAIL 没按分数排序\n"); return 1; }
    return 0;
}
