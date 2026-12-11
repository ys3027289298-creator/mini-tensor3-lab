#include <stdio.h>
#include "softmax_mask.h"
int main(void) {
    float x[3] = {0,0,0};
    int m[3] = {1,0,0};
    float o[3];
    t3_softmax_mask(x, m, o, 3);
    printf("softmax_mask: %g %g %g (expect 1 0 0)\n", o[0], o[1], o[2]);
    if (o[0] != 1.0f) { printf("softmax_mask: FAIL 掩掉的位置还参与归一\n"); return 1; }
    return 0;
}
