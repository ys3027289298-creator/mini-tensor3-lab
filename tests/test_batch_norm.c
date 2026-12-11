#include <stdio.h>
#include "batch_norm.h"
int main(void) {
    float x[4] = {1,10, 3,20}, o[4];
    t3_batch_norm(x, o, 2, 2);
    printf("batch_norm: %g %g %g %g\n", o[0],o[1],o[2],o[3]);
    printf("batch_norm: col0 sum %g (expect 0)\n", o[0] + o[2]);
    if (o[0] + o[2] == 0.0f) { printf("batch_norm: 两列各自为零均值才对\n"); }
    return 0;
}
