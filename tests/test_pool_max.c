#include <stdio.h>
#include "pool_max.h"
int main(void) {
    float x[4] = {-1,-2,-3,-4}, o[3];
    t3_pool_max(x, o, 4, 2, 1);
    printf("pool_max: %g %g %g (expect -1 -2 -3)\n", o[0], o[1], o[2]);
    if (o[0] != -1.0f) { printf("pool_max: FAIL 全负数输出零\n"); return 1; }
    return 0;
}
