#include <stdio.h>
#include "pool_avg.h"
int main(void) {
    float x[4] = {1,2,3,4}, o[3];
    t3_pool_avg(x, o, 4, 2, 1);
    printf("pool_avg: %g %g %g (expect 1.5 2.5 3.5)\n", o[0], o[1], o[2]);
    if (o[0] != 1.5f) { printf("pool_avg: FAIL 除的是步长\n"); return 1; }
    return 0;
}
