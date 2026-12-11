#include <stdio.h>
#include <string.h>
#include "matmul_2x2.h"
int main(void) {
    float a[4] = {1,2,3,4}, b[4] = {1,0,0,1}, c[4];
    memset(c, 0, sizeof c);
    t3_matmul(a, b, c, 2);
    printf("matmul: %g %g %g %g (expect 1 2 3 4)\n", c[0],c[1],c[2],c[3]);
    if (c[0] != 1.0f) { printf("matmul: FAIL 没清零\n"); return 1; }
    return 0;
}
