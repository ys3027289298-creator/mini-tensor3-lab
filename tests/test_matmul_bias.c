#include <stdio.h>
#include "matmul_bias.h"
int main(void) {
    float a[4] = {1,0,0,1}, b[4] = {1,0,0,1}, bias[2] = {10, 20}, c[4];
    t3_matmul_bias(a, b, bias, c, 2);
    printf("matmul_bias: %g %g %g %g (expect 11 20 10 21)\n", c[0],c[1],c[2],c[3]);
    if (c[1] != 10.0f) { printf("matmul_bias: FAIL 偏置只加第一个\n"); return 1; }
    return 0;
}
