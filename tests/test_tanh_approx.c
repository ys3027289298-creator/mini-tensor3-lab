#include <stdio.h>
#include "tanh_approx.h"
int main(void) {
    float x[2] = {1, 100}, o[2];
    t3_tanh(x, o, 2);
    printf("tanh: %g %g (expect 0.7616 1)\n", o[0], o[1]);
    if (o[1] != 1.0f) { printf("tanh: FAIL 大输入溢出\n"); return 1; }
    return 0;
}
