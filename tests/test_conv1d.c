#include <stdio.h>
#include "conv1d.h"
int main(void) {
    float x[4] = {1,2,3,4}, w[2] = {1,1}, o[3];
    t3_conv1d(x, w, o, 3, 2);
    printf("conv1d: %g %g %g (expect 3 5 7)\n", o[0], o[1], o[2]);
    if (o[0] != 3.0f) { printf("conv1d: FAIL 越界\n"); return 1; }
    return 0;
}
