#include <stdio.h>
#include "sigmoid.h"
int main(void) {
    float x[2] = {0, 2}, o[2];
    t3_sigmoid(x, o, 2);
    printf("sigmoid: %g %g (expect 0.5 0.881)\n", o[0], o[1]);
    if (o[0] != 0.5f) { printf("sigmoid: FAIL 零点五都不对\n"); return 1; }
    return 0;
}
