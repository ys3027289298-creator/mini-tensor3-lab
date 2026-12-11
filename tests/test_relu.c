#include <stdio.h>
#include "relu.h"
int main(void) {
    float x[4] = {-1, 2, -3, 4}, o[4];
    t3_relu(x, o, 4);
    printf("relu: %g %g %g %g (expect 0 2 0 4)\n", o[0],o[1],o[2],o[3]);
    if (o[0] != 0.0f) { printf("relu: FAIL 负值没取零\n"); return 1; }
    return 0;
}
