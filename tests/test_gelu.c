#include <stdio.h>
#include "gelu.h"
int main(void) {
    float x[2] = {1, -1}, o[2];
    t3_gelu(x, o, 2);
    printf("gelu: %g %g (expect 0.841 -0.159)\n", o[0], o[1]);
    if (o[0] < 0.8f || o[0] > 0.88f) { printf("gelu: FAIL 常数错\n"); return 1; }
    return 0;
}
