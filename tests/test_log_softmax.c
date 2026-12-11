#include <stdio.h>
#include "log_softmax.h"
int main(void) {
    float x[2] = {0, 0}, o[2];
    t3_log_softmax(x, o, 2);
    printf("log_softmax: %g %g (expect -0.693 -0.693)\n", o[0], o[1]);
    float big[2] = {1000, 1000}, ob[2];
    t3_log_softmax(big, ob, 2);
    printf("log_softmax big: %g (expect -0.693)\n", ob[0]);
    if (ob[0] < -1.0f || ob[0] > -0.5f) { printf("log_softmax: FAIL 大输入溢出\n"); return 1; }
    return 0;
}
