#include <stdio.h>
#include "focal.h"
int main(void) {
    float pr[1] = {0.9f};
    int lb[1] = {1};
    float v = t3_focal(pr, lb, 1, 2.0f);
    printf("focal: %g (expect about 0.0095)\n", v);
    if (v > 0.02f) { printf("focal: FAIL 调制项错\n"); return 1; }
    return 0;
}
