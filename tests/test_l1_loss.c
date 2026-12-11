#include <stdio.h>
#include "l1_loss.h"
int main(void) {
    float a[2] = {3,1}, b[2] = {1,3};
    printf("l1: %g (expect 4)\n", t3_l1(a, b, 2));
    if (t3_l1(a, b, 2) != 4.0f) { printf("l1: FAIL 没取绝对值\n"); return 1; }
    return 0;
}
