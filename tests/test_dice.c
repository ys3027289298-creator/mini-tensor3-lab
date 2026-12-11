#include <stdio.h>
#include "dice.h"
int main(void) {
    int a[4] = {1,1,0,0}, b[4] = {1,0,1,0};
    float v = t3_dice(a, b, 4);
    printf("dice: %g (expect 0.5)\n", v);
    if (v != 0.5f) { printf("dice: FAIL 分母错\n"); return 1; }
    return 0;
}
