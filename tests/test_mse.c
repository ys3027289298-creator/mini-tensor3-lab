#include <stdio.h>
#include "mse.h"
int main(void) {
    float a[2] = {1,2}, b[2] = {2,4};
    printf("mse: %g (expect 1 + 4 = 5/2 = 2.5)\n", t3_mse(a, b, 2));
    if (t3_mse(a, b, 2) != 2.5f) { printf("mse: FAIL 没除以个数\n"); return 1; }
    return 0;
}
