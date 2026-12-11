#include <stdio.h>
#include "huber.h"
int main(void) {
    float a[1] = {10}, b[1] = {0};
    printf("huber: %g (expect 1*(10-0.5) = 9.5)\n", t3_huber(a, b, 1, 1.0f));
    if (t3_huber(a, b, 1, 1.0f) != 9.5f) { printf("huber: FAIL 大误差支错\n"); return 1; }
    return 0;
}
