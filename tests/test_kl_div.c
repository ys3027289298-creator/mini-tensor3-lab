#include <stdio.h>
#include "kl_div.h"
int main(void) {
    float p[2] = {0.9f, 0.1f}, q[2] = {0.5f, 0.5f};
    float v = t3_kl(p, q, 2);
    printf("kl_div: %g (expect about 0.368)\n", v);
    if (v < 0.3f || v > 0.45f) { printf("kl_div: FAIL 顺序反了\n"); return 1; }
    return 0;
}
