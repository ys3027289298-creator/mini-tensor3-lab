#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "iou.h"

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}

static float ref_iou(const int *a, const int *b, size_t n) {
    int inter = 0, uni = 0;
    for (size_t i = 0; i < n; i++) {
        if (a[i] && b[i]) inter++;
        if (a[i] || b[i]) uni++;
    }
    return uni == 0 ? 0.0f : (float)inter / (float)uni;
}

static int fails = 0;
static void check(int ok, const char *msg) {
    if (!ok) { printf("FAIL: %s\n", msg); fails++; }
}

int main(void) {
    srand(42);

    /* 1+2: 每批结果等于该批自己算出来的；批次规模不同也不串 */
    for (int trial = 0; trial < 2; trial++) {
        size_t nb = 8;
        size_t sizes[8], total = 0;
        for (size_t k = 0; k < nb; k++) {
            sizes[k] = trial == 0 ? 1000 : (size_t)(100 + rand() % 2000);
            total += sizes[k];
        }
        int *a = malloc(total * sizeof(int));
        int *b = malloc(total * sizeof(int));
        float *out = malloc(nb * sizeof(float));
        for (size_t i = 0; i < total; i++) { a[i] = rand() % 2; b[i] = rand() % 2; }
        t3_iou_batch(a, b, sizes, nb, out);
        size_t off = 0;
        for (size_t k = 0; k < nb; k++) {
            float want = ref_iou(a + off, b + off, sizes[k]);
            check(out[k] == want, trial == 0 ? "等规模批次错位" : "变规模批次错位");
            off += sizes[k];
        }
        free(a); free(b); free(out);
    }

    /* 3: 批数为一时结果等于整份算出来的 */
    {
        size_t n = 5000;
        int *a = malloc(n * sizeof(int));
        int *b = malloc(n * sizeof(int));
        for (size_t i = 0; i < n; i++) { a[i] = rand() % 2; b[i] = rand() % 2; }
        float out;
        size_t one = n;
        t3_iou_batch(a, b, &one, 1, &out);
        check(out == t3_iou(a, b, n), "单批不等于整份");
        free(a); free(b);
    }

    /* 4: 每批标记全为零时结果为零 */
    {
        int z[64] = {0};
        size_t sizes[2] = {32, 32};
        float out[2] = {-1.0f, -1.0f};
        t3_iou_batch(z, z, sizes, 2, out);
        check(out[0] == 0.0f && out[1] == 0.0f, "全零批次不为零");
    }

    /* 6: 每批标记全为一时结果为一 */
    {
        int o[64];
        memset(o, 1, sizeof(o));
        size_t sizes[2] = {32, 32};
        float out[2] = {0.0f, 0.0f};
        t3_iou_batch(o, o, sizes, 2, out);
        check(out[0] == 1.0f && out[1] == 1.0f, "全一批次不为一");
    }

    /* 5: 八批不超过十一毫秒；十六批不超过二十二毫秒 */
    for (int nb = 8; nb <= 16; nb += 8) {
        size_t per = 1 << 16;
        size_t total = (size_t)nb * per;
        int *a = malloc(total * sizeof(int));
        int *b = malloc(total * sizeof(int));
        size_t *sizes = malloc((size_t)nb * sizeof(size_t));
        float *out = malloc((size_t)nb * sizeof(float));
        for (size_t i = 0; i < total; i++) { a[i] = rand() % 2; b[i] = rand() % 2; }
        for (int k = 0; k < nb; k++) sizes[k] = per;
        double t0 = now_ms();
        t3_iou_batch(a, b, sizes, (size_t)nb, out);
        double ms = now_ms() - t0;
        double limit = nb == 8 ? 11.0 : 22.0;
        printf("%d batches: %.2f ms (limit %.0f ms)\n", nb, ms, limit);
        check(ms <= limit, "耗时超限");
        free(a); free(b); free(sizes); free(out);
    }

    if (fails) { printf("iou_batch: FAIL (%d)\n", fails); return 1; }
    printf("iou_batch: OK\n");
    return 0;
}
