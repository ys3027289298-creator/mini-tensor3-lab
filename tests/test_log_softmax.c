#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <stdint.h>
#include "log_softmax.h"

static int g_fail = 0;

static void check(int cond, const char *msg) {
    printf("%s: %s\n", cond ? "PASS" : "FAIL", msg);
    if (!cond) g_fail++;
}

static uint64_t g_seed = 0x9e3779b97f4a7c15ULL;
static float rnd(float lo, float hi) {
    g_seed = g_seed * 6364136223846793005ULL + 1442695040888963407ULL;
    double u = (double)((g_seed >> 33) & 0xffffffffULL) / 4294967296.0;
    return (float)(lo + (hi - lo) * u);
}

/* 用长双精度按同一稳定公式算参考 */
static void reference3(const float in[3], double ref[3]) {
    long double m = (long double)in[0];
    for (int i = 1; i < 3; i++)
        if ((long double)in[i] > m) m = (long double)in[i];
    long double s = 0.0L;
    for (int i = 0; i < 3; i++) s += expl((long double)in[i] - m);
    long double lg = logl(s);
    for (int i = 0; i < 3; i++)
        ref[i] = (double)((long double)in[i] - m - lg);
}

int main(void) {
    /* ---- 原有断言：n=2 正常值与 {1000,1000} 大输入 ---- */
    float x[2] = {0, 0}, o[2];
    t3_log_softmax(x, o, 2);
    printf("log_softmax: %g %g (expect -0.693 -0.693)\n", o[0], o[1]);
    float big[2] = {1000, 1000}, ob[2];
    t3_log_softmax(big, ob, 2);
    printf("log_softmax big: %g (expect -0.693)\n", ob[0]);
    if (ob[0] < -1.0f || ob[0] > -0.5f) {
        printf("log_softmax: FAIL 大输入溢出\n");
        return 1;
    }
    printf("PASS: 原有用例（{0,0} 与 {1000,1000}）\n");

    /* ---- 门禁 1/2/3/4：三元组定点用例 ---- */
    struct { float x[3]; const char *name; } cases[] = {
        {{0.0f, 0.0f, 0.0f},          "全零"},
        {{1.0f, 2.0f, 3.0f},          "十以内 {1,2,3}"},
        {{10.0f, 10.0f, 10.0f},       "三个对数全为 10"},
        {{98.0f, 99.0f, 100.0f},      "最大到 100 的混合"},
        {{100.0f, 100.0f, 100.0f},    "三个对数全为 100"},
        {{-100.0f, -100.0f, -100.0f}, "三个对数全为 -100"},
        {{-100.0f, -50.0f, 0.0f},     "负区间混合"},
    };
    for (unsigned c = 0; c < sizeof(cases) / sizeof(cases[0]); c++) {
        const float *in = cases[c].x;
        float out[3];
        double ref[3];
        t3_log_softmax(in, out, 3);
        reference3(in, ref);

        double worst = 0.0;
        int finite = 1, nonpos = 1;
        for (int i = 0; i < 3; i++) {
            double d = fabs((double)out[i] - ref[i]);
            if (d > worst) worst = d;
            if (!isfinite(out[i])) finite = 0;
            if (out[i] > 0.0f) nonpos = 0;
        }
        float sexp = expf(out[0]) + expf(out[1]) + expf(out[2]);
        int equal = (out[0] == out[1] && out[1] == out[2]);
        int equal_input = (in[0] == in[1] && in[1] == in[2]);

        printf("case %-22s out=(%.6f, %.6f, %.6f) ref_err=%.2e sumexp=%.7f\n",
               cases[c].name, out[0], out[1], out[2], worst, (double)sexp);
        check(finite, "输出全部有限（输入到 100 不溢出）");
        check(nonpos, "每个输出都不大于零");
        check(worst < 1e-4, "与双精度参考误差 < 1e-4");
        check(fabsf(sexp - 1.0f) < 1e-5f, "exp(输出) 之和等于 1");
        if (equal_input)
            check(equal, "三个对数全相同时输出彼此相等");
    }

    /* ---- 随机 fuzz：一万行 [-100,100]，逐行核对四条性质 ---- */
    int fuzz_bad = 0;
    for (int r = 0; r < 10000; r++) {
        float in[3] = {rnd(-100.0f, 100.0f), rnd(-100.0f, 100.0f), rnd(-100.0f, 100.0f)};
        float out[3];
        t3_log_softmax(in, out, 3);
        if (!isfinite(out[0]) || !isfinite(out[1]) || !isfinite(out[2])) { fuzz_bad++; continue; }
        for (int i = 0; i < 3; i++) if (out[i] > 0.0f) fuzz_bad++;
        float sexp = expf(out[0]) + expf(out[1]) + expf(out[2]);
        if (fabsf(sexp - 1.0f) > 1e-5f) fuzz_bad++;
    }
    check(fuzz_bad == 0, "一万行随机 fuzz：有限/非正/归一全部成立");

    /* ---- 任意 n：n=1 与 n=7 全等 ---- */
    {
        float one[1] = {42.0f}, oo[1];
        t3_log_softmax(one, oo, 1);
        printf("n=1: out=%g (expect 0)\n", oo[0]);
        check(fabsf(oo[0]) < 1e-7f, "n=1 时输出为 0");

        float seven[7], o7[7];
        for (int i = 0; i < 7; i++) seven[i] = 3.5f;
        t3_log_softmax(seven, o7, 7);
        int eq7 = 1;
        for (int i = 1; i < 7; i++) if (o7[i] != o7[0]) eq7 = 0;
        printf("n=7 equal: out=%g (expect -1.94591)\n", o7[0]);
        check(eq7 && fabsf(o7[0] - (-1.945910f)) < 1e-5f, "n=7 全等时输出彼此相等且为 -ln7");
    }

    /* ---- 批量入口与逐行入口语义一致（性能门禁使用的入口） ---- */
    {
        enum { ROWS = 20000 };
        float *bx = malloc((size_t)ROWS * 3 * sizeof(float));
        float *bo = malloc((size_t)ROWS * 3 * sizeof(float));
        float *so = malloc((size_t)ROWS * 3 * sizeof(float));
        int batch_bad = 0;
        if (bx && bo && so) {
            for (int r = 0; r < ROWS; r++) {
                bx[3*r+0] = rnd(-100.0f, 100.0f);
                bx[3*r+1] = rnd(-100.0f, 100.0f);
                bx[3*r+2] = rnd(-100.0f, 100.0f);
            }
            t3_log_softmax_rows(bx, bo, (size_t)ROWS);
            for (int r = 0; r < ROWS; r++) {
                t3_log_softmax(bx + 3*r, so + 3*r, 3);
                for (int j = 0; j < 3; j++) {
                    if (!isfinite(bo[3*r+j]) || fabsf(bo[3*r+j] - so[3*r+j]) > 1e-5f)
                        batch_bad++;
                }
            }
            check(batch_bad == 0, "t3_log_softmax_rows 与逐行 t3_log_softmax 两万行一致");
        } else {
            check(0, "批量测试内存分配失败");
        }
        free(bx); free(bo); free(so);
    }

    printf("log_softmax summary: %s (failures=%d)\n", g_fail ? "FAIL" : "ALL PASS", g_fail);
    return g_fail ? 1 : 0;
}
