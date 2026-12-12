/*
 * log_softmax_bench —— t3_log_softmax 五项验收里的规模/性能门禁。
 *
 * 用法：
 *   log_softmax_bench check            批量入口的大规模性质与参考对拍
 *   log_softmax_bench gate [iters]    1000 万 / 2000 万行 x3 计时硬门禁
 *
 * 口径（与任务原文一致）：
 *   - 每行 3 个对数，行内独立 log-softmax；
 *   - CLOCK_MONOTONIC 只包 t3_log_softmax_rows 调用本身；
 *   - 先预热，再跑 iters 轮，取单进程内 best（同时打印 avg）；
 *   - 两档 best 都必须 <= 37.0 ms。
 * 数据用确定性 LCG 生成，不含可被分支预测跳过的特殊分布。
 */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <stdint.h>
#include "log_softmax.h"

#define GATE_LIMIT_MS 37.0
static const size_t ROWS_10M = 10000000ULL;
static const size_t ROWS_20M = 20000000ULL;

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec / 1e6;
}

static uint64_t rng_state = 0x123456789abcdefULL;
static float frand(float lo, float hi) {
    rng_state = rng_state * 6364136223846793005ULL + 1442695040888963407ULL;
    double u = (double)((rng_state >> 33) & 0xffffffffULL) / 4294967296.0;
    return (float)(lo + (hi - lo) * u);
}

/* 长双精度稳定参考，写回三个 double */
static void ref3(const float in[3], double out[3]) {
    long double m = (long double)in[0];
    for (int i = 1; i < 3; i++)
        if ((long double)in[i] > m) m = (long double)in[i];
    long double s = 0.0L;
    for (int i = 0; i < 3; i++) s += expl((long double)in[i] - m);
    long double lg = logl(s);
    for (int i = 0; i < 3; i++)
        out[i] = (double)((long double)in[i] - m - lg);
}

static int mode_check(void) {
    int bad = 0;

    /* 1) 一百万随机行：全量扫描四条性质 + 抽样对拍参考 */
    size_t rows = 1000000;
    float *x = aligned_alloc(64, rows * 3 * sizeof(float));
    float *o = aligned_alloc(64, rows * 3 * sizeof(float));
    if (!x || !o) { fprintf(stderr, "alloc failed\n"); return 2; }
    for (size_t r = 0; r < rows; r++) {
        x[3*r+0] = frand(-100.0f, 100.0f);
        x[3*r+1] = frand(-100.0f, 100.0f);
        x[3*r+2] = frand(-100.0f, 100.0f);
    }
    t3_log_softmax_rows(x, o, rows);

    size_t prop_bad = 0;
    double worst_ref = 0.0;
    for (size_t r = 0; r < rows; r++) {
        for (int j = 0; j < 3; j++) {
            float v = o[3*r+j];
            if (!isfinite(v) || v > 0.0f) prop_bad++;
        }
        float se = expf(o[3*r]) + expf(o[3*r+1]) + expf(o[3*r+2]);
        if (fabsf(se - 1.0f) > 1e-5f) prop_bad++;
        if (r % 997 == 0) {
            double ref[3];
            ref3(x + 3*r, ref);
            for (int j = 0; j < 3; j++) {
                double d = fabs((double)o[3*r+j] - ref[j]);
                if (d > worst_ref) worst_ref = d;
                if (d > 1e-4) prop_bad++;
            }
        }
    }
    printf("check random %zu rows: property_bad=%zu worst_ref_err=%.3e\n",
           rows, prop_bad, worst_ref);
    if (prop_bad) bad = 1;

    /* 2) 全等行块：含 100 / 1000 / -100，输出必须彼此相等且为 -ln3 */
    const float equal_vals[] = {-100.0f, -10.0f, 0.0f, 10.0f, 100.0f, 1000.0f};
    size_t erows = 60000;
    float *ex = aligned_alloc(64, erows * 3 * sizeof(float));
    float *eo = aligned_alloc(64, erows * 3 * sizeof(float));
    if (!ex || !eo) { fprintf(stderr, "alloc failed\n"); return 2; }
    for (size_t r = 0; r < erows; r++) {
        float v = equal_vals[r % (sizeof(equal_vals)/sizeof(equal_vals[0]))];
        ex[3*r] = ex[3*r+1] = ex[3*r+2] = v;
    }
    t3_log_softmax_rows(ex, eo, erows);
    size_t eq_bad = 0;
    for (size_t r = 0; r < erows; r++) {
        float a = eo[3*r], b = eo[3*r+1], c = eo[3*r+2];
        if (!isfinite(a) || a > 0.0f || !(a == b && b == c)) eq_bad++;
        if (fabsf(a - (-1.0986123f)) > 1e-5f) eq_bad++;
    }
    printf("check equal block %zu rows: equal_bad=%zu (expect out=-1.0986123)\n", erows, eq_bad);
    if (eq_bad) bad = 1;

    /* 3) {98,99,100} 极端混合重复块对拍 */
    size_t hrows = 100000;
    float *hx = aligned_alloc(64, hrows * 3 * sizeof(float));
    float *ho = aligned_alloc(64, hrows * 3 * sizeof(float));
    for (size_t r = 0; r < hrows; r++) { hx[3*r]=98.0f; hx[3*r+1]=99.0f; hx[3*r+2]=100.0f; }
    t3_log_softmax_rows(hx, ho, hrows);
    double href[3]; ref3((float[]){98.0f,99.0f,100.0f}, href);
    double hw = 0;
    for (int j = 0; j < 3; j++) {
        double d = fabs((double)ho[j] - href[j]);
        if (d > hw) hw = d;
        if (!isfinite(ho[j]) || ho[j] > 0.0f) bad = 1;
    }
    printf("check {98,99,100} block: out=(%.7f,%.7f,%.7f) ref=(%.7f,%.7f,%.7f) err=%.3e\n",
           ho[0],ho[1],ho[2], href[0],href[1],href[2], hw);
    if (hw > 1e-4) bad = 1;

    free(x); free(o); free(ex); free(eo); free(hx); free(ho);
    printf("BENCH_CHECK_%s\n", bad ? "FAIL" : "PASS");
    return bad;
}

/* 单档计时：返回 best ms；同时做一次结果抽查 */
static double time_gate(size_t rows, int iters) {
    float *x = aligned_alloc(64, rows * 3 * sizeof(float));
    float *o = aligned_alloc(64, rows * 3 * sizeof(float));
    if (!x || !o) { fprintf(stderr, "alloc %zu rows failed\n", rows); exit(2); }
    rng_state = 0x123456789abcdefULL ^ (rows * 0x9e3779b97f4a7c15ULL);
    for (size_t i = 0; i < rows * 3; i++)
        x[i] = frand(-60.0f, 100.0f);

    /* 预热（顺带抽查首行正确性） */
    t3_log_softmax_rows(x, o, rows);
    {
        double ref[3];
        ref3(x, ref);
        double err = 0;
        for (int j = 0; j < 3; j++) err = fmax(err, fabs((double)o[j] - ref[j]));
        printf("warmup first row ref_err=%.3e out0=%.6f\n", err, (double)o[0]);
        if (err > 1e-3) { fprintf(stderr, "gate warmup correctness failed\n"); exit(2); }
    }

    double best = 1e100, sum = 0.0;
    volatile float sink = 0.0f;
    for (int it = 0; it < iters; it++) {
        double t0 = now_ms();
        t3_log_softmax_rows(x, o, rows);
        double e = now_ms() - t0;
        if (e < best) best = e;
        sum += e;
        sink += o[(rows - 1) * 3 + 2];
    }
    printf("GATE rows=%-9zu iters=%-3d best=%8.3f ms avg=%8.3f ms limit=%.1f ms -> %s (sink=%g)\n",
           rows, iters, best, sum / iters, GATE_LIMIT_MS,
           best <= GATE_LIMIT_MS ? "PASS" : "FAIL", (double)sink);
    free(x); free(o);
    return best;
}

int main(int argc, char **argv) {
    if (argc >= 2 && strcmp(argv[1], "check") == 0) {
        return mode_check();
    }
    if (argc >= 2 && strcmp(argv[1], "gate") == 0) {
        int iters = argc >= 3 ? atoi(argv[2]) : 51;
        if (iters < 1) iters = 51;
        printf("log_softmax performance gate: %zu / %zu rows x 3, best-of-%d, limit %.1f ms\n",
               ROWS_10M, ROWS_20M, iters, GATE_LIMIT_MS);
        double b10 = time_gate(ROWS_10M, iters);
        double b20 = time_gate(ROWS_20M, iters);
        int ok = (b10 <= GATE_LIMIT_MS) && (b20 <= GATE_LIMIT_MS);
        printf("LOG_SOFTMAX_GATE_%s (10M best=%.3fms, 20M best=%.3fms)\n",
               ok ? "PASS" : "FAIL", b10, b20);
        return ok ? 0 : 1;
    }
    fprintf(stderr, "usage: %s {check|gate [iters]}\n", argv[0]);
    return 2;
}
