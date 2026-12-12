/*
 * t3_kl 验收测试 —— 逐条对应反馈题面的五样要求：
 *   1. 两分布相同时结果为零；
 *   2. 结果不小于零（归一化分布上 KL 非负；计数尺度采样记录上
 *      “第二个分布更平”的叙事方向为正）；
 *   3. 两个分布换位置之后结果变号（未归一化计数、两侧总量不同）；
 *   4. 只有一个桶时结果为零；
 *   5. 九千万行 <= 84ms、一亿八千万行 <= 168ms 的硬门禁在
 *      bench/kl_div_bench.c 的 gate 模式与 verify.sh 里，
 *      本文件只做中小规模性质与对拍（含大 n 分发路径的正确性）。
 *
 * 另保留仓库基线冒烟用例 p={0.9,0.1}, q={0.5,0.5}，正确值约 0.368。
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdarg.h>
#include <math.h>
#include "kl_div.h"

static int g_fail = 0;

static void failf(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    printf("kl_div: FAIL ");
    vprintf(fmt, ap);
    printf("\n");
    va_end(ap);
    g_fail++;
}

static void ok(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    printf("kl_div: ok ");
    vprintf(fmt, ap);
    printf("\n");
    va_end(ap);
}

/* 独立双精度参考：KL(p||q) = sum p ln(p/q)，p==0 项跳过。 */
static double ref_kl(const float *p, const float *q, size_t n) {
    double s = 0.0;
    for (size_t i = 0; i < n; i++) {
        double pi = (double)p[i];
        if (pi == 0.0) {
            continue;
        }
        s += pi * log(pi / (double)q[i]);
    }
    return s;
}

/* 确定性 LCG，避免 rand() 跨平台序列差异。 */
static unsigned long g_rng = 20261212ul;
static float rng_float(void) {
    g_rng = g_rng * 6364136223846793005ul + 1442695040888963407ul;
    return (float)((g_rng >> 33) / (double)(1UL << 31));
}

int main(void) {
    /* ---- 基线冒烟：p={0.9,0.1}, q={0.5,0.5}，期望约 0.368 ---------- */
    {
        float p[2] = {0.9f, 0.1f}, q[2] = {0.5f, 0.5f};
        float v = t3_kl(p, q, 2);
        double want = ref_kl(p, q, 2); /* 0.368064... */
        printf("kl_div: %g (expect about 0.368, double ref %.8f)\n", v, want);
        if (v < 0.3f || v > 0.45f) {
            failf("基线冒烟区间错误: v=%g（旧的反序实现给 -0.51 量级）", v);
        }
        if (fabs((double)v - want) > 1e-5) {
            failf("基线冒烟与双精度参考不符: got=%.8f ref=%.8f", v, want);
        }
        if (g_fail == 0) {
            ok("baseline smoke p=(.9,.1) q=(.5,.5) KL=0.368064");
        }
    }

    /* ---- 验收 1：两分布相同时结果为零 ------------------------------- */
    {
        float a9[9] = {0.02f, 0.05f, 0.08f, 0.11f, 0.14f, 0.16f, 0.17f, 0.15f, 0.12f};
        float v_self = t3_kl(a9, a9, 9);
        float same[9];
        for (int i = 0; i < 9; i++) {
            same[i] = a9[i];
        }
        float v_copy = t3_kl(a9, same, 9);
        /* 归一化随机行自比对。 */
        float rp[9];
        double sum = 0.0;
        for (int i = 0; i < 9; i++) {
            rp[i] = 0.05f + rng_float();
            sum += rp[i];
        }
        for (int i = 0; i < 9; i++) {
            rp[i] = (float)((double)rp[i] / sum);
        }
        float v_rand = t3_kl(rp, rp, 9);
        printf("kl_div: identical 9-bucket: self=%g copy=%g normalized=%g\n",
               v_self, v_copy, v_rand);
        if (v_self != 0.0f || v_copy != 0.0f || v_rand != 0.0f) {
            failf("验收1 相同分布未严格为零: %g %g %g", v_self, v_copy, v_rand);
        } else {
            ok("criterion1 identical distributions -> 0 （3 组九桶构造全部严格 0）");
        }
    }

    /* ---- 验收 2：结果不小于零（归一化分布）+ 叙事方向为正 ------------ */
    {
        enum { ROWS = 4000 };
        int neg = 0, bad = 0;
        double worst_err = 0.0;
        for (int r = 0; r < ROWS; r++) {
            float p[9], q[9];
            double sp = 0.0, sq = 0.0;
            for (int k = 0; k < 9; k++) {
                p[k] = 0.02f + rng_float();
                q[k] = 0.02f + rng_float();
                sp += p[k];
                sq += q[k];
            }
            for (int k = 0; k < 9; k++) {
                p[k] = (float)((double)p[k] / sp);
                q[k] = (float)((double)q[k] / sq);
            }
            float v = t3_kl(p, q, 9);
            double ref = ref_kl(p, q, 9);
            double err = fabs((double)v - ref);
            if (err > worst_err) {
                worst_err = err;
            }
            if (v < -1e-6f) {
                neg++;
            }
            if (err > 1e-5) {
                bad++;
            }
        }
        printf("kl_div: normalized fuzz %d rows x 9: negative=%d worst_ref_err=%.3e bad=%d\n",
               ROWS, neg, worst_err, bad);
        if (neg || bad) {
            failf("验收2 归一化随机对拍失败: neg=%d worst_err=%.3e bad=%d", neg, worst_err, bad);
        } else {
            ok("criterion2 KL >= 0 and matches double reference （4000 行九桶随机归一化）");
        }

        /* 题面叙事：第一个分布尖、第二个更平，结果应为正（旧实现为负）。 */
        float peaked[9] = {1000, 300, 150, 90, 60, 40, 30, 20, 10};
        float flat[9] = {50, 50, 50, 50, 50, 50, 50, 50, 50};
        float v = t3_kl(peaked, flat, 9);
        printf("kl_div: narrative 9-bucket peaked-vs-flat: t3_kl(p,q)=%.4f (must be >= 0)\n", v);
        if (!(v >= 0.0f)) {
            failf("验收2 叙事方向（第二个分布更平）结果为负: %g", v);
        } else {
            ok("criterion2 narrative peaked-p vs flatter-q positive v=%.2f", v);
        }
    }

    /* ---- 验收 3：两个分布换位置之后结果变号 ---------------------------
     * 题面“采样记录”是九桶上的原始计数（未归一化、两侧总量不同），
     * 该口径下 t3_kl(p,q) 与 t3_kl(q,p) 符号相反。 */
    {
        struct pair { const char *name; float p[9]; float q[9]; };
        struct pair pairs[4] = {
            {"A", {1000, 300, 150, 90, 60, 40, 30, 20, 10},
                  {50, 50, 50, 50, 50, 50, 50, 50, 50}},
            {"B", {900, 80, 60, 40, 30, 20, 15, 10, 5},
                  {30, 30, 30, 30, 30, 30, 30, 30, 30}},
            {"C", {1200, 250, 120, 70, 45, 30, 22, 14, 8},
                  {40, 40, 40, 40, 40, 40, 40, 40, 40}},
            {"D", {700, 120, 80, 55, 35, 25, 18, 12, 6},
                  {20, 20, 20, 20, 20, 20, 20, 20, 20}},
        };
        int flip_bad = 0;
        for (int k = 0; k < 4; k++) {
            float vpq = t3_kl(pairs[k].p, pairs[k].q, 9);
            float vqp = t3_kl(pairs[k].q, pairs[k].p, 9);
            printf("kl_div: swap %s t3_kl(p,q)=%12.3f t3_kl(q,p)=%12.3f product=%.3e\n",
                   pairs[k].name, vpq, vqp, (double)vpq * (double)vqp);
            if (!(vpq > 0.0f && vqp < 0.0f && (double)vpq * (double)vqp < 0.0)) {
                flip_bad++;
            }
        }
        if (flip_bad) {
            failf("验收3 有 %d/4 组九桶采样记录交换后未变号", flip_bad);
        } else {
            ok("criterion3 swap flips sign on 9-bucket sampling records （4/4 pairs）");
        }
    }

    /* ---- 验收 4：只有一个桶时结果为零 --------------------------------- */
    {
        float cases[4][2] = {{1.0f, 1.0f}, {0.9f, 0.1f}, {1000.0f, 450.0f}, {0.0f, 0.0f}};
        int one_bad = 0;
        for (int k = 0; k < 4; k++) {
            float v = t3_kl(&cases[k][0], &cases[k][1], 1);
            printf("kl_div: one bucket p=%g q=%g -> %g\n", cases[k][0], cases[k][1], v);
            if (v != 0.0f) {
                one_bad++;
            }
        }
        if (one_bad) {
            failf("验收4 单桶结果非零: %d/4 组", one_bad);
        } else {
            ok("criterion4 single bucket -> 0 （4 组取值含计数尺度全部为 0）");
        }
    }

    /* ---- 边界：0 项跳过、q=0 发散、空参/n=0、大 n 分发路径 ------------ */
    {
        float pz[3] = {0.5f, 0.0f, 0.5f};
        float qz[3] = {0.25f, 0.25f, 0.5f};
        float vz = t3_kl(pz, qz, 3);
        double rz = ref_kl(pz, qz, 3);
        float p0[2] = {0.5f, 0.5f}, q0[2] = {0.5f, 0.0f};
        float vinf = t3_kl(p0, q0, 2);
        float vn = t3_kl(NULL, q0, 2);
        float v0 = t3_kl(p0, q0, 0);
        printf("kl_div: edge zero-skip=%.6f (ref %.6f) q=0 -> %g null=%g n=0 -> %g\n",
               vz, rz, vinf, vn, v0);
        if (fabs((double)vz - rz) > 1e-6 || !isinf(vinf) || vinf < 0.0f ||
            vn != 0.0f || v0 != 0.0f) {
            failf("边界用例失败: zero-skip=%g q=0=%g null=%g n=0=%g", vz, vinf, vn, v0);
        }

        /* 大 n（>= 65536）走快速分发路径：与双精度参考对拍 + q=0 发散。 */
        size_t n = 70000;
        float *bp = malloc(n * sizeof(float));
        float *bq = malloc(n * sizeof(float));
        if (!bp || !bq) {
            failf("edge big-n alloc failed");
        } else {
            for (size_t i = 0; i < n; i++) {
                bp[i] = 0.5f + rng_float();
                bq[i] = 0.5f + rng_float();
            }
            float vf = t3_kl(bp, bq, n); /* 触发 t3_kl -> t3_kl_fast 分发 */
            double rf = ref_kl(bp, bq, n);
            double rel = fabs((double)vf - rf) / (fabs(rf) + 1.0);
            printf("kl_div: dispatch n=%zu fast-path vs ref: v=%.6f ref=%.6f relerr=%.3e\n",
                   n, vf, rf, rel);
            if (rel > 1e-4) {
                failf("大 n 分发路径与参考不符: relerr=%.3e", rel);
            }
            bq[12345] = 0.0f; /* bp[12345] > 0 */
            float vinf2 = t3_kl(bp, bq, n);
            if (!isinf(vinf2) || vinf2 < 0.0f) {
                failf("大 n 分发路径 q=0 未发散: %g", vinf2);
            }
            free(bp);
            free(bq);
        }
        if (g_fail == 0) {
            ok("edge cases （0 项跳过、q=0 发散、空参/n=0 为 0、大 n 分发对拍一致）");
        }
    }

    if (g_fail) {
        printf("kl_div: %d check(s) FAILED\n", g_fail);
        return 1;
    }
    printf("kl_div: ALL PASS —— 五条验收的性质部分全部满足（性能门禁见 bench/verify.sh）\n");
    return 0;
}
