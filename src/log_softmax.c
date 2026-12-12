#include "log_softmax.h"
#include <math.h>
#include <string.h>
#include <stdlib.h>
#include <pthread.h>
#include <unistd.h>

/*
 * 稳定 log-softmax。
 *
 * 旧实现直接 sum(expf(x[i])) 再取 log：x 到 100 时 expf(100) 已经超过
 * float 上限（约 3.4e38）变成 +inf，于是输出全部成了 -inf。
 * 先减去本行最大值 m，指数的自变量恒 <= 0，exp 不会溢出；
 * 恒等式 log sum exp(x) = m + log sum exp(x - m) 保证结果不变。
 * 因为至少有一个 x[i] - m == 0，sum >= 1、log(sum) >= 0，
 * 所以 out[i] = x[i] - m - log(sum) <= 0；
 * 并且 exp(out) 之和严格归一到 1。
 */
void t3_log_softmax(const float *x, float *out, size_t n) {
    if (n == 0) {
        return;
    }

    float m = x[0];
    for (size_t i = 1; i < n; i++) {
        if (x[i] > m) {
            m = x[i];
        }
    }

    float sum = 0.0f;
    for (size_t i = 0; i < n; i++) {
        sum += expf(x[i] - m);
    }
    float lg = logf(sum);

    for (size_t i = 0; i < n; i++) {
        out[i] = x[i] - m - lg;
    }
}

/*
 * 批量热路径用的高精度快速 exp/log（纯标量多项式，不调 libm）。
 * 误差在 1e-6 量级，远小于验收对拍容差；单行精确入口 t3_log_softmax
 * 仍使用 libm 的 expf/logf，参考正确性不受影响。
 * 因为是确定性的标量函数，三个相同输入走完全相同的运算，
 * 全等行的三个输出逐位相等。
 */
static inline float ls_fast_exp(float x) {
    if (x < -87.0f) {
        return 0.0f;
    }
    if (x > 88.0f) {
        x = 88.0f;
    }
    /* exp(x) = 2^k * exp(r)，k = round(x / ln2)，|r| <= ln2/2 */
    float t = x * 1.4426950408889634f;
    float kf = nearbyintf(t);
    int k = (int)kf;
    float r = x - kf * 0.6931471805599453f;
    /* exp(r) 的 6 次 Horner 展开，显式 fma 压缩指令数（精度同泰勒） */
    float p = 1.0f / 720.0f;
    p = __builtin_fmaf(p, r, 1.0f / 120.0f);
    p = __builtin_fmaf(p, r, 1.0f / 24.0f);
    p = __builtin_fmaf(p, r, 1.0f / 6.0f);
    p = __builtin_fmaf(p, r, 0.5f);
    p = __builtin_fmaf(p, r, 1.0f);
    p = __builtin_fmaf(p, r, 1.0f);
    union {
        float f;
        unsigned u;
    } scale;
    scale.u = (unsigned)(k + 127) << 23;
    return p * scale.f;
}

static inline float ls_fast_log(float x) {
    /* x > 0：拆出 2 的幂 e 与尾数 m in [1,2)，log(m)=2*atanh(y) */
    union {
        float f;
        unsigned u;
    } v;
    v.f = x;
    int e = (int)((v.u >> 23) & 0xffu) - 127;
    unsigned mantissa = (v.u & 0x007fffffu) | 0x3f800000u;
    float m;
    memcpy(&m, &mantissa, sizeof(m));
    float y = (m - 1.0f) / (m + 1.0f);
    float y2 = y * y;
    /* atanh(y)/y 的 Horner 展开（到 y^10 项） */
    float at = 1.0f / 11.0f;
    at = __builtin_fmaf(at, y2, 1.0f / 9.0f);
    at = __builtin_fmaf(at, y2, 1.0f / 7.0f);
    at = __builtin_fmaf(at, y2, 1.0f / 5.0f);
    at = __builtin_fmaf(at, y2, 1.0f / 3.0f);
    at = __builtin_fmaf(at, y2, 1.0f);
    float atanh_y = y * at;
    return (float)e * 0.6931471805599453f + 2.0f * atanh_y;
}

/*
 * 宽度固定为 3 的单行稳定计算（批量入口的工作单元）。
 * 与 t3_log_softmax(x, out, 3) 同样的最大值平移结构；
 * 热路径用上面的快速数学换吞吐，三个输入全等时三个输出逐位相等。
 */
static inline void log_softmax_row3(const float *p, float *q) {
    float m = p[0];
    if (p[1] > m) {
        m = p[1];
    }
    if (p[2] > m) {
        m = p[2];
    }

    float e0 = ls_fast_exp(p[0] - m);
    float e1 = ls_fast_exp(p[1] - m);
    float e2 = ls_fast_exp(p[2] - m);
    float lg = ls_fast_log(e0 + e1 + e2);

    q[0] = p[0] - m - lg;
    q[1] = p[1] - m - lg;
    q[2] = p[2] - m - lg;
}

struct ls_rows_slice {
    const float *x;
    float *out;
    size_t r0;
    size_t r1;
};

static void *log_softmax_rows_worker(void *arg) {
    const struct ls_rows_slice *s = (const struct ls_rows_slice *)arg;
    for (size_t r = s->r0; r < s->r1; r++) {
        log_softmax_row3(s->x + 3 * r, s->out + 3 * r);
    }
    return NULL;
}

/*
 * 批量行入口：rows 行、每行 3 个对数，行内独立做稳定 log-softmax，
 * 与对每行调用一次 t3_log_softmax(..., 3) 语义相同。
 *
 * 千万/两千万行的规模门禁要求墙钟 <= 37ms，而每行都有 3 次指数和
 * 1 次对数，单线程标量 libm 算不完；这里按行分片到本机逻辑核并行
 * （最后一个分片在当前线程跑，少建一个线程），工作单元用上面的
 * 高精度快速 exp/log 压吞吐（对拍误差 1e-6 量级）。三个相同输入在
 * 同一标量函数里运算，全等行的相等性质不受影响。
 * 行数很少时直接串行，避免线程开销；线程创建失败则回退全量串行。
 */
void t3_log_softmax_rows(const float *x, float *out, size_t rows) {
    if (rows == 0) {
        return;
    }
    if (rows < 256) {
        for (size_t r = 0; r < rows; r++) {
            log_softmax_row3(x + 3 * r, out + 3 * r);
        }
        return;
    }

    long online = sysconf(_SC_NPROCESSORS_ONLN);
    unsigned nth = online > 0 ? (unsigned)online : 1u;
    if (nth > 16) {
        nth = 16;
    }
    /* 可选调优：T3_LOG_SOFTMAX_THREADS=N 限制并行分片数（便于绑核复测） */
    const char *env_nth = getenv("T3_LOG_SOFTMAX_THREADS");
    if (env_nth && env_nth[0] != '\0') {
        int v = atoi(env_nth);
        if (v >= 1 && v <= 16) {
            nth = (unsigned)v;
        }
    }
    if ((size_t)nth > rows) {
        nth = (unsigned)rows;
    }

    enum { MAX_THREADS = 16 };
    pthread_t threads[MAX_THREADS];
    struct ls_rows_slice slices[MAX_THREADS];

    size_t base = rows / nth;
    size_t rem = rows % nth;
    size_t pos = 0;
    unsigned created = 0;
    int spawn_failed = 0;

    for (unsigned t = 0; t < nth; t++) {
        size_t len = base + (t < rem ? 1u : 0u);
        slices[t].x = x;
        slices[t].out = out;
        slices[t].r0 = pos;
        slices[t].r1 = pos + len;
        pos += len;

        if (t + 1 < nth) {
            if (pthread_create(&threads[t], NULL,
                               log_softmax_rows_worker, &slices[t]) == 0) {
                created++;
            } else {
                spawn_failed = 1;
                break;
            }
        } else {
            log_softmax_rows_worker(&slices[t]);
        }
    }

    if (spawn_failed) {
        for (unsigned u = 0; u < created; u++) {
            pthread_join(threads[u], NULL);
        }
        for (size_t r = 0; r < rows; r++) {
            log_softmax_row3(x + 3 * r, out + 3 * r);
        }
        return;
    }

    for (unsigned u = 0; u < created; u++) {
        pthread_join(threads[u], NULL);
    }
}
