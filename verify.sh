#!/usr/bin/env bash
#
# verify.sh —— mini-tensor3-lab / t3_huber（平滑误差 / Huber）五项门禁一键验收。
#
# 任务原文五项（同时满足才成立）：
#   1. 误差正好等于阈值时，二次支与线性支结果相等（d == delta 处连续）；
#   2. 误差在一以内时，结果等于平方的一半（d <= 1, delta=1 -> 0.5*d^2）；
#   3. 误差为十时，结果在九与十之间（d=10, delta=1 -> 9.5）；
#   4. 两批完全相同时结果为零；
#   5. 一千二百万与两千四百万两档规模，耗时都不超过 27 ms。
#
# 流程：ASan/UBSan 干净构建 + 仓库测试（含五项断言与 200 组随机对拍）+
#       ASan bench check（41 项性质/30 万随机 double 对拍/翻倍一致性）+
#       Release(MODE=opt: -O3 -march=native) 仓库测试 +
#       best-of-N 性能硬门禁（12M/24M <= 27ms），另附保守 -O2 口径复测。
# 报告落盘 artifacts/huber_acceptance.txt；任一步失败立即非零退出。
# 用法：./verify.sh [gate_iters]（默认 51）
#
set -euo pipefail
cd "$(dirname "$0")"

ITERS="${1:-${GATE_ITERS:-51}}"
REPORT_DIR="artifacts"
REPORT="$REPORT_DIR/huber_acceptance.txt"
mkdir -p "$REPORT_DIR" build

{
  echo "t3_huber 平滑误差五项验收报告"
  echo "时间(UTC): $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "主机: $(uname -a)"
  echo "CPU: $(grep -m1 'model name' /proc/cpuinfo | sed 's/^model name[[:space:]]*: //')"
  echo "编译器: $(gcc --version | head -1)"
  echo "在线逻辑核: $(nproc)；负载: $(cat /proc/loadavg)"
  echo "gate 轮数: best-of-${ITERS}（单进程内多轮取最小，另打印 med/avg/max）"
  echo "题面五项: 阈值处两支相等 / d<=1 等于平方一半 / d=10 在(9,10) / 相同批次为零 / 12M+24M<=27ms"
  echo

  echo "########## [1/5] ASan/UBSan 干净构建 + 仓库测试 ##########"
  make clean
  make -j"$(nproc)" MODE=asan build/asan/test_huber
  ./build/asan/test_huber
  echo

  echo "########## [2/5] ASan/UBSan bench check（五项性质 + 随机对拍） ##########"
  cc -D_POSIX_C_SOURCE=200809L -std=c11 -Wall -Wextra -Iinclude -g -O1 \
      -fsanitize=address,undefined -fno-omit-frame-pointer \
      bench/huber_bench.c src/huber.c -lm -o build/asan/huber_bench
  ./build/asan/huber_bench check
  echo

  echo "########## [3/5] Release 构建 MODE=opt（-O3 -march=native）+ 仓库测试 ##########"
  make clean
  make -j"$(nproc)" MODE=opt build/opt/test_huber
  ./build/opt/test_huber
  echo

  echo "########## [4/5] Release -O3 -march=native 性能硬门禁（两档 <= 27ms） ##########"
  cc -D_POSIX_C_SOURCE=200809L -std=c11 -Wall -Wextra -Iinclude \
      -O3 -march=native \
      bench/huber_bench.c src/huber.c -lm -o build/opt/huber_bench
  ./build/opt/huber_bench gate "$ITERS"
  echo

  echo "########## [5/5] 保守 -O2（x86-64 基线 SSE2）口径复测 best-of-31 ##########"
  cc -D_POSIX_C_SOURCE=200809L -std=c11 -Wall -Wextra -Iinclude -O2 \
      bench/huber_bench.c src/huber.c -lm -o build/huber_bench_o2
  ./build/huber_bench_o2 gate 31
  echo

  echo "########## verify.sh: t3_huber 五项门禁全部通过 ##########"
} 2>&1 | tee "$REPORT"
