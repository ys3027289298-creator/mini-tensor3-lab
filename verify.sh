#!/usr/bin/env bash
#
# verify.sh —— mini-tensor3-lab / t3_log_softmax 五项门禁一键验收。
#
# 任务原文五项（同时满足才成立）：
#   1. 输入到一百时不溢出；
#   2. 三个对数全相同时输出彼此相等；
#   3. 每个输出都不大于零；
#   4. exp(输出) 加起来等于一（log-softmax 的归一不变量）；
#   5. 一千万行与两千万行两档耗时都不超过 37 ms。
#
# 流程：ASan/UBSan 干净构建 + 仓库自带测试（含新增性质断言）+
#       百万行批量性质/对拍（ASan 构建的 bench check）+
#       Release(MODE=opt: -O3 -march=native，批量入口按核并行) 构建与
#       best-of-N 性能硬门禁。
# 报告落盘 artifacts/log_softmax_acceptance.txt；任一步失败立即非零退出。
# 用法：./verify.sh [gate_iters]（默认 51）
#
set -euo pipefail
cd "$(dirname "$0")"

ITERS="${1:-${GATE_ITERS:-51}}"
REPORT_DIR="artifacts"
REPORT="$REPORT_DIR/log_softmax_acceptance.txt"
mkdir -p "$REPORT_DIR" build

{
  echo "t3_log_softmax 五项验收报告"
  echo "时间(UTC): $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "主机: $(uname -a)"
  echo "CPU: $(grep -m1 'model name' /proc/cpuinfo | sed 's/^model name[[:space:]]*: //')"
  echo "在线逻辑核: $(nproc)；负载: $(cat /proc/loadavg)"
  echo "gate 轮数: best-of-${ITERS}（单进程内多轮取最小，另打印 avg）"
  echo

  echo "########## [1/4] ASan/UBSan 干净构建（默认 MODE=asan） ##########"
  make clean
  make -j"$(nproc)" MODE=asan
  echo

  echo "########## [2/4] 仓库测试 ./build/asan/test_log_softmax ##########"
  ./build/asan/test_log_softmax
  echo

  echo "########## [3/4] 批量入口性质与参考对拍（ASan 构建 bench check） ##########"
  cc -D_POSIX_C_SOURCE=200809L -std=c11 -Wall -Wextra -Iinclude -g -O1 \
      -fsanitize=address,undefined -fno-omit-frame-pointer -pthread \
      bench/log_softmax_bench.c build/asan/log_softmax.o -lm -pthread \
      -o build/asan/log_softmax_bench
  ./build/asan/log_softmax_bench check
  echo

  echo "########## [4/4] Release 构建 MODE=opt + 性能硬门禁（两档 <= 37ms） ##########"
  make clean
  make -j"$(nproc)" MODE=opt
  cc -D_POSIX_C_SOURCE=200809L -std=c11 -Wall -Wextra -Iinclude \
      -O3 -march=native -pthread \
      bench/log_softmax_bench.c build/opt/log_softmax.o -lm -pthread \
      -o build/opt/log_softmax_bench
  ./build/opt/log_softmax_bench gate "$ITERS"
  echo

  echo "########## verify.sh: t3_log_softmax 五项门禁全部通过 ##########"
} 2>&1 | tee "$REPORT"
