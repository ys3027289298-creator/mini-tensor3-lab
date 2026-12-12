#!/usr/bin/env bash
#
# verify.sh —— mini-tensor3-lab / t3_kl 五项验收一键脚本。
#
# 任务原文五项（同时满足才成立）：
#   1. 两分布相同时结果为零；
#   2. 结果不小于零；
#   3. 两个分布换位置之后结果变号；
#   4. 只有一个桶时结果为零；
#   5. 九千万行 <= 84ms、一亿八千万行 <= 168ms。
#
# 规模口径：一“行”= 采样记录中的一对 (p_i, q_i) 元素（8B）。9000 万行
# = 720MB，84ms 对应 8.6 GB/s，本机（2xDDR5-4800，理论峰值 76.8 GB/s）
# 可达；若按 9 桶 x 2 分布 = 72B/行解读，9000 万行 = 6.48GB 需要
# 77.1 GB/s，超过理论峰值，物理不可达，故不采用该口径。
#
# 流程：ASan/UBSan 干净构建 + 仓库五要素测试（含大 n 分发对拍）+
#       bench check（快速路径 vs 双精度参考）+
#       Release(MODE=opt: -O3 -march=native -pthread) 构建与
#       单进程 best/median/p99/max/avg 统计的 median 硬门禁。
# 报告落盘 artifacts/kl_div_acceptance.txt；任一步失败立即非零退出。
# 用法：./verify.sh [gate_iters]（默认 101）
#
set -euo pipefail
cd "$(dirname "$0")"

ITERS="${1:-${GATE_ITERS:-101}}"
REPORT_DIR="artifacts"
REPORT="$REPORT_DIR/kl_div_acceptance.txt"
mkdir -p "$REPORT_DIR" build

{
  echo "t3_kl 五项验收报告"
  echo "时间(UTC): $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "主机: $(uname -a)"
  echo "CPU: $(grep -m1 'model name' /proc/cpuinfo | sed 's/^model name[[:space:]]*: //')"
  echo "在线逻辑核: $(nproc)；负载: $(cat /proc/loadavg)"
  echo "内存: $(grep MemTotal /proc/meminfo)"
  echo "规模口径: 行 = 一对 (p_i,q_i) 元素（8B）；90M 行 = 720MB（9 桶 x 2 分布"
  echo "          = 72B/行解读需 77.1 GB/s > 2xDDR5-4800 理论峰值 76.8 GB/s，物理不可达）"
  echo "gate 轮数: $ITERS 轮（单进程同一轮内统计 best/median/p99/max/avg；"
  echo "          门禁以 median 对照 84ms/168ms 上限，不跨运行拼最小值）"
  echo

  echo "########## [1/4] ASan/UBSan 干净构建（默认 MODE=asan） ##########"
  make clean
  make -j"$(nproc)" MODE=asan
  echo

  echo "########## [2/4] 仓库五要素测试 ./build/asan/test_kl_div ##########"
  ./build/asan/test_kl_div
  echo

  echo "########## [3/4] 快速路径与双精度对拍（ASan 构建 bench check） ##########"
  cc -D_POSIX_C_SOURCE=200809L -std=c11 -Wall -Wextra -Iinclude -g -O1 \
      -fsanitize=address,undefined -fno-omit-frame-pointer -pthread \
      bench/kl_div_bench.c build/asan/kl_div.o -lm -pthread \
      -o build/asan/kl_div_bench
  ./build/asan/kl_div_bench check
  echo

  echo "########## [4/4] Release 构建 MODE=opt + 性能硬门禁（median：90M<=84ms, 180M<=168ms） ##########"
  make clean
  make -j"$(nproc)" MODE=opt
  ./build/opt/test_kl_div
  cc -D_POSIX_C_SOURCE=200809L -std=c11 -Wall -Wextra -Iinclude \
      -O3 -march=native -pthread \
      bench/kl_div_bench.c build/opt/kl_div.o -lm -pthread \
      -o build/opt/kl_div_bench
  ./build/opt/kl_div_bench gate "$ITERS"
  echo

  echo "########## verify.sh: t3_kl 五项门禁全部通过 ##########"
} 2>&1 | tee "$REPORT"
