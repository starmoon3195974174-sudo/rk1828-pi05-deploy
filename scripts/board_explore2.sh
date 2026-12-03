#!/bin/bash
# 板端探查第二轮: rknn-smi / 厂商目录 / SDK头文件 / 现成模型。
# 只读。用法: bash board_explore2.sh [日志目录]
LOG_DIR="${1:-$HOME}"
LOG="$LOG_DIR/board_explore2_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee "$LOG") 2>&1

sec() { echo; echo "================ $1 ================"; }

sec "1. rknn-smi 各种调用"
echo '--- 裸 rknn-smi ---'; rknn-smi 2>&1 | head -40
echo '--- rknn-smi info ---'; rknn-smi info 2>&1 | head -40
echo '--- rknn-smi -h ---'; rknn-smi -h 2>&1 | head -20

sec "2. /userdata/rknn 结构"
ls -la /userdata/rknn/
echo '--- 两层 ---'
find /userdata/rknn -maxdepth 2 2>/dev/null | head -60

sec "3. 找 .rknn 模型 / 头文件 / 示例源码"
echo '--- .rknn 模型 ---'
find /userdata -iname '*.rknn' 2>/dev/null | head -20
echo '--- rknn3 头文件 ---'
find /userdata /usr/local /opt -iname 'rknn3*.h' -o -iname 'rknn_api*.h' 2>/dev/null | head -20
echo '--- 示例源码 (c/cpp/py) ---'
find /userdata/rknn -maxdepth 5 \( -iname '*.c' -o -iname '*.cc' -o -iname '*.cpp' -o -iname '*.py' \) 2>/dev/null | head -30

sec "4. aicp_test_aarch64"
ls -la /userdata/aicp_test_aarch64/ 2>/dev/null | head -20
file /userdata/aicp_test_aarch64 2>/dev/null

sec "5. 依赖确认"
dpkg -l | grep -iE 'libopenblas|python3-pip|cmake' | head -5
python3 -m pip --version
cmake --version | head -1

sec "6. rockchip-test(可能含 NPU 测试)"
ls /userdata/rockchip-test/ 2>/dev/null | head -20
find /userdata/rockchip-test -maxdepth 2 -iname '*npu*' -o -maxdepth 2 -iname '*rknn*' 2>/dev/null | head -10

echo; echo "================ 完成: $LOG ================"
