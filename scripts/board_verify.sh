#!/bin/bash
# RK1828 板端核验脚本 —— 纯只读,不安装/升级/修改任何东西。
# 用法: bash board_verify.sh [日志目录]
#   默认日志: $HOME/board_verify_YYYYMMDD_HHMMSS.log
# 每个小节都有标题,失败命令会原样记录错误,不影响后续小节。

LOG_DIR="${1:-$HOME}"
LOG="$LOG_DIR/board_verify_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee "$LOG") 2>&1

sec() { echo; echo "================ $1 ================"; }

sec "0. 身份与环境"
whoami; id; echo "HOME=$HOME"; date

sec "1. 系统与内核"
cat /etc/os-release | head -4; uname -a
grep -c processor /proc/cpuinfo; grep 'CPU part' /proc/cpuinfo | sort | uniq -c

sec "2. 内存/swap/磁盘"
free -h; swapon --show || true
df -h | grep -vE 'tmpfs|devtmpfs|overlay'

sec "3. 双卡 PCIe 与驱动"
lspci -nn | grep -iE '1d87|rockchip' || echo 'lspci 不可用或无输出'
cat /proc/bus/pci/devices | grep -i 1d87 || true
lsmod | grep -iE 'rkep|rknn' || echo '无相关模块'
ls /sys/class/pcie-rkep/ 2>/dev/null || echo '无 /sys/class/pcie-rkep'
ls /dev/ | grep -iE 'rkep|rknpu|1828' || echo '无专用设备节点'

sec "4. rknn3.service 真实状态"
systemctl is-active rknn3.service
systemctl is-enabled rknn3.service
systemctl status rknn3.service --no-pager | head -15
echo '--- 代理进程 ---'
pgrep -af 'rknn3|rkep' | grep -v grep || echo '无 rknn3 相关进程'

sec "5. rknn-smi 双卡识别"
which rknn-smi && rknn-smi info 2>&1 | head -50 || echo 'rknn-smi 不在 PATH 或执行失败'

sec "6. Runtime/代理/包版本"
ldconfig -p | grep -iE 'rknn|rkep'
for f in $(ldconfig -p | grep -oE '/[^ ]*librknn[a-z0-9_]*\.so[^ ]*' | sort -u); do
  echo "-- $f -> $(readlink -f "$f")"
  strings "$(readlink -f "$f")" 2>/dev/null | grep -iE 'rknn.{0,20}version|version.{0,10}[0-9]+\.[0-9]+\.[0-9]+' | head -3
done
echo '--- 代理/工具二进制 ---'
which rknn3_transfer_proxy rknn3_startup rknn3_llm_cli rknn3_model_test 2>/dev/null
echo '--- deb 包 ---'
dpkg -l 2>/dev/null | grep -iE 'rknn|rkep|1828' || echo '无 rknn 相关 deb 包'

sec "7. 开发头文件"
for h in /usr/include/rknn3_api.h /usr/include/rknn/rknn3_api.h /usr/include/rknn3/rknn3_api.h /usr/include/rknn_api.h /usr/local/include/rknn3_api.h; do
  [ -f "$h" ] && echo "FOUND: $h" || echo "missing: $h"
done
find /usr/include /usr/local/include -maxdepth 3 -iname '*rknn*' 2>/dev/null | head -10

sec "8. /userdata 空间/权限/内容"
ls -ld /userdata
touch /userdata/.write_test_$$ && echo '/userdata 可写' && rm -f /userdata/.write_test_$$ || echo '/userdata 不可写'
ls /userdata/
echo '--- 已有模型/示例/SDK ---'
find /userdata -maxdepth 4 \( -iname '*.rknn' -o -iname '*.safetensors' -o -iname '*rknn3*' -o -iname '*开发资料*' \) 2>/dev/null | head -40

sec "9. 构建工具链"
gcc --version | head -1; g++ --version | head -1
make --version 2>/dev/null | head -1 || echo 'make 未装'
cmake --version 2>/dev/null | head -1 || echo 'cmake 未装'
pkg-config --version 2>/dev/null || echo 'pkg-config 未装'
source $HOME/.cargo/env 2>/dev/null; cargo --version; rustc --version
python3 --version; python3 -m pip --version 2>&1 | head -1
python3 -m venv --help >/dev/null 2>&1 && echo 'venv 可用' || echo 'venv 不可用'
ldconfig -p | grep -i openblas || echo 'OpenBLAS 未装'

echo; echo "================ 核验完成: $LOG ================"
