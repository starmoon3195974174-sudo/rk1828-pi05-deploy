#!/bin/bash
# 板端推理开发环境搭建: venv + maturin + ApxInf CPU(openblas) wheel。
# 全部产物落在 /userdata/pi05-deploy, 不占根分区。
# 用法: bash setup_board_env.sh [日志目录]
# 幂等: 已存在的目录/venv 会复用; 已装包 pip 会跳过。
set -e
LOG_DIR="${1:-$HOME}"
LOG="$LOG_DIR/setup_env_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee "$LOG") 2>&1

PROJ=/userdata/pi05-deploy
APXINF=/home/linaro/.cline/data/workspaces/chat/apxinf
VENV=$PROJ/venv
export CARGO_TARGET_DIR=$PROJ/build/cargo-target
export PIP_CACHE_DIR=$PROJ/cache/pip
export PATH="$HOME/.cargo/bin:$PATH"

sec() { echo; echo "================ $1 ================"; }

sec "0. 前置检查"
[ -w "$PROJ" ] || { echo "FATAL: $PROJ 不可写"; exit 1; }
python3 -m venv --help >/dev/null || { echo "FATAL: venv 不可用"; exit 1; }
ls /usr/lib/aarch64-linux-gnu/libopenblas.so* || { echo "FATAL: 无 openblas"; exit 1; }
df -h /userdata | tail -1

sec "1. 项目目录结构"
mkdir -p $PROJ/{build,cache/pip,models,logs,results}
ls -la $PROJ/

sec "2. Python venv"
# 本机缺 python3.10-venv(ensurepip 不完整), 用 --without-pip + get-pip.py 绕过, 无需 sudo
if [ ! -f "$VENV/bin/activate" ]; then
  rm -rf "$VENV"
  python3 -m venv --without-pip "$VENV"
fi
source "$VENV/bin/activate"
python --version
if ! python -m pip --version >/dev/null 2>&1; then
  echo "bootstrap pip via get-pip.py"
  curl -fsSL https://bootstrap.pypa.io/get-pip.py -o /tmp/get-pip.py \
    || curl -fsSL https://ghfast.top/https://bootstrap.pypa.io/get-pip.py -o /tmp/get-pip.py
  python /tmp/get-pip.py
fi
python -m pip --version

sec "3. 安装 maturin"
python -m pip install maturin || python -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple maturin
maturin --version

sec "4. 构建 apxinf_py (release, openblas, 无 CUDA)"
echo "CARGO_TARGET_DIR=$CARGO_TARGET_DIR"
# 系统缺 libpython3.10.so 开发符号链接(无 sudo 安装 libpython3.10-dev 时),
# 用用户目录里的符号链接补齐链接路径。
mkdir -p $PROJ/lib
[ -e $PROJ/lib/libpython3.10.so ] || ln -sf /usr/lib/aarch64-linux-gnu/libpython3.10.so.1.0 $PROJ/lib/libpython3.10.so
export LIBRARY_PATH="$PROJ/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
export LD_LIBRARY_PATH="$PROJ/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
cd "$APXINF"
maturin build --release --features openblas --auditwheel skip -m crates/apxinf-py/Cargo.toml 2>&1 | tail -25
ls -la $CARGO_TARGET_DIR/wheels/ 2>/dev/null

sec "5. 安装 wheel 与 python 前端"
python -m pip install --force-reinstall $CARGO_TARGET_DIR/wheels/apxinf_py-*.whl
python -m pip install -e "python/apxinf[serving]" || pip install -i https://pypi.tuna.tsinghua.edu.cn/simple -e "python/apxinf[serving]"

sec "6. 导入验证"
python -c 'import apxinf_py; print("apxinf_py", apxinf_py.__version__)'
python -c 'from apxinf import AutoPolicy; print("AutoPolicy OK")'

echo; echo "================ 环境搭建完成: $LOG ================"
