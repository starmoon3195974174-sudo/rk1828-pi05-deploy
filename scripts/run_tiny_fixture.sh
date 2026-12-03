#!/bin/bash
# 里程碑 B: ApxInf cpu_pi05 tiny fixture 测试(28KB 随机权重 + PyTorch golden)。
# 不加载真实模型, 不需要网络, 验证 CPU 参考实现在本板的正确性。
# 用法: bash run_tiny_fixture.sh [日志目录]
LOG_DIR="${1:-$HOME}"
LOG="$LOG_DIR/tiny_fixture_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee "$LOG") 2>&1

PROJ=/userdata/pi05-deploy
APXINF=/home/linaro/.cline/data/workspaces/chat/apxinf
export CARGO_TARGET_DIR=$PROJ/build/cargo-target
export PATH="$HOME/.cargo/bin:$PATH"
# 系统已装 openblas 后带上; 不装则串行 fallback(慢但结果一致)
FEATURES="--features openblas"
ldconfig -p | grep -q openblas || FEATURES=""
echo "features: ${FEATURES:-none(串行fallback)}"

cd "$APXINF"
echo "== cargo test -p apxinf-cpu --lib $FEATURES =="
cargo test -p apxinf-cpu --lib $FEATURES 2>&1 | tail -8
echo "== cargo test -p apxinf-model --lib cpu_pi05:: $FEATURES =="
cargo test -p apxinf-model --lib cpu_pi05:: $FEATURES 2>&1 | tail -8
echo "== cargo test -p apxinf-model --test cpu_pi05 $FEATURES =="
cargo test -p apxinf-model --test cpu_pi05 $FEATURES 2>&1 | tail -12

echo; echo "================ tiny fixture 测试完成: $LOG ================"
