#!/bin/bash
# 下载 PI0.5 LIBERO checkpoint 到 /userdata/pi05-deploy/models/pi05_libero_base
# 源: lerobot/pi05_libero_base (HuggingFace, 走 hf-mirror 镜像)
# 另: OpenPI 的 norm_stats.json (googleapis, 不通则跳过并标注)
# 用法: bash download_pi05_checkpoint.sh [日志目录]
LOG_DIR="${1:-/userdata/pi05-deploy/logs}"
LOG="$LOG_DIR/download_ckpt_$(date +%Y%m%d_%H%M%S).log"
mkdir -p "$LOG_DIR"
exec > >(tee "$LOG") 2>&1

PROJ=/userdata/pi05-deploy
MODEL_DIR=$PROJ/models/pi05_libero_base
source $PROJ/venv/bin/activate
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_CACHE=$PROJ/cache/hf

sec() { echo; echo "===== $1 ====="; }

sec "0. 准备"
df -h /userdata | tail -1
python -m pip install -q -U "huggingface_hub[cli]" || \
  python -m pip install -q -i https://pypi.tuna.tsinghua.edu.cn/simple -U "huggingface_hub[cli]"
hf version

sec "1. 下载 lerobot/pi05_libero_base"
mkdir -p "$MODEL_DIR"
hf download lerobot/pi05_libero_base \
  --local-dir "$MODEL_DIR"

sec "2. 清单与体积"
ls -la "$MODEL_DIR"
du -sh "$MODEL_DIR"

sec "3. norm_stats.json (OpenPI 官方 LIBERO 归一化统计)"
curl -fL --connect-timeout 15 \
  https://storage.googleapis.com/openpi-assets/checkpoints/pi05_libero/assets/physical-intelligence/libero/norm_stats.json \
  -o "$MODEL_DIR/norm_stats.json" \
  && echo "norm_stats OK" \
  || echo "norm_stats 下载失败(googleapis 可能不通), 稍后另行处理"

sec "4. 完整性速查"
python - <<'EOF'
import json, os
d = "/userdata/pi05-deploy/models/pi05_libero_base"
for f in ["model.safetensors", "config.json"]:
    p = os.path.join(d, f)
    print(f, "存在" if os.path.exists(p) else "缺失",
          os.path.getsize(p) if os.path.exists(p) else "")
try:
    cfg = json.load(open(os.path.join(d, "config.json")))
    print("config 键:", sorted(cfg.keys())[:12])
except Exception as e:
    print("config.json 解析失败:", e)
EOF

echo; echo "===== 下载流程结束: $LOG ====="
