#!/bin/bash
# 逐个拷贝到 U盘并即时校验; 任何一个哈希不符立即停止。
set -e
USB=/media/linaro/00CA-9F08
D=/userdata/pi05-deploy/results/dist

declare -A WANT=(
  [pi05_prefix_chunk_a_convert.zip]=91b5a3e23679e2e5379aaad4384c97eb0be2fc4bca937d4581bb8c4cdd069333
  [pi05_prefix_chunk_b_convert.zip]=5067ea91c370235fc2e352c931b72b957efc87c0c7b374a12bb80408a0c5094b
  [pi05_action_step_convert.zip]=39cd4b7de113fb23e40f20d2b7455a3f3e59a3531c513a6578e7254f6c06e871
)

for f in pi05_prefix_chunk_a_convert.zip pi05_prefix_chunk_b_convert.zip pi05_action_step_convert.zip; do
  echo "===== $f ====="
  echo "[$(date +%H:%M:%S)] 拷贝中..."
  cp "$D/$f" "$USB/$f"
  sync
  echo "[$(date +%H:%M:%S)] 校验中..."
  got=$(sha256sum "$USB/$f" | awk '{print $1}')
  if [ "$got" = "${WANT[$f]}" ]; then
    echo "[$(date +%H:%M:%S)] ✅ $f 校验通过"
  else
    echo "[$(date +%H:%M:%S)] ❌ $f 校验失败!"
    echo "  期望: ${WANT[$f]}"
    echo "  实际: $got"
    echo "已停止, 后续包不再拷贝。"
    exit 1
  fi
done
echo "===== 三个包全部校验通过 ====="
