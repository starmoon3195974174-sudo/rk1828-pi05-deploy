#!/bin/bash
# 从干净的重导目录打包三个转换包到 /userdata(不碰 U盘), 逐字节校验 + SHA256。
set -e
SRC=/userdata/pi05-deploy/results
OUT=$SRC/dist
PY=/userdata/pi05-deploy/venv/bin/python
mkdir -p "$OUT"
rm -f "$OUT"/pi05_*.zip  # 只清理本脚本自己产物的旧版本

pack() {  # $1=子目录 $2=zip名; 其余=附加文件
  local dir="$1" name="$2"; shift 2
  $PY - "$SRC" "$dir" "$OUT/$name" "$@" <<'PYEOF'
import zipfile, os, sys, hashlib
src, d, out = sys.argv[1], sys.argv[2], sys.argv[3]
extra = sys.argv[4:]
with zipfile.ZipFile(out, 'w', zipfile.ZIP_STORED) as z:
    for root, _, files in os.walk(os.path.join(src, d)):
        for f in sorted(files):
            full = os.path.join(root, f)
            z.write(full, os.path.relpath(full, src))
    for e in extra:
        z.write(os.path.join(src, e), e)
with zipfile.ZipFile(out) as z:
    bad = z.testzip()
    assert bad is None, f'zip 损坏: {bad}'
h = hashlib.sha256(open(out, 'rb').read()).hexdigest()
print(f'OK {out}  {os.path.getsize(out)/1e9:.2f} GB  sha256={h}')
PYEOF
}

echo '== 1/3 chunk A =='
pack prefix_full/chunk_a pi05_prefix_chunk_a_convert.zip \
     prefix_full/input0.npy prefix_full/hidden_mid.npy prefix_full/meta.json prefix_full/CONVERT_README.md \
     $(for i in $(seq 0 8); do printf 'prefix_full/golden_k_layer%d.npy prefix_full/golden_v_layer%d.npy ' $i $i; done)

echo '== 2/3 chunk B =='
pack prefix_full/chunk_b pi05_prefix_chunk_b_convert.zip \
     prefix_full/hidden_mid.npy prefix_full/CONVERT_README.md \
     $(for i in $(seq 9 17); do printf 'prefix_full/golden_k_layer%d.npy prefix_full/golden_v_layer%d.npy ' $i $i; done)

echo '== 3/3 动作专家 =='
pack action_step pi05_action_step_convert.zip

echo '== 完成 =='
ls -la "$OUT"
