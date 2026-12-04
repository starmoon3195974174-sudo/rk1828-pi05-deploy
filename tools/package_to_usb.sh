#!/bin/bash
# 打包到 U盘(FAT32 单文件 <4GB): 前缀两块各一个 zip + 动作专家一个 zip。
# 全部 ZIP_STORED(浮点数据压缩无意义), 写完逐字节校验。
set -e
USB=/media/linaro/00CA-9F08
SRC=/userdata/pi05-deploy/results
PY=/userdata/pi05-deploy/venv/bin/python

[ -d "$USB" ] || { echo "U盘未挂载: $USB"; exit 1; }
df -h "$USB" | tail -1

pack() {  # $1=源目录(相对 $SRC) $2=zip名 $3=附加文件(空格分隔, 相对 $SRC)
  local dir="$1" name="$2"; shift 2
  $PY - "$SRC" "$dir" "$USB/$name" "$@" <<'PYEOF'
import zipfile, os, sys
src, d, out = sys.argv[1], sys.argv[2], sys.argv[3]
extra = sys.argv[4:]
with zipfile.ZipFile(out, 'w', zipfile.ZIP_STORED) as z:
    for root, _, files in os.walk(os.path.join(src, d)):
        for f in sorted(files):
            full = os.path.join(root, f)
            z.write(full, os.path.relpath(full, src))
    for e in extra:
        z.write(os.path.join(src, e), e)
print('写入:', out, f'{os.path.getsize(out)/1e9:.2f} GB')
with zipfile.ZipFile(out) as z:
    bad = z.testzip()
    assert bad is None, f'zip 损坏: {bad}'
print('校验: OK')
PYEOF
}

echo "== 1/3 前缀 chunk A =="
pack prefix_full/chunk_a pi05_prefix_chunk_a_convert.zip \
     prefix_full/input0.npy prefix_full/hidden_mid.npy prefix_full/meta.json prefix_full/CONVERT_README.md
# chunk A 的 golden(层0-8)在 prefix_full/ 下
$PY - <<'PYEOF'
import zipfile, os
src = '/userdata/pi05-deploy/results'
out = '/media/linaro/00CA-9F08/pi05_prefix_chunk_a_convert.zip'
with zipfile.ZipFile(out, 'a', zipfile.ZIP_STORED) as z:
    for i in range(9):
        for kv in ('k', 'v'):
            f = f'prefix_full/golden_{kv}_layer{i}.npy'
            z.write(os.path.join(src, f), f)
print('chunk A golden 已追加')
with zipfile.ZipFile(out) as z:
    assert z.testzip() is None
print('校验: OK')
PYEOF

echo "== 2/3 前缀 chunk B =="
pack prefix_full/chunk_b pi05_prefix_chunk_b_convert.zip \
     prefix_full/hidden_mid.npy prefix_full/CONVERT_README.md
$PY - <<'PYEOF'
import zipfile, os
src = '/userdata/pi05-deploy/results'
out = '/media/linaro/00CA-9F08/pi05_prefix_chunk_b_convert.zip'
with zipfile.ZipFile(out, 'a', zipfile.ZIP_STORED) as z:
    for i in range(9, 18):
        for kv in ('k', 'v'):
            f = f'prefix_full/golden_{kv}_layer{i}.npy'
            z.write(os.path.join(src, f), f)
print('chunk B golden 已追加')
with zipfile.ZipFile(out) as z:
    assert z.testzip() is None
print('校验: OK')
PYEOF

echo "== 3/3 动作专家单步 =="
pack action_step pi05_action_step_convert.zip

echo; echo "== U盘内容 =="
ls -la $USB/*.zip
sha256sum $USB/pi05_prefix_chunk_a_convert.zip $USB/pi05_prefix_chunk_b_convert.zip $USB/pi05_action_step_convert.zip
echo '全部完成'
