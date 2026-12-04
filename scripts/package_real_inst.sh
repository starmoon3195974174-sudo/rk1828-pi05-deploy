#!/bin/bash
# 打包 P=522 真实指令版三个模型供笔记本转换。各自独立 zip(均 <4GB), 板端本地校验。
set -e
SRC=/userdata/pi05-deploy/results
OUT=$SRC/dist_real_inst
PY=/userdata/pi05-deploy/venv/bin/python
mkdir -p "$OUT"
rm -f "$OUT"/pi05_*_P522.zip

# 先把真实指令版 golden K/V 拆成 npy(动作专家上卡验证要当输入用)
$PY - <<'PYEOF'
import numpy as np, os
ref = np.load('/userdata/pi05-deploy/real_image_20261127_162724/prefix_ref_inst/prefix_action_ref.npz')
d = '/userdata/pi05-deploy/results/action_step_inst'
for i in range(18):
    np.save(f'{d}/golden_k_layer{i}.npy', ref[f'layer{i}_k'].astype(np.float32))
    np.save(f'{d}/golden_v_layer{i}.npy', ref[f'layer{i}_v'].astype(np.float32))
print('golden K/V 已拆到 action_step_inst/')
PYEOF

pack() {  # $1=子目录(相对SRC) $2=zip名
  $PY - "$SRC" "$1" "$OUT/$2" <<'PYEOF'
import zipfile, os, sys, hashlib
src, d, out = sys.argv[1:4]
with zipfile.ZipFile(out, 'w', zipfile.ZIP_STORED) as z:
    for root, _, files in os.walk(os.path.join(src, d)):
        for f in sorted(files):
            full = os.path.join(root, f)
            z.write(full, os.path.relpath(full, src))
with zipfile.ZipFile(out) as z:
    bad = z.testzip(); assert bad is None, f'损坏: {bad}'
print(f'OK {out} {os.path.getsize(out)/1e9:.2f} GB sha256={hashlib.sha256(open(out,"rb").read()).hexdigest()}')
PYEOF
}

cat > $SRC/prefix_full_inst/CONVERT_README.md <<'EOF'
# P=522 真实指令版前缀转换(每块各一次, fp16 + core8)
python convert_onnx_to_rknn.py --onnx prefix_chunk_a.onnx --out . --dtype float16 --core-num 8
python convert_onnx_to_rknn.py --onnx prefix_chunk_b.onnx --out . --dtype float16 --core-num 8
差异 vs P=516 版: 前缀长度 522(512视觉+10文本), RoPE 常量表 522; golden 对应真实指令+真实图像。
EOF
cat > $SRC/action_step_inst/CONVERT_README.md <<'EOF'
# P=522 动作专家转换(fp16 + core8)
python convert_onnx_to_rknn.py --onnx action_step.onnx --out . --dtype float16 --core-num 8
差异: 前缀 K/V 输入长度 522, RoPE offset=522。
板端验证: golden_k/v_layer0..17.npy 为本包输入, golden_velocity.npy 为比较基准。
EOF

echo '== 1/3 前缀A(P522) =='
pack prefix_full_inst/chunk_a pi05_prefix_chunk_a_P522.zip
echo '== 2/3 前缀B(P522) =='
pack prefix_full_inst/chunk_b pi05_prefix_chunk_b_P522.zip
echo '== 3/3 动作专家(P522) =='
pack action_step_inst pi05_action_step_P522.zip

echo '== 前缀块的输入/golden(单独小包, 上卡对拍用) =='
$PY - <<'PYEOF'
import zipfile, os, hashlib
src = '/userdata/pi05-deploy/results'
out = '/userdata/pi05-deploy/results/dist_real_inst/pi05_prefix_goldens_P522.zip'
with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as z:
    for f in ['input0.npy', 'hidden_mid.npy', 'meta.json', 'CONVERT_README.md']:
        z.write(f'{src}/prefix_full_inst/{f}', f'prefix_goldens/{f}')
    for i in range(18):
        for kv in ('k', 'v'):
            z.write(f'{src}/prefix_full_inst/golden_{kv}_layer{i}.npy', f'prefix_goldens/golden_{kv}_layer{i}.npy')
print('OK', out, f'{os.path.getsize(out)/1e6:.0f}MB', hashlib.sha256(open(out,'rb').read()).hexdigest())
PYEOF
ls -la $OUT/
