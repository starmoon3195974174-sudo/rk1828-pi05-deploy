#!/bin/bash
# 打包前缀两块(子目录完整保留) + 输入/golden + 说明, 并按 FAT32 安全分卷(3.5GB)。
set -e
D=/userdata/pi05-deploy/results/prefix_full
OUT=/userdata/pi05-deploy/results/pi05_prefix_chunks_for_convert.zip
cd "$D"

cat > CONVERT_README.md <<'EOF'
# PI0.5 前缀 LM 两块转换说明

目录结构(相对路径必须保留, 外部数据与 .onnx 同目录):
  chunk_a/prefix_chunk_a.onnx + _Constant_*(层0-8, 输入 prefix_in [516,2048], 输出 hidden_mid + k/v_layer0..8)
  chunk_b/prefix_chunk_b.onnx + _Constant_*(层9-17, 输入 hidden_mid [516,2048], 输出 k/v_layer9..17)

转换(每块各一次, 在 chunk 目录内执行):
  python convert_onnx_to_rknn.py --onnx prefix_chunk_a.onnx --out . --dtype float16 --core-num 8
  python convert_onnx_to_rknn.py --onnx prefix_chunk_b.onnx --out . --dtype float16 --core-num 8

板端验证(卡0):
  cd chunk_a && rknn3_model_test prefix_chunk_a.rknn prefix_chunk_a.weight 0xff ../input0.npy \
    "../hidden_mid.npy#golden_k_layer0.npy#golden_v_layer0.npy#...#golden_v_layer8.npy" 0 1
  cd chunk_b && rknn3_model_test prefix_chunk_b.rknn prefix_chunk_b.weight 0xff ../hidden_mid.npy \
    "golden_k_layer9.npy#golden_v_layer9.npy#...#golden_v_layer17.npy" 0 1
  (chunk B 输入也可用 chunk A 上卡实测的 hidden_mid 输出, 记为链路误差两种口径)

ORT 基线(板端已验): 36 路 K/V 最坏 rel_l2 = 4.39e-6 (v_layer13), 全部 PASS。
EOF

/userdata/pi05-deploy/venv/bin/python - <<'PYEOF'
import zipfile, os
d = '/userdata/pi05-deploy/results/prefix_full'
out = '/userdata/pi05-deploy/results/pi05_prefix_chunks_for_convert.zip'
with zipfile.ZipFile(out, 'w', zipfile.ZIP_STORED) as z:
    for root, _, files in os.walk(d):
        for f in sorted(files):
            full = os.path.join(root, f)
            arc = os.path.join('pi05-prefix-chunks', os.path.relpath(full, d))
            z.write(full, arc)
print('ZIP:', out, f'{os.path.getsize(out)/1e9:.2f} GB')
with zipfile.ZipFile(out) as z:
    print('完整性:', 'OK' if z.testzip() is None else 'FAIL')
PYEOF

echo '--- 分卷(FAT32 安全 3.5GB) ---'
cd /userdata/pi05-deploy/results
split -b 3500M -d pi05_prefix_chunks_for_convert.zip pi05_prefix_chunks_for_convert.zip.part-
ls -la pi05_prefix_chunks_for_convert.zip*
sha256sum pi05_prefix_chunks_for_convert.zip pi05_prefix_chunks_for_convert.zip.part-*
