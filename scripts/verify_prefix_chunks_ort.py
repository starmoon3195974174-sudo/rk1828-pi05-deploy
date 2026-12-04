#!/usr/bin/env python3
"""onnxruntime 验证两块前缀 ONNX: A(prefix_in)->hidden_mid+KV0..8, B(hidden_mid)->KV9..17。
36 路 K/V 全部与 NumPy f64 golden 对拍, 报告最坏误差。门槛: rel_l2 < 1e-4(f32 链路)。"""
import numpy as np, onnxruntime as ort, sys

d = "/userdata/pi05-deploy/results/prefix_full"
ref = np.load("/userdata/pi05-deploy/results/prefix_action_ref/cpu_vision/prefix_action_ref.npz")

x = np.load(f"{d}/input0.npy")
sess_a = ort.InferenceSession(f"{d}/chunk_a/prefix_chunk_a.onnx", providers=["CPUExecutionProvider"])
outs_a = sess_a.run(None, {"prefix_in": x})
names_a = [o.name for o in sess_a.get_outputs()]
hm = outs_a[names_a.index("hidden_mid")]

sess_b = ort.InferenceSession(f"{d}/chunk_b/prefix_chunk_b.onnx", providers=["CPUExecutionProvider"])
outs_b = sess_b.run(None, {"hidden_mid": hm})
names_b = [o.name for o in sess_b.get_outputs()]

results = dict(zip(names_a, outs_a)) | dict(zip(names_b, outs_b))
worst = (0.0, "")
fails = []
for i in range(18):
    for kv in ("k", "v"):
        got = results[f"{kv}_layer{i}"].astype(np.float64)
        g = ref[f"layer{i}_{kv}"].astype(np.float64)
        rel = np.linalg.norm(got - g) / np.linalg.norm(g)
        mx = np.abs(got - g).max()
        if rel > worst[0]:
            worst = (rel, f"{kv}_layer{i}")
        if rel > 1e-4:
            fails.append((f"{kv}_layer{i}", rel, mx))
        print(f"{kv}_layer{i}: shape={got.shape} rel_l2={rel:.2e} max_abs={mx:.2e}")
print()
if fails:
    print("FAIL:", fails)
    sys.exit(1)
print(f"PASS — 最坏 rel_l2 = {worst[0]:.2e} ({worst[1]})")
