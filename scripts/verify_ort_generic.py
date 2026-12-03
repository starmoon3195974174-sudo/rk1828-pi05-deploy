#!/usr/bin/env python3
"""通用 ORT 验证: python verify_ort_generic.py <model_dir> <ref_npz> [--action]
- 前缀模式(默认): 验证 chunk_a/chunk_b 子目录, 36路 K/V 对 golden
- --action: 验证 action_step.onnx, velocity 对 golden
"""
import sys, os
import numpy as np
import onnxruntime as ort

model_dir, ref_path = sys.argv[1], sys.argv[2]
is_action = "--action" in sys.argv
ref = np.load(ref_path)

def rel(got, gold):
    got, gold = np.asarray(got, np.float64), np.asarray(gold, np.float64)
    return np.linalg.norm(got - gold) / (np.linalg.norm(gold) + 1e-30)

if is_action:
    sess = ort.InferenceSession(f"{model_dir}/action_step.onnx", providers=["CPUExecutionProvider"])
    ins = {"state": np.load(f"{model_dir}/input_state.npy"),
           "t_emb": np.load(f"{model_dir}/input_t_emb.npy")}
    for i in range(18):
        ins[f"k_prefix_{i}"] = ref[f"layer{i}_k"].astype(np.float32)
        ins[f"v_prefix_{i}"] = ref[f"layer{i}_v"].astype(np.float32)
    out = sess.run(None, ins)[0]
    r = rel(out, ref["velocity"])
    print(f"action_step velocity: rel_l2={r:.3e} {'PASS' if r < 1e-4 else 'FAIL'}")
    sys.exit(0 if r < 1e-4 else 1)

# 前缀两块
x = ref["prefix_in"].astype(np.float32)
sess_a = ort.InferenceSession(f"{model_dir}/chunk_a/prefix_chunk_a.onnx", providers=["CPUExecutionProvider"])
outs_a = sess_a.run(None, {"prefix_in": x})
names_a = [o.name for o in sess_a.get_outputs()]
hm = outs_a[names_a.index("hidden_mid")]
sess_b = ort.InferenceSession(f"{model_dir}/chunk_b/prefix_chunk_b.onnx", providers=["CPUExecutionProvider"])
outs_b = sess_b.run(None, {"hidden_mid": hm})
names_b = [o.name for o in sess_b.get_outputs()]
results = dict(zip(names_a, outs_a)) | dict(zip(names_b, outs_b))
worst = (0.0, "")
for i in range(18):
    for kv in ("k", "v"):
        r = rel(results[f"{kv}_layer{i}"], ref[f"layer{i}_{kv}"])
        if r > worst[0]: worst = (r, f"{kv}_layer{i}")
print(f"prefix chunks: 最坏 rel_l2={worst[0]:.3e} ({worst[1]}) {'PASS' if worst[0] < 1e-4 else 'FAIL'}")
sys.exit(0 if worst[0] < 1e-4 else 1)
