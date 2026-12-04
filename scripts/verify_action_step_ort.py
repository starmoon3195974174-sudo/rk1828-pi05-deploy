#!/usr/bin/env python3
"""动作专家 ONNX vs 修复后的 numpy golden(velocity)。门槛 rel_l2 < 1e-4(f32 链路)。"""
import numpy as np
import onnxruntime as ort

d = '/userdata/pi05-deploy/results/action_step'
ref = np.load('/userdata/pi05-deploy/results/prefix_action_ref/cpu_vision/prefix_action_ref.npz')
gold = ref['velocity'].astype(np.float64)  # 修复 silu 后的 golden
np.save(f'{d}/golden_velocity.npy', gold.astype(np.float32))  # 刷新存档

sess = ort.InferenceSession(f'{d}/action_step.onnx', providers=['CPUExecutionProvider'])
ins = {'state': np.load(f'{d}/input_state.npy'), 't_emb': np.load(f'{d}/input_t_emb.npy')}
for i in range(18):
    ins[f'k_prefix_{i}'] = ref[f'layer{i}_k'].astype(np.float32)
    ins[f'v_prefix_{i}'] = ref[f'layer{i}_v'].astype(np.float32)
out = sess.run(None, ins)[0].astype(np.float64)
diff = np.abs(out - gold)
rel = np.linalg.norm(out - gold) / np.linalg.norm(gold)
print(f'velocity: shape={out.shape} 有限={np.isfinite(out).all()}')
print(f'max_abs={diff.max():.3e}  rel_l2={rel:.3e}  cosine={(out*gold).sum()/(np.linalg.norm(out)*np.linalg.norm(gold)):.10f}')
print('判定:', 'PASS' if rel < 1e-4 else 'FAIL')
