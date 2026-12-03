#!/usr/bin/env python3
"""检查动作专家 ONNX 的输入清单与 golden 自检路径。"""
import numpy as np
import onnxruntime as ort

d = '/userdata/pi05-deploy/results/action_step'
sess = ort.InferenceSession(f'{d}/action_step.onnx', providers=['CPUExecutionProvider'])
print('ONNX 输入清单(顺序):')
for i, inp in enumerate(sess.get_inputs()):
    print(f'  [{i}] {inp.name} {inp.shape} {inp.type}')
print('输出:', [(o.name, o.shape) for o in sess.get_outputs()])

# 用 golden velocity 反推: 全零 state + 全零 KV 的极端输入检查接口通断
ref = np.load('/userdata/pi05-deploy/results/prefix_action_ref/cpu_vision/prefix_action_ref.npz')
ins = {'state': np.load(f'{d}/input_state.npy'), 't_emb': np.load(f'{d}/input_t_emb.npy')}
for i in range(18):
    ins[f'k_prefix_{i}'] = ref[f'layer{i}_k'].astype(np.float32)
    ins[f'v_prefix_{i}'] = ref[f'layer{i}_v'].astype(np.float32)
out = sess.run(None, ins)[0]
gold = np.load(f'{d}/golden_velocity.npy').astype(np.float64)
got = out.astype(np.float64)
print(f'全量输入对拍: max_abs={np.abs(got-gold).max():.3e} rel_l2={np.linalg.norm(got-gold)/np.linalg.norm(gold):.3e}')

# 对照: 只喂前 2 层真实 KV, 其余清零(若误差模式大变, 说明 KV 路径接对了但深层有问题)
ins2 = dict(ins)
for i in range(2, 18):
    ins2[f'k_prefix_{i}'] = np.zeros_like(ins[f'k_prefix_{i}'])
    ins2[f'v_prefix_{i}'] = np.zeros_like(ins[f'v_prefix_{i}'])
out2 = sess.run(None, ins2)[0]
print(f'仅前2层KV: 与 golden rel_l2={np.linalg.norm(out2.astype(np.float64)-gold)/np.linalg.norm(gold):.3e}(预期变大, 仅验证通路)')
