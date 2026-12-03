#!/usr/bin/env python3
"""用 onnxruntime 跑导出的 block ONNX, 与 NumPy golden 比较(隔离导出错误)。
运行机器: 板端 venv(onnxruntime CPU)。门槛: max_abs < 1e-4。
"""
import sys
import numpy as np
import onnxruntime as ort

OUT = "/userdata/pi05-deploy/results/block_ref"
layer = int(sys.argv[1]) if len(sys.argv) > 1 else 0

io = np.load(f"{OUT}/io_block{layer}.npz")
sess = ort.InferenceSession(f"{OUT}/vision_block{layer}.onnx",
                            providers=["CPUExecutionProvider"])
inp_name = sess.get_inputs()[0].name
ort_out = sess.run(None, {inp_name: io["hidden_in"]})[0]
np.savez(f"{OUT}/ort_out_block{layer}.npz", ort_out=ort_out.astype(np.float32))

ref = io["ref_out"].astype(np.float64)
got = ort_out.astype(np.float64)
d = np.abs(got - ref)
print(f"max_abs={d.max():.3e}  rel_l2={np.linalg.norm(got-ref)/np.linalg.norm(ref):.3e}")
print("PASS" if d.max() < 1e-4 else "FAIL(检查导出语义)")
