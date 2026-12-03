#!/usr/bin/env python3
"""向量化 NC1HWC2 打包 vs 旧循环版: 逐字节等价性 + 耗时对比。"""
import time
import numpy as np

# 设备参数(来自视觉模型 attr): N=2, C1=1, H=224, W=224, sub_c=16, align_stride=224, align_hw=50176
N, C1, H, W, SUB = 2, 1, 224, 224, 16
AS, AHW = 224, 50176
x = np.random.randn(N, 3, H, W).astype(np.float32)

def pack_loop(a):
    buf = np.zeros((N, C1, AHW, SUB), dtype=np.float16)
    xx = a.astype(np.float16)
    for c in range(a.shape[1]):
        plane, off = c // SUB, c % SUB
        for hh in range(H):
            buf[:, plane, hh * AS: hh * AS + W, off] = xx[:, c, hh, :]
    return buf.tobytes()

def pack_vec(a):
    xx = a.astype(np.float16)
    xpad = np.zeros((N, C1 * SUB, H, W), dtype=np.float16)
    xpad[:, :a.shape[1]] = xx
    x5 = xpad.reshape(N, C1, SUB, H * W).transpose(0, 1, 3, 2)
    hw_idx = (np.arange(H)[:, None] * AS + np.arange(W)[None, :]).ravel()
    buf = np.zeros((N, C1, AHW, SUB), dtype=np.float16)
    buf[:, :, hw_idx, :] = x5
    return buf.tobytes()

b1, b2 = pack_loop(x), pack_vec(x)
print('逐字节一致:', b1 == b2)
t0 = time.time()
for _ in range(3): pack_loop(x)
print(f'循环版: {(time.time()-t0)/3*1000:.0f}ms/次')
t0 = time.time()
for _ in range(50): pack_vec(x)
print(f'向量化: {(time.time()-t0)/50*1000:.1f}ms/次')
