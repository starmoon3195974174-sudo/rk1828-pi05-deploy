#!/usr/bin/env python3
"""FFI vs 工具 对同一输入的逐点验证(block0, 已有 golden 和工具输出)。"""
import sys, time
sys.path.insert(0, '/home/linaro/.cline/data/workspaces/chat/apxinf/devlocal/rk1828-pi05-deploy/scripts')
import numpy as np
from rknn3_ctypes import Rknn3Model

d = '/userdata/pi05-deploy/block0-test'
m = Rknn3Model(f'{d}/vision_block0.rknn', f'{d}/vision_block0.weight')
x = np.load(f'{d}/input.npy')
# 预热2次 + 计时3次
for _ in range(2):
    out = m.run([x])
ts = []
for _ in range(3):
    t0 = time.time(); out = m.run([x]); ts.append((time.time()-t0)*1000)
m.close()

gold = np.load(f'{d}/reference.npy').astype(np.float64)
tool = np.load(f'{d}/rt_output0.npy').astype(np.float64)
ffi = out[0].astype(np.float64)

def cmp(name, a, b):
    dmax = np.abs(a-b).max(); rel = np.linalg.norm(a-b)/np.linalg.norm(b)
    cos = (a.ravel()*b.ravel()).sum()/(np.linalg.norm(a)*np.linalg.norm(b))
    print(f'{name}: max_abs={dmax:.3e} rel_l2={rel:.3e} cosine={cos:.8f}')

print('FFI run 耗时(预热后3次):', [f'{t:.1f}ms' for t in ts])
cmp('FFI vs golden(numpy f64)', ffi, gold)
cmp('FFI vs 工具输出        ', ffi, tool)
