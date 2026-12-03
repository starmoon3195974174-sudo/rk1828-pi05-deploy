#!/usr/bin/env python3
"""把 io_blockN.npz 拆成 rknn3_model_test 需要的独立 .npy 文件。
产出(默认放在 npz 同目录):
  input0.npy   = hidden_in
  golden0.npy  = ref_out
板端运行(卡0, 20次循环计时 + 自动余弦对比):
  rknn3_model_test vision_block0.rknn vision_block0.weight "" input0.npy golden0.npy 0 20
"""
import sys
import numpy as np

npz_path = sys.argv[1] if len(sys.argv) > 1 else "/userdata/pi05-deploy/results/block_ref/io_block0.npz"
out_dir = sys.argv[2] if len(sys.argv) > 2 else None

import os
out_dir = out_dir or os.path.dirname(os.path.abspath(npz_path))
io = np.load(npz_path)
np.save(os.path.join(out_dir, "input0.npy"), io["hidden_in"].astype(np.float32))
np.save(os.path.join(out_dir, "golden0.npy"), io["ref_out"].astype(np.float32))
print("input0.npy ", io["hidden_in"].shape, io["hidden_in"].dtype)
print("golden0.npy", io["ref_out"].shape, io["ref_out"].dtype)
print("目录:", out_dir)
