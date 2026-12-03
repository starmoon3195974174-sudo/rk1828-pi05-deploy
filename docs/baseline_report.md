# PI0.5 RK1828 部署基线(阶段1固化)

日期: 2026-11-27 16:10:37
范围: 占位 token + 固定图像, 数值链路基线

## 复现命令
```
/userdata/pi05-deploy/venv/bin/python /home/linaro/.cline/data/workspaces/chat/apxinf/devlocal/rk1828-pi05-deploy/scripts/run_baseline.py
```

## 模型版本(sha256 前16位)
| 模型 | 大小 | 指纹 |
|---|---|---|
| vision | 6.3MB | 38271a7dbe213f2c… |
| vision_w | 843.0MB | b3fd7270a76803e5… |
| prefix_a | 3.1MB | 329a14cba3465c71… |
| prefix_b | 3.0MB | 55041714e2d4e626… |
| action | 3.7MB | f812afa525210b26… |

运行库: librknn3_api 1.2.0 (b4806e01@2026-10-29)
卡分工: 卡0=['vision', 'prefix_a', 'prefix_b'], 卡1=['action_step']

## 输入指纹
{
  "inputs_imgs.npy": "4b63234f24abacd2\u2026",
  "inputs_noise.npy": "06c0175d4cd02ff4\u2026",
  "inputs_tokens.npy": "dd0512c4aa9e6b54\u2026"
}

## 耗时基线
- 常驻加载: 58.56s(一次性)
- 冷启动首次: 2720ms
- 热重复 mean/p50/min/max: 2739/2921/2393/2933 ms
- 分段(冷): 视觉 183 + 前缀A 352 + 前缀B 368 + 动作×10 1817 ms

## 精度
最终动作 vs CPU golden: max_abs=8.51e-03, rel_l2=3.62e-03, cosine=0.999993
(6 次运行误差完全相同, 链路确定)
