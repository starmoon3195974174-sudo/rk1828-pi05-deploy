# OPT-D 生产配置固化与复现说明 (2026-12-24)

状态: **OPT-D 已接入生产默认** (run_closed_loop_dyn.py 已替换为 OPT-D 实现; 旧版备份 run_closed_loop_dyn_legacy.py 保留; 历史模型/脚本/结果全部保留未删)

## 1. 生产配置 (OPT-D)
- 模型: V5 FP16 动作专家 (mods 常驻) + 原版前缀 A/B (converted_dyn_fused) + P2-4 视觉塔 `vision_patches` (图块输入 [512,588] FP16, 主机 C 查表快速打包)
- 优化项: P2-2 视觉输出→前缀A输入 同卡(card0) offset0 设备内存零拷贝 + 文本行常驻; P2-7 KV_A 补同步(SYNC_TO_DEVICE)移入 worker 与前缀B NPU 计算交叠
- 去噪/热启动: V5 FP16 + warm1 (每局首帧冷启动 7 步, 后续 1 步, alpha=0.5, t_start=0.5; 调制表 mods_f16.bin / mods_warm_n1_f16.bin 常驻)
- 双卡分工: 卡0 (0000:01:00.0) = 视觉塔 + 前缀A; 卡1 (0001:11:00.0) = 前缀B + 动作专家
- 环境变量: `DISPLAY=:0 MUJOCO_GL=glx MEM_SYNC_CHUNK_SIZE=16777216 EVAL_V5=1 EVAL_WARM_N=1 EVAL_DENOISE_STEPS=7 EVAL_OPT_ZC=1 EVAL_OPT_KV=1 EVAL_TASKS=0-9 EVAL_SEEDS=7,8,9,10,11 EVAL_MAX_STEPS=520 EVAL_OUT=/userdata/pi05-deploy/results/nightly_v5opt_d_7step`
- 50局实测结果: **47/50 = 94%**, 推理 P50 **578ms**, P95max **591ms**, 平均步数 295, 墙钟 4.5h; 与 FP16 B 组 50/50 逐局零翻转, 失败局 t3s10 / t8s8 / t8s10 (与 FP16 B 相同)

## 2. 模型与运行文件 SHA256 (2026-12-24 实测, 存 logs/production_optd_sha256.txt)
| 角色 | 路径 | SHA256 |
|---|---|---|
| 视觉塔图 | /userdata/pi05-deploy/p2-test/P2-4/vision_patches.rknn | 51975ae70f0c1d767a283fad5e8877d270d1c55b53b65d5e1d7f2863115201aa |
| 视觉塔权重 | /userdata/pi05-deploy/p2-test/P2-4/vision_patches.weight | b3fd7270a76803e5e521f98bb7588b0d217396a9004c2140787d21fe49f2c91d |
| 前缀A 图 | /userdata/pi05-deploy/converted_dyn_fused/prefix_chunk_a_dyn_fused.rknn | 451c5a3748c73b6ce2bf8aed0ca2d20284c8114d84b347bf189adb0e0a7e9717 |
| 前缀A 权重 | /userdata/pi05-deploy/converted_dyn_fused/prefix_chunk_a_dyn_fused.weight | 0cd2172944dcfa286d060a12af1e5a76fe3f912f68a2a7be8dfce7efb8174a0a |
| 前缀B 图 | /userdata/pi05-deploy/converted_dyn_fused/prefix_chunk_b_dyn_fused.rknn | 05fa761d1cca42d269b3a50b1e3e09d27b934b61a376e27f6d91e823207fed6a |
| 前缀B 权重 | /userdata/pi05-deploy/converted_dyn_fused/prefix_chunk_b_dyn_fused.weight | 13908b87328672e278dbf118e0718fc45a41d8a4f3ad1c82710f40b3359c0873 |
| 动作专家 图 | /userdata/pi05-deploy/results/v5_mods_export/board/action_step_v5_mods.rknn | 0b00b8f4663983acabc6e72ec2a542927f8a654213759aef9b19c0d54400a958 |
| 动作专家 权重 | /userdata/pi05-deploy/results/v5_mods_export/board/action_step_v5_mods.weight | aa2f99fcdb31ac78b96e0ed08b18c2c832d9771b0c2317efbf2602534f46aa0c |
| 冷启动调制表 | /home/linaro/.cline/data/workspaces/chat/apxinf/devlocal/op-reuse/data/v5/mods_f16.bin | fadcad2d2f459eb744713134872405d10dd1f9bbbb7e384a975a25db5e7f18f6 |
| warm1 调制表 | /userdata/pi05-deploy/results/v5_warmstart/mods_warm_n1_f16.bin | a154488eba073a6a548872565b846b2fa58f4e881cf4c52fb79a6eb753b732dc |
| 快速打包库 | /userdata/pi05-deploy/p2-test/P2-4/cases/libp2rgb.so | 4732a4fc79e64338cf0f8fb1efb31ac382ae0032b430d16f2655e915d3cd7342 |
| 打包封装 | /userdata/pi05-deploy/p2-test/P2-4/cases/p2_pack.py | b5d7fbaa619a105c7a3b3e9bf7824ea33ff864a436bb76e5f982cd1b4fe606f4 |
| 策略权重(embed_tokens) | /userdata/pi05-deploy/models/pi05_libero_base/model.safetensors | 21b8711787c4a75861b02cff6aa81675a3a943d32b435a68262ac4461e476ba4 |

## 3. 生产脚本与启动命令
- 生产评测脚本: `scripts/run_closed_loop_dyn.py` (= 已验证的 `run_closed_loop_opt.py`, 两者逐字节相同; 默认 OPT_ZC=1/OPT_KV=1)
- 启动封装: `scripts/production_optd_launch.sh` (默认参数与 50 局评测 `chain_nightly_v5opt_d_50.sh` 完全一致)
```bash
# 单任务/全量生产评测 (参数: TASKS SEEDS MAXSTEPS OUT)
bash /home/linaro/.cline/data/workspaces/chat/apxinf/devlocal/rk1828-pi05-deploy/scripts/production_optd_launch.sh \
     0-9 7,8,9,10,11 520 /userdata/pi05-deploy/results/production_optd
# 或直接:
env DISPLAY=:0 MUJOCO_GL=glx MEM_SYNC_CHUNK_SIZE=16777216 \
    EVAL_V5=1 EVAL_WARM_N=1 EVAL_DENOISE_STEPS=7 EVAL_OPT_ZC=1 EVAL_OPT_KV=1 \
    EVAL_TASKS=0-9 EVAL_SEEDS=7,8,9,10,11 EVAL_MAX_STEPS=520 \
    EVAL_OUT=/userdata/pi05-deploy/results/production_optd \
    /userdata/pi05-deploy/libero_env/bin/python \
    /home/linaro/.cline/data/workspaces/chat/apxinf/devlocal/rk1828-pi05-deploy/scripts/run_closed_loop_dyn.py
```
- 逐任务独立进程 50 局链(与本次验证完全一致): `scripts/chain_nightly_v5opt_d_50.sh` / 总控 `chain_overnight_v5opt_bcd_50.sh`

## 4. 接入后小规模回归验证 (2026-12-24)
- 配置一致性: `diff run_closed_loop_opt.py run_closed_loop_dyn.py` = 无差异; 环境变量与 `chain_nightly_v5opt_d_50.sh` 相同(仅 EVAL_TASKS/SEEDS/MAX_STEPS/OUT 缩小)
- 回归运行: `production_optd_launch.sh 0 7 2 /userdata/pi05-deploy/results/opt_smoke_prod` → 加载 53.7s, 切档 P=526 id=4 0.08s, 2 步运行无异常, 推理 P50 655ms(短运行含冷启动帧, 噪声大), 报告已存 eval_dyn_report.json
- 结论: 生产默认实现与 50 局验证实现/配置一致

## 5. 回退方式 (历史模型/脚本/结果均保留)
- **整体回退到旧 FP16 B 组生产链路 (旧视觉塔 vision_full NC1HWC2, 原主机读回, 原 KV_A 同步位置)**:
  `scripts/run_closed_loop_dyn_legacy.py` (旧版 run_closed_loop_dyn.py 备份) + 环境变量 `EVAL_V5=1 EVAL_WARM_N=1 EVAL_DENOISE_STEPS=7 MEM_SYNC_CHUNK_SIZE=16777216` (不设 EVAL_OPT_*)
- **回退到 V5 7步(无热启动)**: 同上 legacy 脚本 + `EVAL_V5=1 EVAL_WARM_N=0 EVAL_DENOISE_STEPS=7`
- **仅关闭单项优化(仍用新视觉塔)**: 新脚本设 `EVAL_OPT_ZC=0` (关视觉零拷贝) / `EVAL_OPT_KV=0` (KV_A 同步回主线程)
- 保留资产: 旧视觉塔 `/userdata/pi05-deploy/vision-full-core8/`, 旧 B/C/D warm 结果 `results/nightly_v5warm_{b,c,d}_7step/`, V4/V5 结果 `results/nightly_v{4,5}_7step/`, 旧版脚本 `run_closed_loop_dyn_legacy.py`, 历史评测链 `chain_nightly_v5warm_*.sh`

## 6. 复现说明
- 50 局 OPT-D 原始命令见 `scripts/chain_nightly_v5opt_d_50.sh` (每任务独立进程; 种子 7~11; 520 步; 输出 `results/nightly_v5opt_d_7step/`)
- 逐局数据: `results/nightly_v5opt_d_7step/eval_dyn_report.json`; 合并报告: `results/nightly_v5opt_bcd_report.md`
