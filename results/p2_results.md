# P2: 视觉输入打包优化(P2-1) + 视觉→前缀A零拷贝可行性(P2-2) + 前缀A/B瓶颈分析(P2-3)

日期: 2026-12-21 | 基线: P0 B组 (V5 FP16, 首帧7步/后续warm1步, alpha=0.5, t_start=0.5, 双卡分工, kv_b零拷贝, mods常驻, MEM_SYNC_CHUNK_SIZE=16777216)
状态: P2-1 实验完成(精度字节级一致; 性能有收益但远未到 <600ms 目标, 未改生产); P2-2 只读可行性分析完成(未做绑定实验); P2-3 分析完成(未重转模型)
约束遵守: 未改生产默认配置/模型/调度; 未重转模型; 未启动 50 局评测; 全部脚本/数据/日志独立保存

产物:
- 脚本(`scripts/`): `p2_policy.py`, `p2_breakdown.py`, `p2_accept.py`, `p2_bench_pack.py`(v1, 有测量偏差, 保留), `p2_bench_pack2.py`(v2, 正式), `p2_diag.py`, `p2_zerocopy_check.py`, `p2_meta.py`, `run_p2.sh`, `run_p2b.sh`
- 数据: `/userdata/pi05-deploy/results/p2_host_pack/{accept.json, perf_*.json(v1), perf2_*.json(v2)}`, `/userdata/pi05-deploy/logs/{p2_breakdown.json, p2_diag.json, p2_zerocopy_check.json, p2_meta.json, p2_selfcheck.log, p2_*.log}`
- 包: `/userdata/pi05-deploy/p2/p2_host_probe/` (ZIP SHA256 `be747ca3…e387a` ✓; 内层 SHA256SUMS 5 文件 ✓; `libp2rgb.so` 编译成功; 自检 2 样本 NC1HWC2+patches 字节通过, NC1HWC2 host-only P50 0.428ms / P95 0.573ms)

前置核查: 生产预处理 `rot90(2)→PIL resize(224,BILINEAR)` 后为 224×224×3 **uint8 RGB** 连续图像; 归一化值落在 8-bit 网格上(最大偏差 1.53e-5 < 1e-4 阈值) → C 查表打包适用, 未改动原图像数值。视觉输入 attrs 确认: `imgs_norm` [2,1,224,224,16] FP16 NC1HWC2 stride [802816,802816,3584,16,1] aligned 3211264 core_id 0。

---

## 表1: 视觉塔各阶段耗时拆解 (P522, 旧生产路径, 真实变化画面, 5预热+30正式, ms)

| # | 阶段 | P50 | P95 | 备注 |
|---|---|---|---|---|
| 1 | rot90 方向校正 | 0.30 | 0.51 | 两视图 |
| 2 | resize 256→224 BILINEAR | 25.48 | 29.62 | PIL, 两视图 |
| 3 | 归一化 (float32, NCHW) | 4.51 | 7.02 | *(2/255)-1 + transpose |
| 4 | NC1HWC2 打包 (旧 `_pack_input`) | 24.41 | 26.12 | 逐通道逐行循环 + tobytes |
| 5 | 主机映射区 memmove | 1.97 | 2.39 | 3.2MB |
| 6 | 输入 mem_sync (TO) | 13.49 | 16.91 | 含 RPC 固定开销 |
| 7 | 视觉 NPU 纯计算 | 139.17 | 140.29 | run_raw |
| 8 | 输出 sync(FROM)+读回 | 18.59 | 27.48 | 含 fp16→f32 转换(生产未使用) |
| 9 | 视觉特征写入 prefix_in | 0.87 | 1.51 | 2MiB host memmove |
| 10 | 文本行写入 + sync | 8.96 | 9.39 | 40~86KB, 固定 RPC 为主 |

- 视觉塔合计 227.92ms = 主机 CPU 56.67 (1~5) + NPU 139.17 + 同步/读回 32.08 (6+8)
- 同轮对账: e2e P50 **706.93** / P95 720.09, 分段和误差 **0.000ms**
- 新路径对应(诊断 `p2_diag.py`, 同进程交替, 3预热+25正式, P50): prep_u8 25.84, pack(C查表) 4.34, memmove 1.88, sync_in 13.19, NPU 139.32, out_sync 9.27, out_read 13.29, vis_bytes 1.33 → 视觉段 209.13 (旧 229.08, -19.95)
- **注意(DVFS 敏感性, 实测)**: 主机侧段随 CPU 频率大幅变化——紧循环高主频下 prep_views 6.47 / prep_u8 5.70ms, pack 旧 4.4~6.2 / 新 0.6~1.1ms; NPU 等待后低主频下 prep_views 30~63 / pack 旧 23ms。生产闭环(env 步进占 CPU ~0.52s/步)处于高主频态(见下)。

---

## 表2: P2-1 优化前后性能对照 (独立进程, 5预热+50正式, 组间每轮交替, 正/逆序各一遍, ms)

正式数据 = `p2_bench_pack2.py`(微计时移到正式轮之后, 避免预热干扰)。A=旧生产打包, B=C查表+常驻缓冲。

| 档位/顺序 | 组 | 打包 P50/P95* | prep P50 | 视觉段 P50 | vision_run P50 | e2e P50 | e2e P95 | e2e mean | CPU ms/次(mean) |
|---|---|---|---|---|---|---|---|---|---|
| P522 fwd | A(旧) | 4.35 / 6.77 | 62.69 | 259.38 | 196.64 | 738.98 | 752.11 | 731.36 | 100.62 |
| | B(新) | 0.63 / 1.15 | 61.35 | 240.00 | 178.65 | **721.38** | 735.97 | 713.11 | 84.83 |
| | Δ(B-A) | — | -1.34 | -19.38 | -17.99 | **-17.60** | -16.14 | -18.25 | -15.79 |
| P522 rev | A | 4.86 / 6.49 | 34.72 | 228.90 | 194.79 | 708.27 | 744.62 | 711.51 | 79.67 |
| | B | 0.65 / 1.13 | 36.98 | 217.28 | 176.70 | **696.13** | 735.60 | 699.67 | 66.20 |
| | Δ | — | +2.26 | -11.62 | -18.09 | **-12.14** | -9.02 | -11.84 | -13.47 |
| P533 fwd | A | 6.14 / 6.48 | 61.78 | 259.38 | 197.16 | 730.60 | 740.16 | 722.10 | 102.64 |
| | B | 1.08 / 1.17 | 60.29 | 241.69 | 178.83 | **710.20** | 733.23 | 702.04 | 82.32 |
| | Δ | — | -1.49 | -17.69 | -18.33 | **-20.40** | -6.93 | -20.06 | -20.32 |
| P533 rev | A | 6.17 / 6.50 | 63.72 | 260.69 | 196.92 | 730.86 | 737.98 | 726.84 | 110.19 |
| | B | 1.08 / 1.18 | 64.27 | 246.30 | 184.96 | **716.14** | 726.58 | 712.59 | 97.14 |
| | Δ | — | +0.55 | -14.39 | -11.96 | **-14.72** | -11.40 | -14.25 | -13.05 |

\* 打包微计时在全部正式轮之后以紧循环测得(高主频态); 管线内低主频态实测见诊断: 旧 23.20 → 新 4.34ms。
- 进程级 CPU%avg 11.7~15.7%, peak RSS 284.6~295.3MB (新旧路径同进程, 常驻缓冲 3.2MB, 无明显差异)
- 4 个进程方向一致: **B e2e P50 降低 12.1~20.4ms**; 来源 = 视觉段(-11.6~-19.4ms), 前缀A/B/动作段持平(±1ms 噪声)
- 诊断同进程交替(无微计时, P522, P50): A 704.05 → B 690.95 (-13.1ms); vision_seg 229.08 → 209.13; 旧路径扣掉 prep 后 673.7ms ≈ P0 基线 678.7ms(不含 prep), 可交叉印证
- **测量偏差说明(v1, 保留数据)**: `perf_*.json` 中 v1 在每轮计时推理前插入了独立打包微计时, 对 A 额外消耗 ~40ms CPU(预热 CPU/缓存), 对 B 仅 ~8ms, 导致 A 计时内 pack 从 ~23ms 降到 ~3.5ms, 结果失真(P522 A 676.6/B 678.8~682.8; P533 A 666/B 669~671, 显示 B 反而略慢)。已改为 v2 协议(微计时移到正式轮之后), 上表为正式结论。
- **生产闭环预期收益(理论估算, 未在 50 局闭环实测)**: 生产 V5 7步 50局 act_p50=802.7ms(含 prep) vs 隔离 bench 旧路径 7步 820ms → 生产处于高主频态; 高主频实测 prep_views 6.47 / prep_u8 5.70, pack 旧 4.4~6.2 / 新 0.6~1.1 → 预计 warm1 e2e 收益仅 **~5ms** (旧 ~659 → 新 ~654ms)。隔离 bench 的 12~20ms 收益主要在低主频 prep/pack 态。

---

## 表3: P2-1 精度一致性对照 (214 帧真实变化画面, 全量)

| 阶段 | 比较对象 | 帧数 | 不一致帧 | 其他指标 |
|---|---|---|---|---|
| 包自检 | 2 样本 NC1HWC2 + patches 字节 | 2 | 0 | host-only P50/P95 0.428/0.573ms |
| 预处理核查 | 归一化值 8-bit 网格最大偏差 | 214 | — | 1.53e-5 (阈值 1e-4) |
| Phase A | 输入缓冲**全部字节**(含填充通道 3..15) | 214 | **0** | 填充非零帧 0 |
| Phase B | 视觉塔输出字节 (`features`) | 214 | **0** | 逐字节相同 |
| Phase C | warm 协议最终动作(各自缓存, eps=default_rng(fi)) | 214 | **0** | max abs diff **0.0**; 夹爪符号不一致 0; 非有限帧 0 |

- 结论: 新旧打包在真实变化画面上 **字节级完全等价**(输入/视觉输出/最终动作), 夹爪与有限性均一致。数据: `results/p2_host_pack/accept.json`

---

## 表4: P2-2 视觉→前缀A 零拷贝可行性矩阵 (只读分析, 未做绑定实验)

视觉输出 `features` [512,2048] FP16 vs 前缀A输入 `prefix_in` [P,2048] FP16 (前 512 行=视觉特征, 后 P-512 行=文本 embedding)。

| 检查项 | vision 输出 | prefix_in 输入 (P=522/526/527/528/532/533) | 结论 |
|---|---|---|---|
| dtype | FLOAT16 | FLOAT16 | 相同 ✓ |
| layout | UNDEFINED(0) | UNDEFINED(0) | 相同 ✓ |
| stride | [2048, 1] | [2048, 1] | 相同 ✓ |
| core_id | 0 | 0 | 相同 ✓ |
| 形状/行数 | [512,2048] | [P,2048], P∈{522..533} | 前 512 行恰好为视觉特征 ✓ |
| aligned_size | 2,097,152 | 2,138,112 / 2,154,496 / 2,158,592 / 2,162,688 / 2,179,072 / 2,183,168 | vision ≤ prefix, 6 档全部 fits ✓ |
| 写入范围 vs 文本尾 | 写入 2,097,152 B | 尾部起点 offset 2,097,152; 文本 (P-512)×4096 B (40,960~86,016 B) | **overlap_with_tail = False** 6 档全部 ✓ |
| plan_size | 公共 attr 结构体无 plan_size 字段(仅 aligned_size) | 同 | **未知**, 需驱动/厂商确认 |
| 驱动允许输出绑定更大设备缓冲 | 未在本对模型实测 | — | 类比推断(同卡同类先例: V4/V5 kv_b 零拷贝别名, 同卡 offset0, 共享 mem 取 max(aligned)); **未验证** |
| 动态切档后重绑 | prefix_in aligned_size 随 P 变化 | 必须 set_shape 后解绑→释放→重建→offset0 重绑(同 `_v4_rebind`) | 需要重绑 ✓(已知流程) |
| 缓存一致性 | 两模型同卡0, 均 cacheable (non_cacheable=False) | vision NPU 写 → prefixA NPU 读(同卡设备内) | V4 kv_b 同卡设备内先例支持, 本对 **未实测** |
| 生产现状 | 输出读回主机 `get_output_bytes` (vis_to_prefix 0.87ms) 再 `set_input_bytes` 写 prefix_in offset0; 文本写 offset 2,097,152 并 sync (8.96ms) | 仅 kv_b 已零拷贝, 视觉→前缀A **未实现** | 目前是主机中转 |
| 潜在收益(理论, 基于实测分段) | 省 out_sync+out_read ~18.2ms + vis_to_prefix 0.87ms; 若文本行常驻仅切任务写一次再省 tok_write_sync ~9ms | — | **理论 ~18~28ms/次** |
| 约束/风险 | 同卡、仅 offset0、禁跨卡别名、禁依赖非零 offset、禁反复切档压测、属性异常即停 | plan_size/绑定语义/缓存一致性未验证 | 可进入下一轮受控绑定实验 |

- 结论: 静态兼容条件(dtype/layout/stride/core_id/aligned/无尾覆盖)**全部满足**; 动态与驱动层面(plan_size、绑定更大缓冲、同卡缓存一致性、切档重绑)需下一轮受控实验验证。本轮未实施任何别名。数据: `logs/p2_zerocopy_check.json`

---

## 表5: 前缀A/B 剩余性能瓶颈 (P522, 实测 P50, 来源 `p2_breakdown.json` + `p2_meta.json`)

| 项目 | 实测值 | 说明 |
|---|---|---|
| 前缀A 纯 NPU 计算 | 196.58ms (P95 197.19) | 卡0, 8核 |
| 前缀B 纯 NPU 计算 | 192.23ms (P95 193.19) | 卡1, 8核 |
| hidden_mid 跨卡传输 | 21.67ms 串行 (hm_read 11.69 + hm_write_sync 9.98) | 2,138,112 B (522×2048×2); 卡0→卡1 物理必经主机 |
| kv_a 跨卡传输(worker) | 27.43ms, 与 prefixB **完全重叠** (overlap 27.43) | kv_all 4,810,752 B (9396×256×2) |
| kv_a 补同步(暴露) | **32.59ms 串行** (prefixB 之后) | 未被重叠; 理论上可移入 worker 与 prefixB 重叠 |
| 文本行写入+sync | 8.96ms | 固定 RPC 为主, 仅 40~86KB |
| 视觉特征写入 prefix_in | 0.87ms | 主机 memmove 2MiB |
| 8核负载分布(profile_mem) | 权重均匀分摊: 前缀A 1890.57MB→236.20~236.45MB/核; 前缀B 1682.54MB→210.19~210.44MB/核; core_mask 全 0xff | core0 额外 internal 内存(前缀A 25.57 vs 7.59; 前缀B 14.82 vs 8.34); 视觉 803.97MB ~101MB/核; 动作 594.14MB 74.27MB/核 |
| 有效权重带宽(理论推算) | 前缀A 1.98GB/0.1966s ≈ 10.1GB/s; 前缀B 1.76GB/0.1922s ≈ 9.2GB/s | 权重带宽受限估算(非实测带宽表) |
| per-op 性能数据 | **无** | 转换配置未开 profile_mode (`config(target_platform='rk182x', float_dtype='float16', core_num=8, dynamic_input=groups); build(do_quantization=False); export_rknn`); rknn3_profile_ops 退化为整跑, 仅模型级分段 |
| 融合可能性 | prefixA(卡0)/prefixB(卡1)跨卡, hidden_mid 必须主机搬运; 合并单模型需 1.98+1.76GB 权重且破坏双卡分工 | 不可行/高代价; prefixA/B 已是单图 |
| `best_perf`+全搜索空间重转评估 | Toolkit 1.2.0 已确认接受该参数; 收益**未知**(无 per-op 数据, 当前 ~9~10GB/s 估算接近带宽上限) | 本轮不重转; 需另开窗口验证 6 档+214 帧+50 局, 工作量高 |

---

## 表6: 后续优化方向、预计收益、风险及工作量

| # | 方向 | 预计收益 | 实测/理论 | 风险 | 工作量 |
|---|---|---|---|---|---|
| 1 | 采用 P2-1 新打包(C LUT + 常驻缓冲) | 隔离 bench e2e **-12~-20ms**; 生产闭环预计 **~5ms**(高主频) | 实测(隔离)/理论(闭环) | 低(214 帧字节一致; 保留旧路径回退) | 小 |
| 2 | 视觉读回去掉无用 fp16→f32 转换(`run()`→`run_raw`+`get_output_bytes(sync=True)`) | 省 out_read 中 astype 部分 **~7~9ms** | 理论(基于分段实测 out_read 9.4~13.3ms) | 低(不改数据, 214 帧字节对拍即可) | 小 |
| 3 | 视觉→prefixA 零拷贝 + 文本行常驻(仅切任务写一次) | 省 out_sync+out_read ~18.2 + vis_to_prefix 0.87 + tok_write_sync ~9 ≈ **~18~28ms** | 理论(分段实测之和; 绑定未验证) | 中(驱动绑定/切档重绑/缓存一致性未验证; 同卡 offset0 约束) | 中 |
| 4 | kv_a 补同步移入 worker, 与 prefixB 重叠 | 最多 **~32.6ms**(worker 27.4ms 在 prefixB 192ms 内有充足窗口) | 理论(实测暴露段 32.59ms) | 中(卡1 同卡并发 mem_sync 是否拖慢 prefixB 未知) | 小-中 |
| 5 | hidden_mid 跨卡优化 | 最多 ~21.7ms, 但跨卡禁别名, RPC 固定开销 ~9ms×2, 实际可降有限 | 理论(收益有限) | 中(跨卡约束)/收益低 | 大(不推荐) |
| 6 | prefixA/B 用 `distribute_strategy="best_perf"`+全搜索空间重转 | **未知**(无 per-op; 当前带宽估算 ~9~10GB/s 接近上限) | 理论/未实测 | 中(数值变化需全量重验; 重转耗时; 内存占用变化) | 大(建议 50 局后再评估) |
| 7 | 前缀 W8A16/W4A16 量化 | 前缀 W8A16 已有前证"零提速"(M=712 计算型, 见 `v5_action_quant_analysis.md`); W4A16 精度风险高 | 前证/理论 | 高(精度) | 大(不推荐) |
| 8 | 预处理融合(rot90+resize+pack) | 低主频态 prep 25.8ms(新路径), 高主频仅 ~5.7ms; 空间有限 | 实测分段 | 低 | 中 |

**与 <600ms 目标的关系**: 当前生产 warm1 基线约 660ms(推导, P0 隔离基线 666~679ms); P2-1 单独采用预计 ~5ms(生产)/12~20ms(隔离)。要接近 <600ms 需叠加 #3(~18~28ms)+#4(~32.6ms)+#2(~7~9ms), 三者理论合计 ~58~70ms, 但 #3/#4 均需受控实验验证, #6 收益未知。以上均**未预设一定有效**, 且不得在本轮基础上未经批准改生产默认配置。

---

## 复现命令

```bash
# 包自检
cd /userdata/pi05-deploy/p2/p2_host_probe && sha256sum -c SHA256SUMS.txt && python3 -B p2_pack.py samples --rounds 100
# 拆解 / 精度 / 性能(v2) / 诊断 / 零拷贝只读 / 元数据
VPY=/userdata/pi05-deploy/venv/bin/python
SC=/home/linaro/.cline/data/workspaces/chat/apxinf/devlocal/rk1828-pi05-deploy/scripts
$VPY $SC/p2_breakdown.py
$VPY $SC/p2_accept.py
bash $SC/run_p2b.sh        # 4 个独立进程: P522/P533 × fwd/rev
$VPY $SC/p2_diag.py
$VPY $SC/p2_zerocopy_check.py
$VPY $SC/p2_meta.py
```
