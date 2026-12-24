# RK3588 + 双 RK1828 NPU 部署 π0.5: 完整总结

> 最后更新: 2026-12-24 | 状态: LIBERO-10 闭环 **OPT-D 47/50=94% @578ms (P95max 591ms, 新最佳, 已接入生产)** / V5+warm1 FP16 B组 47/50=94% @662ms / V4 46/50=92% @839ms / V5 44/50=88% @803ms; FP8 已归档; P2-3/P2-4/P2-2/P2-7 完成

## 0. 一页速览

- **目标**: 在 RK3588 EVB + 双 RK1828 NPU 加速卡上部署 π0.5 VLA 模型(~2.3B 参数), 跑通 LIBERO-10 闭环
- **最终成绩**: 10 任务 × 5 种子 = 50 局, **47/50 = 94%**(OPT-D, 520 步/局; 与 V5+warm1 FP16 B 组逐局零翻转); 此前 V5+warm1 94% @662ms, V5(7步) 88% @803ms, V4 92% @839ms
- **推理速度**: 从最初的 168s/次 → **~0.58s/次**(OPT-D 闭环 P50 578ms / P95max 591ms, 提速 ~290 倍), 全任务抖动 <5%
- **覆盖**: 一套动态形状模型覆盖全部 10 个任务(6 档前缀长度), 切换 0.1s
- **路线**: 未走 ApxInf Backend trait(逐算子)路线——RKNN3 是图级编译推理, 自建 ctypes FFI 执行路径

## 1. 硬件与约束(实测)

| 组件 | 规格/实测上限 |
|---|---|
| 主机 | RK3588 EVB, 8 核 ARM, 15GB RAM, eMMC 102GB |
| RK1828 卡 ×2 | PCIe 2.0 x1(跨卡传输硬件上限); 每卡可用显存 ~5.1GB(8 核 × 639MB 实测拼装); 单核 639MB(决定模型必须 core_num=8 转换) |
| 推理栈 | RKNN3 runtime v1.2.0, 图/权重分离加载, fp16(do_quantization=False) |

**关键硬件结论:**
- 四模型塞单卡会爆(model_init -3) → 必须双卡分工
- mem_sync 是 RPC 往返, 占跨卡传输耗时的 94%, 数据拷贝仅 3% → **优化要砍 RPC 次数, 不是砍字节数**
- NON_CACHEABLE 内存读输出是垃圾(不可用); ctypes 调 create_mem 必须显式 restype=c_void_p(否则 64 位指针截断段错误)

## 2. 部署架构

```
双相机(224×224×2) → [卡0] SigLIP 视觉塔 → 512×2048 特征
                   → [卡0] 前缀A(Gemma 层0-8) → [卡0] 前缀B(层9-17) → K/V 缓存
                   → [卡1] 动作专家(18层) × 10 步 Euler 去噪 → [10,32] 动作 chunk
执行 chunk[0] → 新观测 → 重规划(receding horizon)
```

- 前缀序列 P = 512(视觉) + 指令 token 数(10~21), 嵌入 ×√2048
- RoPE θ=10000 half-split, 表由主机生成作图输入(前缀 offset=0 [P,128]; 动作 offset=P [10,1,128])
- 非因果全注意力(无 mask), GELU-tanh, adaRMSNorm 调制, 时间正弦嵌入, dt=-0.1
- 动作反归一化: **quantile(q01/q99)**(checkpoint 元数据误标 mean_std, 实测 L2 差 5.6 倍)
- LIBERO env 图像上下颠倒: **需转 180°**(相关系数 -0.03→0.78 实证)

## 3. 性能优化全录(按时间线, 含被证伪项)

| # | 优化 | 单次推理 | 状态 |
|---|---|---|---|
| 0 | 工具链直跑(每步重新加载模型) | 168 s | 起点 |
| 1 | ctypes FFI 常驻(librknn3_api 直调, 模型只载一次) | 2.81 s | ✅ |
| 2 | K/V 驻留(去噪 10 步共享前缀 K/V 不重传) | 1.27 s | ✅ |
| 3 | 零拷贝定长链(视觉输出裸字节直写前缀输入前512行+主机补文本行; 输出不读回) | **1.112 s** | ✅ P522 基线 |
| 4 | warm-start replan(移位缓存+混噪 α=0.5+t_start=0.5+单步) | 0.90 s | ⚠️ 离线回放仅 1.11×, 且有 2/214 帧夹爪翻转 → 未进生产 |
| 5 | K/V 打包传输(36 路→4 路, sync RPC 72→8) | 传输 207→116ms | ✅ 纳入打包模型 |
| 6 | **动态形状版**(P 变轴, 6 档覆盖 10 任务, set_shape 0.1s) | 1.165 s | ✅ 现役, +4.8% 换全覆盖 |
| 7 | **A 层**(run_raw 免读回+fp16 直传+hidden_mid handoff+t_emb 查表) | 孤立基准零和; **闭环实测 -100ms/步(-8~14%)** | ✅ 现役默认; 教训: 闭环 P50 才是生产口径 |
| 8 | **B 层**(K/V 融合纯平单输入 [36P,256], mem_sync RPC 8→3) | **1013ms(-13.4%)**; 50 局成功率与基线逐局全同(42/50) | ✅ 已采纳为生产配置 |
| 9 | **V4**(分卡+双输入动作+kv_b零拷贝别名) | **839ms**; 四组对照 rel=0.00, 六档矩阵全绿, task8 冒烟行为逐位一致 | ✅ 50局终版 46/50=92% @839ms, 与V2逐局零翻转 |
| 10 | **V5**(调制参数预计算+缓冲切换) | 动作段 -29ms(实测), e2e ~810ms | ✅ 50局终版 44/50=88% @803ms (-36ms vs V4); B组(逐步传)证否 |
| 11 | V3 打包向量化 | +12~16ms 反变慢 | ❌ 证否(字节级一致但负优化) |
| 12 | W8A16/W8A8 量化 | 前缀零提速; 视觉板端全崩 | ❌ 证否(本平台) |

**分段构成(P=522, 现役动态链)**: 视觉 205ms + 前缀A 300ms + 前缀B 260ms + K/V 传输 133ms + 去噪 260ms(26ms/步)。
闭环每步总成本 ~2s = 推理 ~1.17s + MuJoCo 仿真/双相机渲染/录像 ~0.8s(ARM 主机侧)。

## 4. 数值验证体系(每层都有据可查)

| 层级 | 对照 | 结果 |
|---|---|---|
| 三方交叉 | ApxInf CPU 参考 vs 自研 NumPy golden vs 卡端 | golden 一致 1.19e-6 |
| 定长链验收 | 卡端 fp16 vs CPU golden 最终动作 | rel 3.6e-3~7.4e-3, cos>0.99997 |
| 动态 ONNX | ORT fp32 vs torch 参考, 6 档 | 最坏 rel ≤ 2.2e-6 |
| golden 锚点 | P522/533 独立 golden 逐层 K/V | ≤ 3.5e-6 |
| 动态卡链 vs 原定长链 | 摩卡壶真实输入, 完整 10 步 | **rel 1.16e-3, cos 0.99999933** |
| A 层快速路径 | 字节级 + 轨迹级(逐局成功率/步数与基线全同) | rel = 0.0 |

**验证方法论教训(都踩过坑):**
- 验证脚本喂错输入会造假 FAIL(chunk B 必须喂 hidden_mid;golden 锚点必须喂 golden 自己的观测;零图喂视觉塔无法对 golden)
- 同进程卸模型再加载会因 close() 静默失败漏显存 → 跨模型对比拆独立进程
- pkill -f 的模式串会匹配自身命令行 → 用 "patter[n]" 写法
- 编辑"正在跑的 bash 脚本"会因偏移错位执行到旧内容 → 改完必须重启进程
- setsid 包装 PID ≠ 真身 PID,kill 要打真身

## 5. LIBERO-10 闭环评测

**环境**: robosuite 1.4.0 + mujoco 2.3.6 + numpy 1.22.4 + glx 渲染(借桌面 X); 版本错配曾逐一排雷。
**协议**: 每局重置官方初始状态(种子固定); 每步最新双相机观测 → 完整 10 步去噪(关 warm-start)→ chunk[0]; 逐局录像; 逐步推理耗时记录。

### 主结果(50 局 = 10 任务 × 5 种子[7,8,9,10,11])

| 任务 | P | 300步 | 520步(失败局重跑) |
|---|---|---|---|
| 0 汤+酱进篮 | 526 | 2/5 | 4/5 |
| 1 奶酪盒+黄油 | 526 | 4/5 | 5/5 |
| 2 开炉放壶 | 526 | 4/5 | 5/5 |
| 3 黑碗进抽屉 | 528 | 5/5 | 5/5 |
| 4 双杯分盘 | 533 | 4/5 | 5/5 |
| 5 书进收纳盒 | 528 | 5/5 | 5/5 |
| 6 白杯+布丁 | 532 | 3/5 | 4/5 |
| 7 汤+奶酪盒 | 527 | 1/5 | 3/5 |
| 8 摩卡壶上炉 | 522 | 0/5 | 1/5 |
| 9 杯子进微波炉 | 526 | 3/5 | 5/5 |
| **总计** | | **31/50 = 62%** | **42/50 = 84%** |

推理延迟: 全任务 P50 1156~1203ms(原路径)/ 1004~1085ms(快速路径), P95 ≤ 1248ms。

### 闭环对照终版(V2 生产链, 同任务同种子, 各 50 局@520 步)

| 去噪步数 | 成功率 | 推理 P50 | P95max |
|---|---|---|---|
| 10 步 | 42/50 = 84% | 988ms | 1017ms |
| 8 步 | 45/50 = 90% | 931ms | 961ms |
| **7 步(生产采纳)** | **46/50 = 92%** | **903ms** | 931ms |
| 6 步 | 44/50 = 88% | 876ms | 904ms |
| 5 步(V2 前传输路径) | 38/50 = 76% | 868ms | 900ms |

步数-成功率单峰响应: 84% / 90% / **92%** / 88% / 76%, 峰在 7 步。
(早期基线对照: 原定长零拷贝链 10 步原路径 84% @ ~1170ms。)

### V4/V5 闭环对照终版(各 50 局@520 步, 7 步去噪, 2026-12-18)

| 组 | 成功率 | 推理 P50 | P95max | 平均步数 | 逐局翻转 vs V2 |
|---|---|---|---|---|---|
| V2 基线 | 46/50 = 92% | 903ms | 931ms | 289 | — |
| **V4 分卡+kv_b零拷贝** | **46/50 = 92%** | **839ms** | 864ms | 289 | **零翻转**(50/50 全同) |
| V5 调制预计算 | 44/50 = 88% | 803ms | 838ms | 308 | t6-2 / t7+1 / t9-1 |

- V4: 布局优化, 数值零扰动(逐局行为级等价), 纯收益 -64ms(-7.1%)
- V5: 数值微变(验收 rel 1.5e-3 属 fp16 噪声档)换 -36ms; 净 -2 局在 50 局统计噪声内(σ≈2.1), 翻转集中在停滞边缘任务
- 详细报告: `results/nightly_v4_report.md`, `results/nightly_v5_report.md`, 逐局 JSON 同目录

### FP8 专项结论(2026-12-18, 已归档)

- 板端+笔记本双侧核查: RKNN3 1.2.0 **无可用 FP8 路径**——Toolkit 22 次 FP8 build 全失败(不支持 FP8 DeQuantize/类型映射), KV 缓存允许组合仅 Float16/Int4_to_F16/Int8_to_F16; 运行库 MatMul 枚举仅 FP16/INT8/INT4 组合, FP8 仅存在于 dtype 名表(公共枚举/格式层)
- 详见 `docs/fp8_capability_audit.md`(保留厂商确认可能, 暂不投入)

### 下一阶段分析(V5 后, 2026-12-18)

- 动作专家瓶颈判定: M=10 小 M, 权重带宽型(623MB/步 @ 29GB/s 贴顶), 与前缀(M=712 计算型)机理不同
- W8A16 动作专家预测 -5~-9%(728~764ms), 值得转一次标定带宽模型; W4A16 待 W8A16 验证
- P0 方向: warm-start A/B(官方先验 1步+warm≈10步成功率, 开关已备)
- 详见 `docs/v5_action_quant_analysis.md`

### FP8 自定义算子路线研究(2026-12-21, 不可行)

- 自定义算子= RK182X 协处理器 CPU 核(C908V RISC-V/RVV)纯 C 插件, target 枚举只有 CPU; 无 NPU kernel 开发/调用入口
- FP8 仅存在于 dtype 枚举与内部 kvcache 枚举; MatMul API 无 FP8 且不支持 RK182X; Toolkit quantized_dtype 允许列表无 FP8
- 详见 `docs/fp8_custom_op_research.md`(待厂商确认 7 问已列)

### P0 warm-start 实验(2026-12-21, 待 50 局闭环)

- 实现: 暖启动调制表用 ApxInf CPU 管线生成(t=0.5/0.25/1/3/1/6), 设备对拍全过; `EVAL_WARM_N` 开关进评测脚本
- 性能(P522/P533 正逆序一致): A(7步) 811~827ms → **B(warm1) 666~679ms(1.21×)** / C(warm2) 690~704ms(1.17×) / D(warm3) 715~727ms(1.13×)
- 精度(214 帧回放): B 首动作 rel 中位 0.121 / C 0.059 / D 0.090; 夹爪==gt B/C 173/214 vs A 181; **D 段2 夹爪异常(3/54)不可取**
- 推荐: B(warm 1步) 进 50 局闭环; C 备选; 详见 `results/warmstart_p0_results.md`

### B 组 warm-start 闭环冒烟(2026-12-21, 3/3 通过)

- 配对种子(V5 成功局): task4 s7 242→235步, task6 s7 260→249步, task8 s9 483→433步; 全部成功
- 推理 P50 656~667ms / P95 668~677ms(冷启动步 ~810ms); 夹爪方波干净, 无停滞/无漂移
- 详见 `results/warmstart_b_smoke.md`, 数据 `results/warmstart_b_smoke/`

### P1 W8A16 动作专家验证(2026-12-21, 未进生产)

- 包校验+模型核查全过; attrs 与 FP16 逐项相同; kv_b 对齐逐档相等→零拷贝适用; 内存 Weight 594→325MB(-45.3%)
- 性能: 7步 e2e 826→812 / 814→801 (-13~-14ms, -1.7%); warm1 679→676 / 667→665 (-2ms, -0.3%); 单步纯推理 23.0→21.0ms(-8.7%)
- 精度: 六档对拍 vel rel 2.0~2.8e-3; 214 帧回放首动作 rel 中位 1.19e-3/2.26e-3, 夹爪翻转 0
- 结论: 独立有效但小; 不建议为 0.3% 单独换生产; 详见 `results/p1_w8a16_results.md`

### P2 视觉打包优化 + 零拷贝可行性 + 前缀瓶颈(2026-12-21)

- 包自检过; 生产预处理确认为 uint8 RGB(8-bit 网格偏差 1.53e-5)
- 精度: 214 帧新旧打包输入字节(含填充)/视觉输出/最终动作 **全部字节级一致**(max diff 0.0, 夹爪 0, 非有限 0)
- 性能(修正版 v2, 4 进程正逆序): 新打包 B 一致快 12~20ms(P522 fwd -17.6/rev -12.1; P533 fwd -20.4/rev -14.8), CPU -13~-20ms/次; 隔离 bench 为主; 生产闭环(高主频)理论收益 ~5ms
  ⚠️ v1 协议因微计时插在计时推理前预热 CPU 使 A 偏快, 原始数据保留并说明
- 视觉塔拆解(P522, 旧路径): resize 25.5 + 归一化 4.5 + pack 24.4 + memmove 2.0 + sync_in 13.5 + NPU 139.2 + out sync/read 18.6 + vis_to_prefix 0.9 + tok_sync 9.0ms
- 零拷贝只读核查: dtype/layout/stride/core_id 全同; aligned 2097152 ≤ prefix_in 2138112~2183168(6 档); 尾部 offset 恰 2097152 无覆盖; plan_size/绑定行为未实测, 未做绑定
- 前缀瓶颈: prefixA 196.6 / prefixB 192.2 纯 NPU; hidden_mid 跨卡 21.7 串行; kv_a worker 27.4 完全重叠, kva_sync 32.6 暴露未重叠; 无 per-op 数据; 8 核权重均摊
- 详见 `results/p2_results.md`, 数据 `results/p2_host_pack/`

### V5+warm-start B/C/D 闭环终版(各 50 局@520 步, 7 步冷启动 + warm N 步, 2026-12-22)

| 组 | 成功率 | 推理 P50 | P95max | 平均步数 | 总墙钟 |
|---|---|---|---|---|---|
| V5 (7步) | 44/50 = 88% | 803ms | 838ms | 308 | 5.7h |
| **B (warm1)** | **47/50 = 94%** | **662ms** | 689ms | 295 | 5.0h |
| C (warm2) | 44/50 = 88% | 686ms | 713ms | 292 | 4.9h |
| D (warm3) | 46/50 = 92% | 710ms | 746ms | 288 | 5.0h |

- 逐局翻转 vs V5: B 净 +3(t6s8/t6s10/t8s7/t9s9 得, t3s10 失); C 净 0(t6s8/t6s10/t9s9 得, t6s7/t7s8/t7s9 失); D 净 +2(t6s8/t6s10/t8s7 得, t7s9 失)
- B 组除 task3 4/5 外其余 9 任务全 5/5; task6 3/5→5/5, task8 2/5→3/5, task9 4/5→5/5
- 结论: B(warm1) 速度 662ms(-141ms vs V5)且成功率 94% 高于 V5/V4; C 与 V5 持平; D 92% 但速度/成功率均不如 B
- 详见 `results/nightly_v5warm_bcd_report.md`, 单组 `results/nightly_v5warm_{b,c,d}_report.md`, 逐局 JSON `results/nightly_v5warm_*_7step_eval_dyn_report.json`

### OPT-B/C/D 50局闭环 + OPT-D 生产接入(2026-12-24)

| 组 | 成功率 | 推理 P50 | P95max | 平均步数 | 墙钟 |
|---|---|---|---|---|---|
| V5(7步) | 44/50 = 88% | 803ms | 838ms | 308 | 5.7h |
| FP16 B组(warm1) | 47/50 = 94% | 662ms | 689ms | 295 | 5.0h |
| OPT-B (+P2-7 KV_A 补同步交叠) | 47/50 = 94% | 608ms | 626ms | 295 | 4.8h |
| OPT-C (+P2-2 视觉零拷贝) | 47/50 = 94% | 611ms | 626ms | 295 | 4.7h |
| **OPT-D (两项组合, 现生产默认)** | **47/50 = 94%** | **578ms** | **591ms** | 295 | 4.5h |

- 三组相对 FP16 B 组 **逐局零翻转(50/50 全同)**, 失败局同为 t3s10 / t8s8 / t8s10; OPT-D 首次达成 <600ms 目标(较 FP16 B -84ms / -12.7%)
- 构成: V5 FP16 + warm1 + P2-4 视觉塔图块输入(patches [512,588] FP16, -81.25% 输入缓冲) + P2-2 视觉输出→前缀A同卡 offset0 零拷贝(文本行常驻) + P2-7 KV_A 补同步移入 worker 与前缀B交叠(暴露 32ms→0.2ms, 前缀B计算不被拖慢)
- 精度: 六档×214 帧逐字节一致(视觉/前缀/动作/夹爪), 尾部文本完整; 无驱动异常
- P2-3 前缀A less_subgraph: 精度 fp16 噪声档但性能负优化(+14~19ms), 不采用; P2-4 视觉塔 patches: 逐位等价, 隔离 -25.6~-33.5ms; P2-2 零拷贝: 逐字节等价, 隔离 -37.5~-43.8ms; P2-7 KV_A 交叠: 逐字节等价, 隔离 -22.6~-41.3ms (组合 D -63.8~-70.8ms)
- 生产接入: `scripts/run_closed_loop_dyn.py` 已替换为 OPT-D 实现(旧版备份 `run_closed_loop_dyn_legacy.py`); 启动 `scripts/production_optd_launch.sh`; 模型路径/SHA256/环境变量/回退见 `docs/production_optd_config.md`
- W8A8 视觉塔(仅测时/精度): 速度 620ms 但 50局 0/50(0%), 精度彻底失败, 不采用
- 报告: `results/p22b_zerocopy_results.md`, `results/p23_p24_results.md`, `results/p27_kva_overlap_results.md`, `results/nightly_v5opt_bcd_report.md`

### V4 架构(零拷贝 K/V 直传, 2026-12-17 验证完毕)

- 布局: 卡0=视觉+前缀A;卡1=前缀B+动作专家; 动作专家改双 K/V 输入(kv_a/kv_b)
- 机制: 前缀B 输出与动作 kv_b 输入共享同一块卡上内存(偏移0别名), 生产者直写、消费者直读
- 驱动规则实测: 同卡偏移0别名✅ / 非零偏移被无视(写基底)❌ / 跨卡输出别名挂死❌ / 跨context同卡直传✅
- 四组对照(P522): A基线978 → B双输入968(拆分免费) → C分卡990(+12) → **D零拷贝901(-77净)**; 全部 rel=0.00
- 闭环冒烟(task8×3局): 与 V2 同局同成败同步数; 生产口径 **839ms**(V2 903 → -64ms)

**失败分类**:
- 步数不足型 11 局: 520 步重跑全部救回(311~504 步完成) → 协议问题, 不是模型问题
- 停滞型 8 局(task 8×4, task 7×2, task 0×1, task 6×1): 抓到物体后不再推进 → 策略层面短板(链路数值已证清白: 该任务输入上 rel 1.16e-3)

## 6. 文件索引

| 内容 | 位置 |
|---|---|
| 现役模型(动态打包) | `/userdata/pi05-deploy/converted_dyn_packed/` |
| P522 定长回归基线 | `/userdata/pi05-deploy/converted_inst/` |
| checkpoint+tokenizer | `/userdata/pi05-deploy/models/` |
| 评测脚本 | `scripts/run_closed_loop_dyn.py`(EVAL_FAST/EVAL_SEEDS/EVAL_MAX_STEPS/EVAL_RETRY/EVAL_OUT) |
| 基准/验收 | `scripts/bench_dyn_latency.py`, `bench_dyn_fast.py`, `accept_dyn.py`, `card_dyn_allp.py` |
| 核心 FFI(含动态形状) | `scripts/rknn3_ctypes.py` |
| 评测结果+录像 | `results/closed_loop_dyn/`(主), `closed_loop_dyn_t1_520/`, `closed_loop_dyn_t2_520/` |
| V4/V5 50局终版 | `results/nightly_v4_report.md`, `results/nightly_v5_report.md`, `results/nightly_v*_7step_eval_dyn_report.json` |
| FP8 排查报告 | `docs/fp8_capability_audit.md` |
| FP8 自定义算子研究 | `docs/fp8_custom_op_research.md` |
| V5 后分析(动作专家量化) | `docs/v5_action_quant_analysis.md` |
| P0 warm-start 实验 | `results/warmstart_p0_results.md`, `results/warmstart_p0/` |
| B 组闭环冒烟 | `results/warmstart_b_smoke.md`, `results/warmstart_b_smoke/` |
| P1 W8A16 动作专家 | `results/p1_w8a16_results.md`, `results/p1_action_w8a16/` |
| P2 视觉打包/零拷贝/前缀瓶颈 | `results/p2_results.md`, `results/p2_host_pack/` |
| V5+warm B/C/D 50局终版 | `results/nightly_v5warm_bcd_report.md`, `results/nightly_v5warm_{b,c,d}_report.md`, `results/nightly_v5warm_*_7step_eval_dyn_report.json` |
| OPT-B/C/D 50局终版 + 生产接入 | `results/nightly_v5opt_bcd_report.md`, `results/nightly_v5opt_{b,c,d}_7step_eval_dyn_report.json`, `docs/production_optd_config.md` |
| P2-3/P2-4 前缀A less_subgraph + 视觉塔 patches | `results/p23_p24_results.md`, `results/p2_3_p2_4/` |
| P2-2 第二阶段视觉零拷贝 | `results/p22b_zerocopy_results.md`, `results/p2_2_zerocopy/` |
| P2-7 KV_A 补同步交叠 | `results/p27_kva_overlap_results.md`, `results/p27_kva_overlap/` |
| 生产脚本/回退脚本 | `scripts/run_closed_loop_dyn.py`, `scripts/run_closed_loop_dyn_legacy.py`, `scripts/production_optd_launch.sh` |
| 工程记录(踩坑全录) | `devlocal/rk1828-pi05-deploy/NOTES.md` |

**转换参数(笔记本 WSL2, rknn3-toolkit2)**:
```python
rknn.config(target_platform='rk182x', float_dtype='float16', core_num=8, dynamic_input=<SHAPES.json>)
rknn.load_onnx(...); rknn.build(do_quantization=False); rknn.export_rknn(...)
```

