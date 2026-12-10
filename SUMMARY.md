# RK3588 + 双 RK1828 NPU 部署 π0.5: 完整总结

> 最后更新: 2026-12-10 | 状态: LIBERO-10 全任务闭环 **84%**(42/50, 520 步协议), 单次推理 P50 ~1.06~1.17s

## 0. 一页速览

- **目标**: 在 RK3588 EVB + 双 RK1828 NPU 加速卡上部署 π0.5 VLA 模型(~2.3B 参数), 跑通 LIBERO-10 闭环
- **最终成绩**: 10 任务 × 5 种子 = 50 局, **42/50 = 84%**(520 步/局); 300 步协议 62%
- **推理速度**: 从最初的 168s/次 → **~1.06~1.17s/次**(提速 ~150 倍), 全任务抖动 <5%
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
| 工程记录(踩坑全录) | `devlocal/rk1828-pi05-deploy/NOTES.md` |

**转换参数(笔记本 WSL2, rknn3-toolkit2)**:
```python
rknn.config(target_platform='rk182x', float_dtype='float16', core_num=8, dynamic_input=<SHAPES.json>)
rknn.load_onnx(...); rknn.build(do_quantization=False); rknn.export_rknn(...)
```

