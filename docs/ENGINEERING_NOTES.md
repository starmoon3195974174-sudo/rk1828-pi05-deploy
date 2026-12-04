# RK1828 + ApxInf PI0.5 部署记录

## 标准延迟卡(固定口径, 汇报统一用此格式)

测量条件(固定): 模型常驻加载完成后 | 真实指令(P522, 10 token) + 真实图像(2视图) | H=10 | 流匹配 10 步 | 卡0: 视觉+前缀A+B, 卡1: 动作 | fp16

```
┌─────────────────────────────────────────────────┐
│ PI0.5 单次推理延迟 (RK3588 + 2×RK1828)           │
├─────────────────────────────────────────────────┤
│ 当前版本: 零拷贝+K/V驻留  (2026-12-04 实测)       │
├──────────────┬──────────┬───────────────────────┤
│ 段           │ 耗时     │ 备注                  │
├──────────────┼──────────┼───────────────────────┤
│ 视觉塔       │ 162ms    │ 卡0                   │
│ 前缀 A+B     │ 503ms    │ 卡0                   │
│ K/V 跨卡传输 │ 207ms    │ 卡0→主机→卡1          │
│ 动作 10 步   │ 240ms    │ 卡1                   │
├──────────────┼──────────┼───────────────────────┤
│ 端到端       │ 1112ms   │ 墙钟                  │
│ 精度         │ rel_L2 7.36e-3, cosine 0.999973  │
│ (vs CPU golden, 最终动作)                      │
├──────────────┴──────────┴───────────────────────┤
│ warm-start replan 模式: ~0.90s (动作段 1 步)     │
│ 模型常驻加载: 61.5s (一次性)                     │
└─────────────────────────────────────────────────┘
```

历史版本(同口径回溯): 工具链裸跑 168.1s | FFI 常驻 2.81s | +K/V驻留 1.27s | +零拷贝 1.11s | warm-start replan 0.97s


日期: 2026-11-24
目标: RK3588 EVB + 2×RK1828 上用 ApxInf 部署 PI0.5，记录基准性能，评估优化空间。
ApxInf commit: 5a75c5f8a6a7ee24247b33f4e7180077ec695b07 (main)

## runtime 包核验(2026-11-25 15:25)

rknn3-runtime_v1.2.0.tar.gz(网盘 /11/驱动资料/v1.2.0/工具/)已解压到 vendor-docs/runtime/rknn3-runtime/:
- **头文件**: rknn3-api/include/rknn3_api.h ✅(FFI 就绪)
- 库: rknn3-api/{Linux/aarch64,Linux/x86_64,Android,Windows,macos}/librknn3_api.so
- **版本与板端逐字节一致**: 包内 lib b4806e01 == 板端 b4806e01; 包内 proxy d9457bb6 == 板端 d9457bb6 → 板端即官方 v1.2.0 发布组合,rknn-smi 故障与版本无关(另查)
- 示例源码: rknn3_model_test_demo(含 CMakeLists + build-linux.sh + cnpy)、rknn3_llm_cli、custom_op、session 等
- demo 设备选择: find_devices → 默认 devices[0]; 双卡需改源码选 devices[1](源码在手可改)

**rknn3_model_test 输入契约(README_CN 核实)**: 输入/输出均为标准 npy(cnpy 解析), 多输入 `#` 分隔; golden 输出传入后自动算余弦相似度; loop_count 计时; chunk_size_mb 流式加载。
→ block0 上卡命令已备: `rknn3_model_test vision_block0.rknn vision_block0.weight "" input0.npy golden0.npy 0 20`
  (input0.npy/golden0.npy 已生成于 results/block_ref/)

## 厂商文档核验结论(2026-11-25, v1.2.0 文档已从网盘下载到 vendor-docs/)

来源: 网盘 /11/驱动资料/v1.2.0/{文档,工具,驱动}; 板端 runtime 与文档同为 v1.2.0(2026-10-22 发布) ✅

**算子约束(07 文档, RK182X 节):**
- exNorm: mode=layer 即 LayerNorm(带 gamma/beta), dtype ∈ {int8, fp16, **bf16**}; NPU 子图 axes 主要支持 [1]/[1,2,3]
- exMatMul: Y=A·B+C(bias 可选), 支持 per-channel/group32/64/128 量化, dtype ∈ {int8, **fp16**}(无 bf16!)
- exSDPAttention: 对应 aten::scaled_dot_product_attention, 可选 mask, dtype ∈ {int8, fp16, bf16}
- exGelu / exRoPE / exPagedAttention / exSoftmax 均存在
- **结论: 全部 NPU 计算无 fp32; 视觉块转换选 float_dtype='float16'(exMatMul 限制), exNorm 兼容 fp16**

**转换 API(03 文档, 已核实非猜测):**
```python
from rknn.api import RKNN
rknn = RKNN(verbose=True)
rknn.config(target_platform='rk182x', float_dtype='float16')
rknn.load_onnx(model=...)
rknn.build(do_quantization=False)   # 浮点免校准集
rknn.export_rknn('x.rknn')          # 图/权重分离
```
- 另有 PyTorch Simulator(target='simulator')可在开发机预验精度(逐层 accuracy_analysis)

**Runtime C API(05 文档):**
- rknn3_find_devices → rknn3_devices{n_devices, devices[].id}
- rknn3_init(&ctx, &extend), extend.device_id="0000:01:00.0" 选卡(与厂商 --device-id 一致)
- 内存: rknn3_create_mem/mem_sync/...; KV: rknn3_set_kvcache_{pages,mem,group}(KV 驻留卡内可行!)

**发布说明(00):** RK182X 协处理器 PCIe 模式即本平台 ✅; **"MatMul 独立调用接口仅 RK3572"** → 证实 RK1828 不能做逐算子后端(与用户已知一致); PI0.5/VLA 不在官方支持模型列表(需自定义转换, 符合预期)

**驱动包**: /11/驱动资料/v1.2.0/驱动/ 有 rknn3-rk182x-m2_v1.2.0_arm64.deb 和 installer(与板端已装组件同源, 可用于后续对齐 commit)

## 完整视觉编码器导出+CPU基线(2026-11-25 14:15, 板端)

- vision_full.onnx: 1.66GB 单文件(27层 SigLIP-SO400M + projector, 静态输入 [2,3,224,224] 归一化图像 → [512,2048])
- onnxruntime 对拍 torch 参考: max_abs=3.05e-4, rel_l2=1.1e-6 ✅
- **CPU 基线时延(板端, torch f32, 3次): min 5003ms / mean 5040ms**; ORT ~5.5s
  → 对照: 厂商 Qwen3-VL ViT 上 RK1828 单卡 98ms → 上卡预期 ~50 倍加速量级
- 产物: /userdata/pi05-deploy/results/vision_full/(io_full.npz golden, meta, cpu_bench.json, ort_out_full.npz)
- 坑: torch.onnx.export 大模型默认外部数据散落一堆 sidecar → 需 onnx.load 后 save_as_external_data=False 合并
- 修复: 位置嵌入按视图平铺(repeat(VIEWS,1), 对齐 cpu_pi05 的 i%(n*width)); projector 键匹配改 startswith

## 单 block 三向对拍完成(2026-11-25 11:01, 板端)

输入: seed=7 randn [256,1152] f32(三向共用同一输入)
| 比较 | max_abs | rel_l2 | cosine | 结论 |
|---|---|---|---|---|
| torch f32 vs numpy f64 golden | 6.9e-5 | 9.6e-7 | 1.000 | ✅ 语义一致 |
| onnxruntime(ONNX) vs golden | 2.7e-5 | 4.1e-7 | 1.000 | ✅ PASS(<1e-4) |

产物(/userdata/pi05-deploy/results/block_ref/):
- vision_block0.onnx (61MB, opset17, 静态 [256,1152]→[256,1152])
- 算子统计: LayerNormalization×2, Gemm×6, MatMul×2+Softmax(SDPA分解), GELU-tanh 已分解为基础算子 → 全是标准 ONNX 算子
- io_block0.npz(golden), block0_weights.npz, torch_ref_block0.npz, ort_out_block0.npz, report.json
- 教训: 曾误覆盖 golden 输入导致 torch-vs-torch 空对拍; 已修正流程(io 文件只由 make_block_reference.py 生成)
- 环境: 板端 venv 已装 torch 2.14.1+cpu / onnx+ort 1.23.2 / safetensors 0.8.0(仅用于导出与验证, 非 Toolkit)

下一步(RKNN3 转换)只欠: x86_64 转换机(WSL2) + 厂商 toolkit wheel + 算子约束文档核对。

## 完整视觉塔首次上卡失败与根因(2026-11-26 10:06)

- 现象: rknn3_model_init ret=-3, `MODEL_SETUP fail, ack = ACK_FAIL`(普通模式和 chunk=512MB 流式均同)
- 日志: vision-full-test/run_full_20261126_100610.log, run_full_chunk512_*.log
- **根因(v1.2.0 API 文档原文)**: `core_num` 默认 0=自动, 但 **load_onnx 自动模式只用 1 个 NPU 核**(load_llm 才用 8 核); 单核内存 ~639MB(卡上 Node0~7 各 619~639MB), vision_full fp16 权重 832MB > 639MB → 卡端拒绝
- block0(30MB)能过正因为小于单核内存
- **修复**: 转换时 `rknn.config(target_platform='rk182x', float_dtype='float16', core_num=8)`(文档注明 Transformer 类模型可按需设核数); convert_onnx_to_rknn.py 已加 --core-num 参数(默认 8)
- 待办: 转换机用 core_num=8 重转 vision_full → 回传重测

## 前缀层0上卡验证 ✅(2026-11-26 14:12, 卡0)

- 包: pi05_prefix_layer0_RK1828_core8_board.zip(U盘); 命令: `rknn3_model_test prefix_layer0.rknn prefix_layer0.weight 0xff input0.npy "golden_hidden.npy#golden_k.npy#golden_v.npy" 0 1`
- 日志确认 **Core number: 8** ✅; 输入 f32→fp16 自动转换
- 精度(逐路, vs numpy golden):
  | 输出 | 形状 | max_abs | rel_l2 | cosine |
  |---|---|---|---|---|
  | hidden_out | [516,2048] ✅ | 1.016 | 9.64e-4 | 0.99999975 |
  | k_out | [516,1,256] ✅ | 0.0177 | 1.16e-3 | 0.99999933 |
  | v_out | [516,1,256] ✅ | 0.0150 | 1.10e-3 | 0.99999939 |
  全部有限 ✅; 工具自报 cosine 1.00000/0.99999/0.99999 与独立核算一致
- 时延(1次): run 27.4ms / 输入同步 8.7ms / 输出同步 27.5ms(5.2MB 输出转换)/ 总 63.6ms
- 实测 K/V 已留存: results/prefix_kv_rknn/layer0_{k,v,hidden}_rk1828.npy(供动作专家接入)
- 日志: prefix-layer0-core8/run_prefix_layer0_20261126_141143.log; 报告 report_prefix_layer0_rk1828.json

## 整段前缀导出 OOM 与分块决策(2026-11-26 14:30)

- f32 整段(18层, 权重~8GB)导出被 OOM killer 杀掉(journal 实锤, VSCode scope 进程被杀)
- 决策: 分两块各 9 层(chunk A: prefix_in→hidden_mid+KV0..8; chunk B: hidden_mid→KV9..17), 单块 ~4GB f32, 走已验证的 f32-ONNX→fp16 转换路径
- hidden_mid 由 torch f32 前向产出, 同时作 chunk B 输入与 golden
- 教训: export 脚本要在模块级 import torch(函数内闭包引用翻车一次); 后台任务用 set -o pipefail 才能拿到真实退出码
- 教训2: torch.onnx.export 的外部数据 sidecar 固定命名 `_Constant_NNNN_attr__value`, 同目录导两个模型必然互相覆盖 → 每个模型独立子目录; 单文件合并仅限 <2GB(protobuf 硬限制)
- 动作专家单步导出脚本已备(export_action_step.py, 输入 state+t_emb+36路前缀KV → velocity)

## 动作专家 ONNX 验证通过(2026-11-26 15:4x)

- silu 修复后: ORT vs 新 golden velocity: **max_abs=8.3e-7, rel_l2=2.4e-7, cosine=1.0000000000** → PASS
- action_step.onnx 语义确认正确; golden_velocity.npy 已刷新
- 转换输入: state[10,32] + t_emb[1,1024] + 36路前缀K/V, 输出 velocity[10,32]

## 动作专家 golden 的 silu bug(2026-11-26 发现)

- 动作专家 ONNX 对拍 rel_l2=2.2e-2 → 逐段排查(torch 路径与逐层对拍均正常)→ **根因在 numpy 参考实现的 silu 写错**(正半轴漏乘 sigmoid; torch/ONNX 一直是对的)
- 修复: make_prefix_action_reference.py 的 silu 改为标准 x/(1+e^-x), 重生成两份参考(velocity 更新; 前缀 K/V 路径无 silu 不受影响)
- 教训: "golden 对拍"的意义就在于抓这种错——参考实现也可能是错的一方, 双向交叉验证(块级 torch↔numpy、逐层 numpy↔torch)不可省

## 里程碑 D 第一步(2026-11-26 11:17): 前缀+单步动作专家参考验证

- 接口契约文档: docs/prefix_action_interface.md(代码位置+形状+dtype 已固化)
- 参考实现: scripts/make_prefix_action_reference.py(NumPy f64, safetensors 流式按层读, 峰值内存安全)
- 固定输入: tokens=[2,105,2364,107](占位 id, 真实分词器待下载——google/paligemma 是 HF 受限仓库, hf-mirror 拒绝), prefix_len=516(512 视觉+4 token), noise seed=7 [10,32], t=1.0(10步 Euler 第一步)
- **视觉 FP16 误差传导实验**:
  - 基线: CPU(torch) 视觉特征 → velocity
  - 替换: RK1828 实测视觉输出(rel_l2=0.00435)→ velocity
  - 结果: **velocity rel_l2=0.00097, cosine=0.9999995** → 视觉 fp16 误差传导到动作端**缩小约 4.5 倍**, 上卡方案数值可行
- 前缀层0已导出 ONNX + golden(自检 torch vs numpy golden: k 1.5e-4/v 1.0e-5 ✅; ORT rel_l2 6e-7 ✅)
  转换包: /userdata/pi05-deploy/results/pi05_prefix_layer0_for_convert.zip(217MB, sha256 92c3574f…)
- 文档核实: 动态 shape 支持(config dynamic_input 多组形状 + rknn3_set_shape 运行时切换) → 前缀 LM 变长 prompt 可行; KV cache 跨模型共享无文档证据 → 动作专家按显式 K/V 张量输入设计(fp16 KV ~10MB/次推理, PCIe 开销可接受); 同卡 device-mem 直传待 FFI 验证

## 完整视觉塔上卡成功(core8 重转后, 2026-11-26 10:52)

- 包: pi05_vision_full_RK1828_core8_board.zip; SHA-256 与 manifest.json 逐字节一致 ✅
- 命令: `rknn3_model_test vision_full.rknn vision_full.weight 0xff input0.npy golden0.npy 0 N`
  (core_mask 语义依据 v1.2.0 包内 README_CN.md; manifest.run_core_mask=0xff; 日志确认 "Core number: 8")
- 输入布局: NCHW f32 → NC1HWC2 fp16(toolkit 自动插 exInputProc 转换)
- **精度(vs golden, [512,2048] 全部有限)**: max_abs=0.756(absmax 154), mean_abs=0.0126, **rel_l2=0.00435**, **cosine=0.9999907** → PASS
- **时延(预热5次后正式20次, 全程稳定)**: 推理 run avg **139.04ms**; 输入同步 13.06ms; 输出同步 8.94ms; **端到端 161.04ms**
- 20 次循环输出 checksum 恒定(0xa58135454df3de25) → 确定性好
- 日志: vision-full-core8/run_full_core8_*.log, bench_full_core8_20loops_*.log; 报告 report_full_core8.json
- 对比: CPU torch f32 5040ms → RK1828 fp16 139ms = **36 倍加速**; 厂商 Qwen ViT 98ms 更快(其模型更小/调优更好)
- 有效算力估算: ~410 GFLOP / 139ms ≈ 2.9 TFLOPS fp16

## 里程碑 D 分段上卡验证 ✅(2026-11-26/27)

转换机(WSL2)产出经 sha256 校验(三个包全 OK), 卡0 8核 smoke 全过:
| 段 | 输出数 | 最坏 cosine | run | 端到端(含同步) |
|---|---|---|---|---|
| prefix_chunk_a(层0-8) | 19(hidden_mid+9×KV) | 0.99994 | 227.5ms | 294.6ms |
| prefix_chunk_b(层9-17) | 18(KV) | 0.99997 | 202.6ms | 274.6ms |
| action_step(单步) | 1(velocity) | 0.9999985 (rel_l2=0.0018) | 19.3ms | 80.0ms(输入同步 59.6ms 占大头: 38 个输入) |

单次全推理估算(单卡): 视觉 161ms + 前缀 570ms + 动作 10×80ms ≈ **1.53s 端到端**(NPU 纯算 ~760ms)
优化方向: ① 动作专家 10 步的前缀 KV 输入重复同步(每步 60ms×10) → KV 驻留卡内或合并输入; ② 前缀两段串行可合并为一次调用; ③ 双卡分工(视觉+前缀 vs 动作循环)

证据: /userdata/pi05-deploy/converted/{prefix_chunk_a,prefix_chunk_b,action_step}/smoke.log + report_action_step_rk1828.json

- **D-基线. 单卡 10 步端到端联调: ✅ 数值链路达成 (2026-11-27 14:47)**
  - 编排: scripts/run_e2e_single_card.py(每段独立目录, rt_output*.npy 串联)
  - 输入固定: seed7 图像 + 占位 token[2,105,2364,107] + seed7 噪声; t=1.0..0.1, dt=-0.1
  - **最终动作 vs CPU golden: rel_l2=3.6e-3, cosine=0.999993, 有限 ✅**
  - 逐步 velocity rel_l2: 1.9e-3→5.1e-3(缓增, 末步状态量小所致, 无发散); 前缀 K/V 最坏 cosine 0.999553
  - **墙钟 168.1s**: 模型初始化占 ~145s(13 次调用×7-20s), 纯 NPU 推理 ~763ms, 同步 ~730ms
  - 若模型常驻: 单次推理 ≈ 1.5s(与估算一致) → 优化方向: FFI 常驻 + KV 免重传
  - 范围声明: 占位 token + 随机图像 → 仅数值链路正确性; 语义正确性需真实分词器+LIBERO 评估
  - 证据: /userdata/pi05-deploy/e2e_single_card/(e2e_report.json, e2e_compare_report.json, 各段 run.log)

- **D-FFI. 常驻封装 + 双卡分工: ✅ 达成 (2026-11-27 15:5x)**
  - rknn3_ctypes.py: ctypes 直调 librknn3_api.so(rknn3_init/load/init/query/create_mem/mem_sync/run), 无 C 编译
  - 关键修复: ① create_mem 必须显式 restype=c_void_p(默认 c_int 截断指针→段错误); ② NC1HWC2 输入打包(视觉模型, 按 demo 源码 NCHW→[N,C1,H,W,C2] 通道补零); ③ core_mask 按模型核数自适应(load 后 query CORE_NUMBER); ④ 四模型单卡显存放不下 → 动作专家拆卡1
  - **结果: 与 subprocess 单卡版逐位一致(max_abs=0.0); vs CPU golden rel_l2=3.6e-3, cosine=0.9999935**
  - **耗时: 常驻加载 63.7s(一次) → 推理链路 2.81s/次**(视觉181+前缀A 352+前缀B 348+动作10×188ms)
  - 对比 subprocess 版 168.1s/次 → 服务化后提速 60 倍
  - 动作步 188ms(FFI) vs 80ms(工具): Python 侧 38 路输入 fp16 转换+逐路 sync 的开销 → 后续可优化(批量转换/异步)
  - 证据: e2e_ffi/ffi_report.json, logs/e2e_ffi3_*.log

## 阶段4: 双卡流水线吞吐(2026-12-03)

- 串行(4请求逐条完整链): 4.37s → 0.915 req/s
- 流水线(卡0视觉+前缀 ∥ 卡1上一请求动作循环): 3.44s → 1.162 req/s
- **吞吐加速比 1.27x; 精度不变(与串行逐位一致, rel_l2=3.62e-3)**
- 结论: 双卡改善**吞吐**不改善单请求延迟(串行依赖链); 瓶颈在卡0段(885ms vs 卡1 215ms), 理论上限 = (885+215)/885 = 1.24x, 实测 1.27x 达标
- 若要更大吞吐收益: 把动作专家移到卡0、前缀分卡(两半各一段)或视觉/前缀分摊两卡 → 均衡后上限 ~2x
- 证据: baseline/dual_card_pipeline.json, logs/dual_pipe_*.log
- **均衡分工实测(后缀 B+动作在卡1)**: 串行 0.695 → 流水线 1.018 req/s(加速比 1.46x 更高, 但绝对吞吐 1.018 < 不均衡 1.162)——跨卡主机往返抵消均衡收益 → **生产配置维持不均衡分工**。证据: baseline/dual_card_balanced.json
- 另: 视觉输入打包向量化实验回滚(向量化 11ms 比循环 5ms 慢; test_pack_equiv.py 存证)

## 完整真实指令接入 ✅(2026-12-04, 里程碑收尾)

- P522 三模型(前缀A/B+动作专家)转换回传, sha256 全过(清单 CRLF 问题手动核对), 冒烟全过(cosine≥0.99998)
- **端到端(真实图像 + 真实指令 "put both moka pots on the stove" 10 token, P=522)**:
  - 最终动作 vs CPU golden: **rel_l2=7.36e-3, cosine=0.999973, 范数比 1.0005, 全有限** ✅
  - 逐步 velocity rel_l2 1.6e-3→5.8e-3, 无发散
  - 耗时: 常驻加载 61.8s, 推理墙钟 **1.42s**(视觉176+前缀776+动作227ms)
  - 证据: real_image_20261127_162724/card_run_inst/(run_report.json + 每步 velocity/state)
- 磁盘险情处理: /userdata 曾写满 100% → 删除失败USB传输的残留 zip(10.5G)+ 解压失败重提 → 恢复
- 至此 A/B/C/D + 真实指令全链路数值验证完成; 语义成功率需 LIBERO 仿真/实机(未做)

## Warm-start partial flow(借自 ApxInf 官方算法, 2026-12-04)

- 机制(按 doc/run_warmstart_with_onestep.md): 动作块移位缓存+尾部重复+噪声混合(α=0.5)+部分流(t_start=0.5)+单步去噪
- golden: make_warmstart_reference.py(NumPy f64, 3 次 replan; replan0 冷链与真实指令 golden 差 1.5e-8 自检通过)
- 卡端(P522 模型): 冷10步 234ms → warm1步 **22ms(10.9×)**; rel_l2 7.4e-3/8.3e-3/8.4e-3, cosine≥0.999965
- 端到端延迟三档: 冷推理 1.42s / warm replan(新观测) ~0.97s / 同观测 replan ~25ms
- 瓶颈剩余: 前缀 LM 776ms(80%)——再压需重切分模型
- 证据: results/warmstart_ref/(golden), results/warmstart_card/(卡端+report.json), scripts/run_warmstart_card.py
- 边界: 任务成功率影响属 LIBERO 评估范畴(官方 Thor/Orin 实测过小损失), 我们只验证了卡端数值正确

## 零拷贝优化(2026-12-04)

- 手段(rknn3_ctypes 新增): set_input_bytes/get_output_bytes(裸字节无转换)、run_raw(中间段不读回)、handoff(模型间裸字节直拷)
- 链路: 视觉输出→前缀A输入部分写(前512行视觉+主机补10行文本嵌入)、前缀A→B hidden_mid 直传、36路K/V跨卡裸字节
- **端到端 1271ms → 1112ms(省 159ms; 对真实指令版 1.42s → 1.11s 省 ~310ms)**
- **数值逐位不变**: 最终动作 rel_l2=7.36e-3 cosine=0.999973 与非零拷贝版完全相同
- debug 读回开关保留(--debug 全量中间量落盘)
- 证据: real_image_20261127_162724/card_run_inst_zc/report.json
- 诚实说明: 跨卡 K/V 仍需过主机(两卡内存不互通), 只是免了转换; 剩余主机开销 ~240ms(主要是 K/V 跨卡 207ms)

## 阶段2: 真实样本验证(2026-11-27)

- **真实图像数值一致性 ✅**: test.jpg(单张, 两视图复用) + 测试 token, 卡端 vs CPU golden
  - 最终动作: rel_l2=4.56e-3, cosine=0.9999897, 范数比 1.0004, 全有限 ✅
  - 逐步: 误差首跳在 step 5(velocity rel_l2 2e-3→1.47e-2, 前缀 K/V 误差在中段调度被放大), 末步回落
  - 耗时: 加载 59.7s + 推理墙钟 1.27s(视觉185+前缀746+动作215ms, K/V 驻留优化生效)
  - 证据: real_image_20261127_162724/(stage2_report.json, card_run/, prefix_ref/, action_10step_ref/)
- **分词器 ✅**: big_vision 匿名地址下载成功, 词表 257152 一致; 惯例=BOS+指令+\n 不填充(ApxInf PromptTokenizer)
- **完整真实指令接入: 分析完成, 未接入**(图形扩长 P=516→522 需重转前缀+动作专家, 清单在 real_instruction_plan.md); 机器人状态离散化编码待核对(checkpoint 的 pi05_prepare_state_tokenizer vs ApxInf Reserved discrete_state)
- 未做: 双卡优化、LIBERO 成功率

## 里程碑状态

- **C. PI0.5 视觉 block0 上 RK1828: ✅ 达成 (2026-11-25 16:15)**
  - 包: ~/Downloads/pi05_block0_RK1828_board.zip(转换机产, fp16, 图0.22MB+权重30.5MB)
  - 命令: `rknn3_model_test vision_block0.rknn vision_block0.weight "" input.npy reference.npy 0 5`
  - 设备: 卡0 0000:01:00.0(自动发现2卡, 默认第一个); 日志: block0-test/run_block0_*.log
  - 时延: run avg **25.77ms**, input sync 3.0ms, output sync 3.5ms, total 32.3ms(5次稳定)
  - 精度(vs NumPy f64 golden, [256,1152]):
    - 工具自报: cosine 0.99999
    - 精确核算(compare_outputs.py): max_abs=0.160, mean_abs=0.0050, **rel_l2=0.00214**, **cosine=0.9999981**
    - 远优于预设门槛 rel_l2<2e-2 → fp16 路径精度合格
  - 对照: 同输入 CPU torch f32 单 block ≈ 5040ms/27 ≈ 187ms/层 → 上卡单块 25.8ms, ~7倍/层(含 PCIe 同步)
  - 产物: /userdata/pi05-deploy/block0-test/(含 rt_output0.npy, report_block0_rk1828.json)

- **PI0.5 checkpoint 已下载 ✅ (2026-11-25 10:27)**: /userdata/pi05-deploy/models/pi05_libero_base/
  model.safetensors 14.5GB(F32 812张量) + config.json + norm_stats.json(googleapis 直连成功)
  config: pi05, gemma_2b+gemma_300m, 2视图 224×224, state 8, action 7(max 32), H=50, 10 flow steps
- **视觉 block0 真实权重 golden 已生成 ✅**: /userdata/pi05-deploy/results/block_ref/
  (numpy f64 计算→f32 存储; hidden_in/ref_out/中间量 + 权重 npz + SHA256 meta)

- **A. 厂商示例单卡运行: ✅ 达成 (2026-11-24)**
  - vision: `rknn3_model_test vision_Qwen3-VL-4B.rknn .weight`, 20 loops, exit=0
    run avg **98.2ms**, input sync 2.1ms, output sync 14.0ms, total 114.3ms
    证据: /userdata/pi05-deploy/results/vendor_vision_20261124_174218/(bench.log + 4×rt_outputN.npy)
  - llm(2.3GB 权重, 512MB chunk 流式): 2 loops, exit=0, run avg **113.3ms**, total 141.7ms
    证据: /userdata/pi05-deploy/results/vendor_llm_smoke/
  - 默认均跑在首张卡(rknn3_model_test 无 device 参数; 双卡选择机制待文档)
  - rknn-smi 本机静默 exit=255(二进制/库/代理同为 11-19 构建, 疑似版本握手问题), 非关键路径
- **B. PI0.5 CPU 参考(tiny fixture): ✅ 达成 (2026-11-24 17:51, tiny_fixture_20261124_175143.log)**
  - apxinf-cpu lib: 15/15 ✅; apxinf-model cpu_pi05:: 12/12 ✅; cpu_pi05 集成: 5/5 ✅
  - 含独立 PyTorch golden 中间级对拍(vision/prefix/KV/每步 Euler), atol=rtol=2e-5
  - OpenBLAS 0.3.20 pthreads 路径
- C. 视觉单 block 上卡: 方案已备(docs/vision_block_verification_plan.md), 待转换环境
- D. 完整链路: 未开始

## 厂商部署模式关键发现(board_explore2_20261124_173550.log)

- **.rknn 图与 .weight 权重分离**(rknn3_model_test 参数: model_path + weight_path)
- **rknn3_model_test 直接支持**: 输入 npy(省略则随机)、golden npy 余弦对比、loop_count 重复计时、chunk_size_mb 流式加载 → 单 block 验证不需要写 FFI
- **双卡模式**: rkllm3-server 每卡一个进程, `--device-id <PCIe BDF>`(0000:01:00.0→:8888, 0001:11:00.0→:8889), 整模型按卡复制(数据并行), 非模型切分
- 厂商 VLM 模式: vision.rknn + llm.rknn 分离 → PI0.5 视觉塔单独转换是该平台成熟做法
- rknn-smi 本机故障(exit=255 无输出, 静态二进制, 此前今天也失败过) — 非关键路径, 待查
- /tmp/rk-mdns.ini 报错 = ETH 传输配置缺失, PCIe 模式无害(确认)
- 头文件仍未找到 → FFI 开发需从 SDK 压缩包获取(待 Windows 传输)
- npu_output.log: 早前 classic rknnrt 2.3.2 + driver 0.9.8 的 MobileNet INT8 测试(4.1ms/245FPS), 属旧记录, 与当前 1828 部署无关

## 注意事项(教训)

- pip 默认缓存在 ~/.cache(根分区, 仅 3GB) → 一律 `export PIP_CACHE_DIR=/userdata/pi05-deploy/cache/pip`
- torch 必须用 download.pytorch.org/whl/cpu 源装 CPU 版; 主源会拖 2GB+ nvidia CUDA 依赖(曾把 / 写到剩 1.5GB, 已清理恢复至 2.6GB)
- huggingface_hub 2.x CLI 改名 `hf`, 无 --local-dir-use-symlinks 选项

## 推理环境搭建完成(2026-11-24 17:48, setup_env_20261124_174827.log)

- 项目目录 /userdata/pi05-deploy/{venv,build,cache,models,logs,results,lib}
- venv: python3.10 + --without-pip + get-pip.py 绕过(系统缺 python3.10-venv)
- maturin 1.16.0; apxinf_py 0.1.0 wheel (release+openblas, cp310 aarch64) 构建安装 ✅
- 链接修复: 系统缺 libpython3.10.so 开发符号链接 → 用户态符号链接 /userdata/pi05-deploy/lib + LIBRARY_PATH
- apxinf 前端 + serving(msgpack/websockets) ✅; 导入验证 apxinf_py 0.1.0 / AutoPolicy OK ✅
- numpy 2.2.6, Pillow 12.3.0, PyYAML 6.0.4

## 已备交付物(未执行)

- scripts/board_verify.sh —— 板端只核验(待用户手动跑)
- scripts/export_vision_block.py —— 单 block ONNX 导出+固定IO(开发机)
- scripts/compare_outputs.py —— 三向误差比较(max_abs/rel_l2/cosine)
- docs/windows_dev_machine_setup.md —— WSL2+Toolkit 搭建步骤
- docs/vision_block_verification_plan.md —— 单 block 验证方案
- scripts/sysinfo_survey.sh —— 初版系统核查(被 board_verify.sh 取代)
- scripts/board_explore2.sh —— 第二轮: rknn-smi/厂商目录/头文件/现成模型
- scripts/setup_board_env.sh —— venv+maturin+apxinf_py(openblas) 构建, 产物全落 /userdata
- scripts/run_tiny_fixture.sh —— 里程碑B: cpu_pi05 tiny fixture cargo 测试

## 环境核查（已确认）

| 项 | 状态 | 来源 |
|---|---|---|
| RK1828 加速卡 ×2 | ✅ 在线，PCIe 1d87:182a ×2（总线 0000:01:00.0 和 0001:11:00.0），均绑定 pcie-rkep | /proc/bus/pci/devices |
| pcie_rkep 驱动 | ✅ 已加载 (Live) | /proc/modules |
| 内存 | 16GB 总量，可用约 12GB，**无 swap** | /proc/meminfo |
| CPU | 8 核（Cortex-A55 确认，待查是否有 A76 大核） | /proc/cpuinfo |
| 磁盘 | `/` 仅剩 3.0GB；`/userdata` 95GB 可用 → 模型/构建必须放 /userdata | df -h |
| ApxInf 仓库 | 已克隆于 /home/linaro/.cline/data/workspaces/chat/apxinf | — |
| Rust 工具链 | 已装（~/.cargo，.bashrc 已配置 source） | ~/.bashrc |

## 板端核验结果(board_verify_20261124_172250.log, 用户手动执行)

### 已核实 ✅

| 项 | 结果 |
|---|---|
| OS/内核 | Ubuntu 22.04.5 LTS, Linux 6.1.118 aarch64 |
| CPU | 8核: 4×A55(0xd05) + 4×A76(0xd0b) |
| 内存 | 15Gi, 无 swap |
| 磁盘 | / 剩 3.0GB; /userdata 95GB 可用 |
| 双卡 | 0000:01:00.0 + 0001:11:00.0, 1d87:182a, pcie-rkep 绑定 |
| rknn3.service | **active (running), enabled**, 09:44 启动; 主进程 rknn3_transfer_proxy(882) + 两个按卡子进程(-s 0000:01:00.0 / -s 0001:11:00.0) → 双卡代理在跑 |
| 服务日志 | 反复报 /tmp/rk-mdns.ini "no NETWORK_SOCKET_DEVICES entry"(ETH 网络传输配置缺失, PCIe 模式下预计无害, 待确认) |
| **librknn3_api 版本** | **1.2.0 (b4806e01@2026-10-29)** → 与 SDK v1.2.0 文档匹配 |
| librknnrt 版本 | 2.3.2 (2025-04-09)(经典 rknn 运行时并存) |
| 库清单 | /lib: librknn3_api.so, librknn3_api_rkcp.so, librknn3_downloader.so, librknnsmi.so, librknnrt.so, libgstrknnutils.so |
| 工具 | /usr/bin: rknn3_transfer_proxy, rknn3_startup, rknn3_llm_cli, rknn3_model_test, rknn-smi |
| 工具链 | gcc/g++ 11.4.0, make 4.3, pkg-config 0.29.2, cargo/rustc 1.100.0, Python 3.10.12, venv 可用 |
| /userdata 内容 | rknn/(重点!), aicp_test_aarch64, rockchip-test, docker/, 媒体测试文件 |

### 问题/待办 ❗

1. **/userdata 属 root, linaro 不可写** → 需 sudo 建项目目录(一次性):
   `sudo mkdir -p /userdata/pi05-deploy && sudo chown linaro:linaro /userdata/pi05-deploy`
2. **rknn-smi info 无输出**(脚本里 which 成功但 info 输出为空) → 需重试: 裸 `rknn-smi`, `rknn-smi info 2>&1`, 或是否需 sudo
3. **pip 未装、OpenBLAS 未装、cmake 状态未知**(脚本检测逻辑有缺陷) → 待装: libopenblas-dev python3-pip cmake(需 sudo)
4. **开发头文件缺失** → 需从 SDK 获取 rknn3_api.h 等
5. /userdata/rknn 内容未探明(find maxdepth 4 未见 .rknn 模型/开发资料) → 需 `ls -R /userdata/rknn | head -80`
6. 厂商资料仍未上传板端

## 本轮新增核实（2026-11-24 16:xx,Read 直读证据）

| 项 | 结果 | 证据 |
|---|---|---|
| rknn3.service 单元 | Type=simple, ExecStartPre=rknn3_startup, ExecStart=**rknn3_transfer_proxy**(通信代理), RuntimeDirectory=rknn3, Restart=on-failure | /usr/lib/systemd/system/rknn3.service |
| 服务运行痕迹 | /run/rknn3 目录存在 → 服务运行过/运行中 | Read EISDIR |
| rknn-smi | 存在 /usr/bin/rknn-smi (6.2MB ELF aarch64) | Read 二进制头 |
| rknn3_llm_cli | 存在 /usr/bin/rknn3_llm_cli (ELF aarch64) | Read 二进制头 |
| rknn3_model_test | 存在 /usr/bin/rknn3_model_test (ELF aarch64) | Read 二进制头 |
| 运行库 | /usr/lib/aarch64-linux-gnu/**librknnrt.so** 与 **librknn3rt.so** 均存在 | Read 探测 |
| 头文件 | /usr/include/rknn3_api.h、/usr/include/rknn3/rknn3_api.h、/usr/include/rknn_api.h、/usr/include/rknn/rknn3_api.h **均不存在** → 开发头文件未装在板端(合理:转换在 x86_64 开发机) | Read 探测 |
| OpenBLAS | **未安装**(无库无包) | 上轮 /tmp/cline_status.txt 残留输出 |
| Python | venv 可用;**pip 未装**;cargo 可连 crates.io | 同上 |
| 板端厂商资料 | /userdata/开发资料 不存在;home 内无 | Read 探测+find(home) |

## 权限阻塞明细（申请最小权限用）

auto 模式安全检查调用失败(小模型端点),$HOME 内只读命令走本地快速路径可通过,其余一律拒绝。
被拒的命令类别与所需最小 allow 规则:

| 命令 | 目标 | 用途 | 建议规则 |
|---|---|---|---|
| ls /userdata, find /userdata | /userdata | 找厂商资料/SDK/模型 | Bash(ls:*), Bash(find:*) |
| rknn-smi | 设备查询 | 双卡识别/固件版本 | Bash(rknn-smi:*) |
| systemctl status/is-active | rknn3.service | 服务状态 | Bash(systemctl status:*), Bash(systemctl is-active:*) |
| lspci | PCIe | 设备确认 | Bash(lspci:*) |
| ldconfig -p, strings | 运行库 | 版本核对 | Bash(ldconfig -p:*), Bash(strings:*) |
| dpkg -l | 包管理查询 | OpenBLAS 等 | Bash(dpkg -l:*) |
| bash 运行 survey 脚本 | devlocal 内 | 汇总日志 | Bash(bash .../sysinfo_survey.sh:*) |

后续阶段还需(到时再申请): apt 安装 libopenblas-dev/python3-pip(需 sudo)、cargo/maturin 构建、/userdata 写入项目目录、rknn3_model_test 运行示例。


## ApxInf PI0.5 代码分析（已完成，依据为仓库源码）

### 架构参数（crates/apxinf-model/src/cpu_pi05/config.rs）

| 子模块 | 配置 |
|---|---|
| 视觉编码器 SigLIP-SO400M | 224×224，patch 14 → 256 patch/视图；width 1152，depth 27，MLP 4304，16头×72 |
| 语言模型 Gemma-2B（PaliGemma 前缀） | width 2048，depth 18，MLP 16384，8头，**1 KV头(MQA)**，head_dim 256，vocab 257152 |
| 动作专家 Gemma-300M | width 1024，depth 18，MLP 4096，与语言模型同 head 几何 |
| 采样 | flow matching Euler，默认 10 步；action_horizon ≤50（基准用 H=10）；action_dim 32 |

### 计算流（cpu_pi05/model.rs）

1. vision(): patchify → patch_embedding → 27×(LN→QKV→非因果注意力(每视图独立)→残差→LN→GELU-MLP→残差) → post_LN → multimodal_projector
2. embed_prefix(): token embedding ×√width，与视觉 token 拼接 → 前缀序列（2视图时 512+prompt）
3. prefix(): 18 层 Gemma（RMSNorm→QKV+RoPE→**非因果全注意力**→残差→RMSNorm→GELU-MLP→残差），产出每层 KV 缓存
4. 去噪循环 ×10：时间正弦嵌入→调制 MLP；动作专家 18 层（adaRMSNorm 调制→QKV+RoPE→**与前缀 KV 拼接的注意力**→门控残差→调制→MLP→门控残差）→action_out 得速度场 → Euler 更新

### 权重格式

- LeRobot/OpenPI safetensors，`paligemma_with_expert` 根，HF `[out,in]` 布局（加载时转置），BF16/F16/F32 混合，CPU 路径统一转 FP32。

### 后端接入模式（关键结论）

- ApxInf `Backend` trait（crates/apxinf-core/src/backend.rs）是**逐算子分发**接口（rms_norm/matmul/sdpa/...），适合 CUDA/MUSA 这类 kernel 库。
- 新后端移植模板 = `musa_pi05/`（完整复制 pi05 目录结构）+ `apxinf-musa` FFI crate + auto.rs 里按 Device 分发。
- **RKNN3 是图级编译推理 API（rknn_init+rknn_run 跑整张子图），不是逐算子 kernel 调用** → 不适合实现 Backend trait（逐算子走 rknn_run 开销不可接受）。
- 合理路线：仿 cpu_pi05 建 `rknn3_pi05/` 自有执行路径：视觉/前缀/动作专家分别离线转 .rknn 整图，运行时按图调用；归一化、RoPE、Euler、前后处理留 CPU。
- CPU 路径入口已验证存在：apxinf-py parse_device 接受 "cpu"；auto.rs: Device::Cpu + "pi05" → cpu_pi05::load。

## 阻塞点

Claude Code 权限安全检查（auto mode）持续失败：$HOME 内只读命令可过，系统级/外部路径（lspci、systemctl、rknn-smi、/userdata、find /）全部被拒。
→ 需要用户切换权限模式（如 bypassPermissions）或手动执行检查脚本：
  devlocal/rk1828-pi05-deploy/scripts/sysinfo_survey.sh
