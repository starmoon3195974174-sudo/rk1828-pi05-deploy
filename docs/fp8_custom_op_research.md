# RKNN3 自定义算子 × RK1828 原生 FP8 硬件计算能力专项研究

日期: 2026-12-21 | 执行: 板端只读排查(源码/文档/符号/头文件), 未占 NPU, 未改任何配置/模型
研究对象: RKNN3 SDK 1.2.0 (vendor-docs/runtime/rknn3-runtime + 文档v1.2.0)
结论分级: [实证] = 有直接文件/行号/页码证据; [理论] = 有间接证据; [未验] = 无证据

## 0. 一句话结论

**RKNN3 1.2.0 的自定义算子机制是"RK182X 协处理器 RISC-V CPU 核上的纯 C 插件"(target 枚举只有 CPU), 不提供 NPU 内核开发/调用入口, 也不支持 FP8 计算。** 通过自定义算子调用 RK1828 原生 FP8 硬件计算的路径**不可行**。保留厂商确认项(§6)。

---

## 1. RKNN3 自定义算子硬件能力矩阵(任务1)

| 问题 | 答案 | 分级 | 证据 |
|---|---|---|---|
| 自定义算子执行位置 | **RK1828 卡端协处理器的 CPU 核**(C908V RISC-V, 带 RVV 向量扩展), 不是 NPU 计算单元, 也不是 RK3588 主机 CPU | [实证] | 开发指南 p.124: "允许用户实现自定义算子在 RK182X 协处理器的 CPU 核心上执行"; p.128 编译器 riscv64-unknown-elf-gcc `-mcpu=c908v -mrvv-v0p10-compatible -march=rv64gcv`; demo README "RK182X（RISC-V）运行……协处理器 RK182X 加载" |
| 执行后端枚举 | 只有 `RKNN3_OP_TARGET_TYPE_CPU = 1`(MAX 即止), 无 NPU/GPU 枚举值 | [实证] | rknn3_api.h:2074-2078; C API 文档 p.83 |
| 自定义算子类型 | 两类: POSTPROCESS(模型末尾, 自定义输出数/属性) + CUSTOM_OP(图任意位置, 自定义 CPU 算子) | [实证] | 开发指南 p.124-130 §4.3.1 |
| 插件语言/编译 | 纯 C(禁 C++ 类/模板/命名空间); RISC-V GCC 编 .so; `-nostartfiles -nostdlib -e 0` | [实证] | 开发指南 p.128 |
| 回调接口 | init/prepare/compute/deinit + get_output_num/get_attrs; compute 从 inputs[i].mem->virt_addr 读、写 outputs[j].mem->virt_addr | [实证] | rknn3_api.h:2134-2157; 开发指南 p.124-127 |
| 属性读取 | get_param 支持 6 种 dtype: i/f/s/is/fs/ss (整型/浮点/字符串及数组) | [实证] | 开发指南 p.130 |
| 能否写原生 NPU Kernel | **否** — 公开 SDK 无 NPU 内核开发工具链; 只有 CPU 插件 | [实证]阴性 | 全套文档(02/05/07)仅出现 RISC-V 编译器; 无 NPU kernel/汇编/算子开发工具说明 |
| 能否指定计算精度 | 只能决定插件 C 代码在 RISC-V CPU 上用什么类型算(FP32/FP16/软件模拟); 无法指定 NPU 计算精度 | [实证] | 开发指南 p.130 compute 典型三步: NC1HWC2+FP16 解包→NCHW+FP32→计算回写 |
| 插件加载 API | `rknn3_register_custom_ops_plugins(ctx, plugin_path, size)` 必须在 model_init 之后、run 之前; 运行时把插件 .so 加载到卡端(RT-Thread dlopen) | [实证] | rknn3_api.h:2172; 开发指南 p.128; rkcp 库字符串 "Failed to open plugin file"/"register custom ops plugins failed on device side" |
| 工具链/转换侧配套 | Toolkit `rknn.reg_custom_op(custom_op, custom_op_plugins=...)`: Python 类提供 op_type/shape_infer/compute(转换期形状推断+参考计算); `init_runtime(custom_op_plugins=)` 连板时传 .so | [实证] | 03 Toolkit API 参考 p.25-27; demo python/convert2rknn.py |
| 运行时库内部痕迹 | rkcp 库有 "Add custom op gpu op kernel failed..."/"default RKNN OpenCL compute" 字符串(共享代码库, 面向其他平台); 板上 OpenCL ICD = mali.icd(RK3588 主机 Mali GPU) | [实证] | librknn3_api_rkcp.so strings; /etc/OpenCL/vendors/mali.icd。公开枚举无 GPU 目标, 文档从未提及 RK182X 的 OpenCL 自定义算子 → 不构成可用路径 |
| 文档口径提示 | C API 参考 p.62 写"目前支持后处理插件"; 头文件 2086 行 CUSTOM_OP 注释 "currently not supported"; 但开发指南 p.124-130 完整描述了自定义 CPU 算子且 demo 即 CUSTOM_OP 类型 | [实证] | 文档/注释间存在版本口径差, 需注意 |

---

## 2. FP8 硬件调用入口排查(任务2)

| # | 排查项 | 结论 | 分级 | 证据 |
|---|---|---|---|---|
| 1 | NPU Kernel 开发工具链 | **不存在公开版本** | [实证]阴性 | 开发指南只有 RISC-V CPU 插件编译链(§4.3.1.1.2 p.128) |
| 2 | 自定义 MatMul/GEMM 接口 | `rknn3_matmul_*` API 存在, 但: ①类型枚举仅 W16A16/W4A16/W6A16/W8A16/W8A8_PER_CHANNEL/W8A8_PER_LAYER/W8A8O32, **无 FP8**; ②开发指南 p.91 "注: 暂不支持 RK182X" | [实证]阴性 | rknn3_matmul_api.h:56-72; 开发指南 §3.7 p.91 |
| 3 | 自定义算子调用已有 NPU 内核 | **无此接口** — compute 回调是 CPU 代码, 无 NPU 下发/内核调用 API | [实证]阴性 | rknn3_api.h 自定义算子节(2068-2172)全部回调签名均为 CPU 回调 |
| 4 | 指定 FP8 权重/激活 | Toolkit `quantized_dtype` 支持列表: w4a16/w4abf16/w6a16/w8a16/w16a16/w8a8 — **无 FP8**; `op_quantized_dtype` 逐层: w4a16/w6a16/w8a16/w16a16 — 无 FP8 | [实证]阴性 | 03 Toolkit API p.43; 开发指南 p.40-41,133; 笔记本 22 次 FP8 build 全败 |
| 5 | FP8 混合精度接口 | 无 | [实证]阴性 | 全套文档无 FP8 计算描述; 07 算子约束文档所有算子的数据类型约束仅 int8/int16/float16/bfloat16(exMatMul p.91-92: T1 in {int8, float16}) |
| 6 | 图优化/算子替换/融合接入 FP8 | 优化手段仅 optimization_level、op_quantized_dtype(至 w8a16)、量化算法 normal/kl/mmse — 无 FP8 入口 | [实证]阴性 | 开发指南 p.132-133 |
| 7 | 厂商单独提供的算子开发 SDK | CPU 插件 SDK 已公开(运行时包 examples + RISC-V GCC 下载链接在 demo README); **NPU 内核 SDK 未见公开** → 需向瑞芯微确认 | [实证]/[未验] | demo README "RK182X-GCC https://console.zbox.filez.com/l/103Dro 提取码: rknn" |

**数据类型声明 vs 实际硬件计算能力(关键区分):**
- 公开头文件 rknn3_api.h:140-162 的 `rknn3_tensor_type` 枚举确实包含 `RKNN3_TENSOR_FLOAT8E4M3FN` / `FLOAT8E8M0` / `FLOAT4E2M1` / `INT6` [实证]
- `rknn3_kvcache_dtype` 枚举(263-274)含 `INT4_TO_F8=2`、`FLOAT4_TO_F8=5`、`FLOAT8_TO_F16=6`、`FLOAT8_TO_F8=7`; 但 C API 文档 p.80-81 注明"这些类型为内部定义数据类型, 影响KV缓存大小和管理, 用户无须解析", 且 Toolkit 实际允许的 kvcache_dtype 仅 Float16 / Int4_to_F16 / Int8_to_F16(开发指南 p.26; 笔记本 30 次检查证实) → **内部枚举占位, 非用户可用能力** [实证]
- `rknn3_model_info` 二进制里的 `FLOAT8_TO_F16`/`FLOAT8_TO_F8`/`INT4_TO_F8` 等转换名 = 模型格式层的类型/量化名字符串, 仅用于打印模型信息(离线解析), 不代表执行器有对应计算内核 [实证](前次审计已证: 执行库 librknn3_api_rkcp.so 无这些转换名, 无 FP8 GEMM 枚举)
- 07 算子约束文档 196KB 全文 **零次** float8/fp8/e4m3 出现 [实证] → 没有任何 NPU 算子声明接受 FP8 张量

**结论: FP8 原生计算可行性 = 不可行(当前公开接口下)。** 自定义算子机制不能到达 NPU 计算单元; 且其执行体(RISC-V CPU)无 FP8 硬件指令(RVV 扩展只有 fp16/fp32), 任何 FP8 运算都只能软件模拟 — 违反任务约束("不进行软件模拟推理")且无性能意义。

---

## 3. ApxInf fp8_static 复用研究(任务3)

实现位置(ApxInf 仓库, 本地副本): `crates/apxinf-model/src/pi05/model/blocks/fp8_static.rs`(1711行)、`weights/fp8_static.rs`(378行)、`crates/apxinf-cuda-new/src/ops/gemm/contracts.rs`、`cublas.rs`、`doc/pi05-fp8-calibration.md`。

### 3.1 算法设计(全部可移植, 纯数学)

| 环节 | 做法 | 位置 |
|---|---|---|
| 权重量化 | per-tensor absmax E4M3: scale = amax / 448.0(E4M3_MAX), 在 FP32 阶段计算(先于 fp16 舍入); QKV / gate+up 先拼接再用单一 scale | weights/fp8_static.rs:67-93, 26-28 |
| 权重布局 | 打包后统一量化; `RepackedWeight` 物理布局重排; bias 保 FP16 融合进消费者内核 | weights/fp8_static.rs:43-64 |
| 激活量化 | **固定 scale**(来自校准文件 calibration.json, LIBERO 实测校准), E4M3; 非动态 | blocks/fp8_static.rs:51-63; load.rs:83-100 |
| Scale 折叠 | GEMM alpha = input_scale × weight_scale, 在 epilogue 一次反量化 | blocks/fp8_static.rs:65-85 |
| FP8 GEMM | E4M3×E4M3→FP16 累加输出; `GemmQuantization::Fp8UnitScale` 契约硬性要求双操作数均为 F8E4M3 | contracts.rs:540-544 |
| 融合 epilogue | gemm+bias / gemm+bias+gelu+requant(E4M3 输出, output_scale) / gemm+bias+residual | blocks/fp8_static.rs:87-195 |
| 校准机制 | calibration.json 绑定 checkpoint SHA-256; 提供 LIBERO 原生观测校准流程 | doc/pi05-fp8-calibration.md |
| 官方精度参照 | ApxInf 官方 LIBERO-10 500局: BF16 92.8% vs FP8 92.2%(精度损失约 0.6pp) | NOTES.md 655 行(ApxInf 复用研究) |

### 3.2 能否保留算法、把 CUDA 执行换到 RK1828 自定义算子?

- **可直接复用**(零 CUDA 依赖): 权重量化/校准/打包算法(纯 host 数学, 可离线生成 E4M3 权重 + scale 表)、calibration.json 格式与校准流程、scale 折叠公式 — 即"算法设计"可 100% 保留
- **必须重写且当前无法落地的部分**: 全部执行层 — FP8 GEMM(原 cuBLAS Lt/cublas.rs 派发)、激活固定 scale 量化 kernel、融合 epilogue。RKNN3 的公开执行入口(NPU 图算子)无 FP8 算子; 唯一用户可编程执行体是 RISC-V CPU 插件 → 在 CPU 上模拟 FP8 不叫"原生 FP8 硬件计算", 无意义
- **类比参考**: V5 的 mods 表模式(主机用 ApxInf 算子预计算常量表 + 常数张量喂图)证明"算法在主机、执行在 NPU"可拆; 但 FP8 的差距是执行层本身没有硬件入口, 不是常量可搬的东西

**结论: 算法可复用, 执行不可移植。** 若未来厂商提供 NPU FP8 kernel 入口, 这套量化/校准/scale 方案可原样迁移。

---

## 4. 最小验证实验设计(任务4)

**前置条件不满足**: 任务规定"如果发现可用的公开硬件计算接口"才设计对照实验。经任务1-2排查, 未发现任何可用的公开 FP8 硬件计算接口 → **当前无实验可执行**(也不应做软件模拟)。

若厂商后续开放接口, 现备好方案骨架:

**实验对象**: π0.5 真实形状
- 第一阶段: 动作输入投影 `[10,32] × [32,1024]`(M=10, K=32, N=1024; 带宽型小M)
- 第二阶段: 前缀/动作大形状(如 `[712,2048] × [2048,1024]`, 计算型)

**对照设计**: FP16(基线, 同形状 RKNN3 图) vs FP8(候选, 仅当接口存在时) — 各形状 30 轮交替测热态
**必测指标**(任务指定): 硬件执行位置与计算精度确认、权重/激活 dtype、纯计算 P50/P95、转换+同步耗时、端到端、rel L2、cos、内存占用
**排除项验证**(证明"原生 FP8 运算"而非模拟/反量化): ① 供应商 API/内核名称与文档页码; ② 吞吐量超过 FP16 算力理论上限(证明走了不同硬件路径); ③ 无额外 dequant kernel 的 profile 证据(profile_ops); ④ 输出与 CPU fp64 参考的误差落在 E4M3 量化噪声档(rel ~1e-2), 且随权重 dtype 改变而变化
**前提**: 需要厂商提供 NPU FP8 kernel 入口 + Toolkit 能产出 FP8 模型(目前 22 次 build 全败)

---

## 5. 对当前 V5 的优化价值评估(任务5)

V5 基线: 803ms @ 44/50(88%)。分段估算: 前缀A+B ~405ms / 视觉 ~200ms / 动作专家×7步 ~150ms / KV+主机+杂项 ~48ms。

| 模块 | 适合 FP8 的算子 | 潜在收益(若接口存在) | 精度风险 | 开发工作量 | 需重转模型 |
|---|---|---|---|---|---|
| 视觉编码器 | Conv/MatMul(计算型) | 大(理论可至 -60~100ms; W8A8 实测 NPU 段 141→98ms 证卷积吃量化红利) | **高**(W8A8 板端已崩: rel 0.607; FP8 静态校准或有改善但未验) | 极高(需厂商 FP8 算子) | 是 |
| 前缀 A/B | 18层 MatMul(计算型, M=712) | 最大(405ms 计算型, FP8 理论近半) | 中(ApxInf 官方 FP8 92.2% vs BF16 92.8%) | 极高 | 是 |
| 动作专家 | 18层 MatMul(M=10 带宽型, 623MB/步 @29GB/s) | 小-中(FP8 权重=同 8bit, 与 W8A16 同流量; 预测同 -5~-9%, 且带宽型下激活 FP8 无额外收益) | 中-高(小M 对激活误差更敏感) | 极高 | 是 |
| K/V 数据传输 | — | 小(KV+主机+杂项总共 ~48ms; 且 B层融合后 KV 段已压到 ~45ms) | 低 | — | 是 |

**判断**: FP8 若可用, 最大价值在前缀与视觉(计算型段), 但:
- 当前**无任何公开接口**(任务1-2 已实证) → 现阶段价值 = 0, 不可投入
- 动作专家段: W8A16 已可达同样权重减半效果(且免激活量化风险), 无需等 FP8
- 视觉段: 已有 W8A8 板端精度失败前科, FP8 静态校准是否救得回未验
- 均需笔记本重新转换模型, 且 Toolkit 1.2.0 产不出 FP8

**建议**: 维持 FP8 归档; P0 仍是 warm-start A/B; P1 仍是动作专家 W8A16(工具链现成)。FP8 重启条件: 厂商给出 NPU FP8 内核入口或 Toolkit FP8 量化支持。

---

## 6. 不可行的具体限制 + 需向瑞芯微确认的问题

**限制(按层)**:
1. 机制层: 自定义算子 = RK182X 协处理器 CPU 核的纯 C 插件(target 枚举仅 CPU), 无 NPU 内核编程/调用入口
2. 数据类型层: FP8 枚举(FLOAT8E4M3FN/E8M0)只在张量类型与内部 kvcache dtype 表里; 无任何 NPU 算子(07 文档 196KB 零命中)接受 FP8 张量
3. 工具链层: quantized_dtype 仅 w4a16/w4abf16/w6a16/w8a16/w16a16/w8a8; 22 次 FP8 build 全败; MatMul API 不支持 RK182X 且无 FP8
4. 执行层: 运行库无 FP8 GEMM 枚举/内核; RISC-V CPU 无 FP8 指令(RVV 只有 fp16/fp32)

**向瑞芯微确认的问题**:
1. RK1828 是否有 NPU 内核级自定义算子/算子开发 SDK(非 CPU 插件)? 是否需要单独授权/NDA 交付?
2. Toolkit 是否计划支持 FP8(w8a8-fp8 / e4m3)量化? 时间表?
3. kvcache_dtype 枚举里的 FLOAT8_TO_F16 / FLOAT8_TO_F8 是什么含义 — LLM attention 内部是否已用 FP8 计算? 图模型能否使用?
4. 公共头文件里的 FLOAT8E4M3FN/FLOAT8E8M0 张量类型是否已有/将有算子支持? 现有哪个算子接受它们?
5. 自定义算子 target 是否永远只有 CPU? 是否支持把 CPU 插件与 NPU 计算单元混合编排(plugin 内调用 NPU)?
6. RK1828 数据手册标称 FP8 算力的具体口径: 哪些算子、峰值多少(相对 FP16)? 走什么软件栈暴露?
7. 笔记本 Toolkit 22 次 FP8 失败的具体报错(不支持 FP8 DeQuantize 等)是否意味着 1.2.x 不会有 FP8 转换路径?

**需要笔记本配合的检查(板上不可达)**:
- `github.com/airockchip/rknn3-toolkit`(板上网络不通, WebFetch 被拦): 看仓库是否有 custom op 文档/FP8 示例
- Toolkit 源码 `rknn/api/custom_op.py` / `rknn/api/rknn.py`: 确认 `reg_custom_op` 的 shape_infer/compute 是否接受 FLOAT8 dtype, `quantized_dtype` 完整允许列表

---

## 附: 本次核查的关键文件索引(板上)

| 证据 | 路径 |
|---|---|
| C API 头文件(自定义算子 2068-2172 行; tensor type 140-162; kvcache dtype 263-274) | `/userdata/pi05-deploy/vendor-docs/runtime/rknn3-runtime/rknn3-api/include/rknn3_api.h` |
| MatMul API 头文件(type 枚举 56-72) | 同目录 `rknn3_matmul_api.h` |
| 开发指南 §4.3.1 自定义算子 p.124-130; §3.7 MatMul C API p.91; kvcache p.26 | `.../doc/CN/02_RKNN3_SDK_开发指南_V1.2.0.pdf` |
| C API 参考 §5.12 p.62; §6.3.6 p.78-83 | `.../doc/CN/05_RKNN3_Runtime_C_API_参考_V1.2.0.pdf` |
| Toolkit API: quantized_dtype p.43, reg_custom_op p.25-27, Int4_to_F16 p.16 | `.../doc/CN/03_RKNN3_Toolkit_Python_API_参考_V1.2.0.pdf` |
| 算子约束: exMatMul p.91-92(int8/fp16), 全文无 float8 | `.../doc/CN/07_RKNN3_算子支持与约束参考_V1.2.0.pdf` |
| 自定义算子 demo(README/plugin 源码/python 转换) | `.../examples/rknn3_custom_op_demo/` |
| CHANGELOG(V1.1.0 "Added custom CPU operator support") | `.../CHANGELOG.md` |
| 运行库符号(自定义算子注册/OpenCL 痕迹) | `/usr/lib/librknn3_api_rkcp.so` strings |
| 板上 OpenCL ICD(mali) | `/etc/OpenCL/vendors/mali.icd` |
| ApxInf fp8_static 实现 | `crates/apxinf-model/src/pi05/{model/blocks,weights}/fp8_static.rs` |
