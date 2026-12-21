# RK1828 原生 FP8 推理能力排查报告

> **状态(2026-12-18): 已归档。** 板端+笔记本双侧核查完成, 结论: RKNN3 1.2.0 无可用 FP8 路径。保留厂商确认可能, 暂不投入。

日期: 2026-12-18 | 执行: 板端只读排查(V5 评测全程未受影响) | Runtime: RKNN3 1.2.0 (47f9394b68@2026-11-02)

## 0. 笔记本侧补充核查(2026-12-18 收尾)

22 次 FP8 build 失败分类: 7 次明确报**不支持 FP8 DeQuantize**; 11 次 Numpy 类型映射失败; 3 次 MLDataType 转换失败; 1 次索引越界。
另完成 30 次 K/V 缓存配置检查: **Toolkit 认识 FP8 枚举, 但实际允许的参数组合仅 Float16 / Int4_to_F16 / Int8_to_F16**。

双侧证据汇合: Toolkit 的 KV cache 允许列表(Int4_to_F16/Int8_to_F16)与板端 model_info 的转换名(INT4_TO_F16/INT8_TO_F16 在, FP8 转换仅在检查器)互相印证——1.2.0 的 FP8 只到"枚举认识"层, 参数组合层已封死。**方向归档, 待厂商确认后续 SDK 计划。**

排查期间约束遵守: 仅 strings/nm/grep/文件读取; 未初始化任何 NPU context; 未改驱动/运行库; 未转换模型; V5 链正常推进(task4 局0 成功 294s)。

## 结论分级约定

- **[实证]** = 板上有直接证据(文件/符号/字符串, 附路径)
- **[理论]** = 有间接证据支持可能性, 但未验证
- **[未验]** = 无证据, 无法证实也无法否定

---

## 1. FP8 支持能力矩阵

| 能力项 | 状态 | 分级 | 证据 |
|---|---|---|---|
| FP8 张量数据类型(公共枚举) | **存在** RKNN3_TENSOR_FLOAT8E4M3FN / FLOAT8E8M0 | [实证]枚举存在, 可用性未验 | libgstrknnutils.so, libgstrknn.so 字符串表 |
| FP4/INT6 张量类型 | 存在 RKNN3_TENSOR_FLOAT4E2M1 / INT4 / INT6 | [实证]枚举存在 | 同上 |
| 量化方案枚举 | PER_LAYER/PER_CHANNEL/PER_GROUP × SYM/ASYM 全套 | [实证] | 同上 |
| FP8 MatMul/GEMM 计算 | **不存在** | [实证]阴性 | MM 枚举 12 项仅 FP16/INT8/INT4 组合, 无 FP8(librknn3_api_rkcp.so + librknnrt.so) |
| FP8 权重存储/压缩转换 | 格式层认识: INT4_TO_F8, FLOAT4_TO_F8, FLOAT8_TO_F16, FLOAT8_TO_F8 | [实证]仅模型检查器认识; 执行库无 | 仅 /usr/bin/rknn3_model_info |
| FP8 激活量化 | 无任何证据 | [实证]阴性 | 全库扫描 |
| FP8 KV Cache | kvcache_dtype 配置字段存在, 取值范围未知 | [未验] | librknn3_api_rkcp.so attention_config 调试串 |
| FP8 模型转换入口 | 板上无 Toolkit; 笔记本 22 次 build 全失败 | [实证] | 背景#4 + 板上无 toolkit |
| E5M2 / MXFP / W8A8 字符串 | 零命中 | [实证]阴性 | 全部运行库+bin |
| 独立 MatMul API | 存在(rknn3_matmul_*)但 dtype 表无 FP8; 且项目已记录"v1.2.0 独立 MatMul API 不支持 RK182X" | [实证] | nm 符号表 + docs/rknn3_integration_design.md:5 |

## 2. 运行库角色与细节(任务2)

| 库/工具 | 角色 | FP8 痕迹 |
|---|---|---|
| /usr/lib/librknn3_api.so (59KB) | 薄客户端(81 导出符号) | 零 |
| /usr/lib/librknn3_api_rkcp.so (10.6MB) | **实际执行器**(运行中 V5 进程已映射, /proc/maps 实证) | 仅调试打印 dtype 名表(FP32…FLOAT8E4M3FN/FLOAT8E8M0/FLOAT4E2M1, 位于 dump_features/profile_ops 符号与张量 dump 打印串之间 → 用途是给 dump 打印命名, 非计算) |
| /usr/lib/librknnrt.so (7.7MB) | RK3588 内置 NPU 运行时(V5 进程未加载) | 零 FP8 字符串 |
| /usr/bin/rknn3_model_info | 模型文件离线检查器 | 唯一含 FLOAT8_TO_F16 / FLOAT8_TO_F8 / INT4_TO_F8 / FLOAT4_TO_F8 转换名(与 NCHW/NHWC 布局枚举相邻 → 属模型格式 schema 打印) |
| rknn3_llm_cli / model_test / 其余 bin | LLM/测试工具 | 仅 dtype 名或无 |
| librknnsmi / downloader / gstreamer 插件 | 管理/传输/媒体 | smi 与 downloader 零; gst 插件含公共枚举名表(矩阵首行证据) |

关键区分: 公开可调用接口 = `nm -D` 导出的 81 个 rknn3_* 符号, 其中无 FP8 计算入口; FP8 字符串只以"类型名"形式存在, 不构成可调用能力。

## 3. 分层定位(任务3)

| 层 | 状态 | 分级 |
|---|---|---|
| 芯片硬件 FP8 算力 | 数据手册声称支持 | [未验] 板端证据既不能证实也不能否定 |
| Runtime 执行 FP8 模型 | 未发现计算路径: 无 FP8 GEMM 枚举/内核名/配置串 | [实证]阴性(针对当前 1.2.0 板端库) |
| Toolkit 生成 FP8 模型 | 22 次 build 全失败 | [实证] |
| 普通 ONNX→FP8 | 无路径 | [实证] |
| LLM/Attention 内部 FP8(KV cache) | kvcache_dtype 字段存在, 无 FP8 取值证据 | [未验] |

**当前受限点**: 断在两层——Toolkit build 拒绝 FP8 配置(笔记本侧, 已实证) 且 Runtime 无 FP8 GEMM(板端, 已实证)。公共枚举已含 FP8 dtype 说明 Rockchip 在格式层做了准备(schema 先行), 但 1.2.0 计算层未开放。

## 4. ApxInf fp8_static 复用分析(任务4)

实现位置: crates/apxinf-model/src/pi05/{model/blocks/fp8_static.rs(1711行), weights/fp8_static.rs(378行)}, 文档 doc/pi05-fp8-calibration.md。

**量化方法**(可复用, 纯 host 数学, 零 CUDA 依赖):
- 权重: per-tensor absmax E4M3, scale = amax/448.0, 在 FP32 阶段计算(weights/fp8_static.rs:67-93)
- QKV 与 gate/up 先拼接再用单一 scale("without mixed descales", 同文件:26-28)
- bias/LayerNorm/embedding 保 FP16
- 激活: 固定 scale, 来自 LIBERO 实测校准 calibration.json(blocks/fp8_static.rs:51-63; load.rs:83-100 Fp8StaticActivationScales::from_calibration)

**GEMM 机制**(不可复用, 强 CUDA 绑定):
- E4M3×E4M3→FP16, alpha=input_scale×weight_scale 折叠反量化(blocks/fp8_static.rs:65-85)
- Fp8UnitScale 契约硬性要求双 FP8 操作数(apxinf-cuda-new/src/ops/gemm/contracts.rs:540-544)
- 派发至 cuBLAS(cublas.rs), 含 Sm100(Blackwell)打包特化与 CUDA Graph
- 整个 pi05 模块 backend=CUDA(load.rs:69 `cuda.caps().sm`); cpu_pi05 无 fp8 执行路径

**经 RKNN3 公开接口的等价计算**: 不存在。FP8 的加速本质是 FP8 张量核 GEMM, RKNN3 公开面没有该入口。唯一能复用的是量化算法本身(scale 计算/打包/校准流程), 用来生成"等效数值"的其他精度模型。

## 5. π0.5 模块适用性(任务5, 区分 FP8/INT8/W8A16)

| 模块 | FP8 | INT8(W8A8) | W8A16(权重INT8+激活FP16) |
|---|---|---|---|
| 视觉塔(静态ViT) | 无 runtime 路径 | [理论] 最稳妥, 静态形状利校准 | [实证]枚举支持 RKNN_FLOAT16_MM_INT8_TO_FLOAT16 |
| 前缀 A/B | 无路径 | [理论] 需重转换+校准 | [实证]同上, 免激活校准 |
| V5 动作专家(延迟热点) | 无路径 | [理论] | [实证]同上 |
| K/V 数据传输 | [未验] kvcache_dtype 是 LLM session 特性, 我们图级模型不适用 | — | — |

**重要副产品**: Runtime MM 枚举证实存在 **W8A16**(FP16_MM_INT8)与 **W4A16**(FP16_MM_INT4, 输出可达 FLOAT16/FLOAT32/BFLOAT16)路径。这是当前**不需要 FP8 也能降延迟/省带宽**的已证实选项, 只需 Toolkit 重新转换模型。

## 6. 当前无法使用 FP8 的具体原因

1. [实证] Toolkit 1.2.0 build 阶段拒绝全部 9 种 FP8 表达(22 次失败) — 模型产不出
2. [实证] 板端 Runtime 无 FP8 GEMM 枚举与内核痕迹 — 模型产出来也无计算路径(除非走 FLOAT8_TO_F16 存储层反量化, 但那只是省显存, 不加速)
3. [实证] 公共 81 符号 API 无 FP8 计算入口; 独立 MatMul API 不支持 RK182X 且无 FP8 dtype
4. [理论] FLOAT8_TO_F16 等转换名仅存在于离线检查器 → 即便模型声明 FP8 权重, 执行语义最可能是"加载时反量化回 FP16", 无加速收益(未验, 需实测确认)

## 7. 其他可行路径

- **W8A16 / W4A16**([实证] runtime 支持): 权重 INT8/INT4 + FP16 激活, 省权重带宽 50%/75%, 精度风险远低于 FP8。走这条路只需笔记本重转模型。
- **INT8 W8A8**([实证]枚举存在 INT8_MM_INT8): 需校准, 收益更大但 π0.5 成功率风险需评测。
- **FP8 存储压缩**(若 FLOAT8_TO_F16 实为权重压缩): [理论] 只省 DDR 占用/加载时间, 不加速计算。
- **等下一代 SDK**: 格式层已备(E4M3FN/E8M0/FP4), 厂商路线图需直接询问。

## 8. 需要笔记本配合的工作

1. 查 Toolkit 1.2.0 的 rknn3_api.h / 文档: RKNN3_TENSOR_FLOAT8E4M3FN 在 tensor attr 中的合法上下文; rknn3_matmul_set_quant 的 dtype 合法组合表
2. 提供 22 次 FP8 build 失败的**具体报错文本** — 判断是配置写法问题还是硬性不支持(决定是否有第四条路)
3. 查 toolkit 是否有 weight 压缩/compressed_weight/weight_dtype 配置项(对应格式层 INT4_TO_F8 能力)
4. 若转投 W8A16: 用现有 ONNX 以 weight INT8 + 激活 FP16 重转 prefix/action 模型(不需要校准数据)
5. 向厂商求证: RK1828 FP8 计算的 SDK 开放计划与 kvcache_dtype 合法取值

## 9. 最小板端验证方案(若笔记本产出 FP8 声明的模型)

本轮未找到可调用的原生 FP8 计算接口 → 无法设计 FP16 vs FP8 计算对照。若笔记本侧产出含 FP8 张量声明的 .rknn:
1. `rknn3_model_info <model>` 只读解析(不占 NPU): 确认图内 FP8 张量与转换算子的实际落法 — 验证"声明 vs 反量化"
2. 若 model_info 显示 FP8 直通计算, 再择 V5 空窗期做单次 init+run(需另行申请机时)
3. π0.5 真实形状对照实验的脚本骨架可先行准备(GEMM 形状取自生产: prefix [P,2048]×[2048,·], action [B,·]×[·,·])
