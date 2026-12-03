# ApxInf × RKNN3 接入设计(草案 v0.1, 待厂商文档核对后修订)

目标: PI0.5 推理链路中, 把适合的重计算子图放到 RK1828, 其余留 CPU。
约束(已核实):
- RKNN3 是图级编译推理(整图 rknn3_run), v1.2.0 独立 MatMul API 不支持 RK182X → 不做逐算子后端
- ApxInf `Backend` trait 是逐算子接口 → 不为 RKNN3 实现 Backend; 仿 cpu_pi05 建**自有执行路径**
- 双卡按 `--device-id <PCIe BDF>` 整模型分配(厂商 rkllm3-server 模式), 不做模型内切分(初期)

## 1. 子图划分(依据 cpu_pi05/model.rs 计算流)

| 子图 | 输入 | 输出 | 每推理次数 | 上卡评估 |
|---|---|---|---|---|
| S1 视觉塔(27层 ViT+projector) | 归一化图像 [2,3,224,224] | [512,2048] | 1 | ✅ 首选: 静态形状, 全标准算子, 已验证可导 ONNX |
| S2 前缀 LM(18层 Gemma-2B, 含 embedding) | 视觉特征+token ids [≤712] | 每层 K/V(18×2×[≤712,256]) | 1 | ⚠️ prompt 变长→动态形状或 padding 到定长; 非因果注意力; 输出 KV 需回传 |
| S3 动作专家单步(18层 Gemma-300M) | state [H,32]+时间嵌入+前缀KV | velocity [H,32] | **10**(流匹配循环) | ⚠️ 每步输入含前缀 KV(大)→ 每步传输开销可能吃掉收益; 需评估 KV 驻留卡内存(需查 rknn3_set_kvcache_mem API) |
| S4 杂项 | — | — | — | ❌ 留 CPU: patchify/归一化、分词、时间嵌入、调制 MLP、Euler 更新、unnormalize |

## 2. 传输开销估算(PCIe gen? x? 待查卡规格)

- S1: 输入 2×3×224×224×4B=1.2MB, 输出 512×2048×4B=4.2MB → 可忽略
- S3 每步输入前缀 KV: 18层×2×712×256×4B ≈ 33MB × 10步 = 330MB/推理 → PCIe 3.0 x1 约 0.9GB/s 则 ~0.37s, 不可接受
  → **对策优先级**: a) KV 量化 fp16(减半); b) KV 驻留卡上(若 API 支持); c) S2+S3 合并为一张图,KV 不出卡
- 厂商证据: rknn3_set_kvcache_pages/rknn3_set_kvcache_mem 字符串存在于 rknn3_model_test → KV cache 驻留机制存在, 待文档确认用法

## 3. ApxInf 侧接入点

新增 `crates/apxinf-model/src/rknn3_pi05/`(仿 cpu_pi05 结构):
- load.rs: 加载 .rknn/.weight 子图 + checkpoint 元数据
- runner.rs: 编排 S1(rknn)→前缀(先 CPU 或 S2 rknn)→10×S3(rknn)→Euler(CPU)
- 可选 C FFI crate `apxinf-rknn3`(需 rknn3_api.h, 链 librknn3_api.so), 或初期用 subprocess 调 rknn3_model_test 原型验证
- auto.rs 注册 `Device::Rknn3` + `pi05-rknn3` 名称

## 4. 里程碑 C 细化(单 block → 完整视觉塔)

1. block0.rknn 单卡对拍(io_block0.npz) — 等转换环境
2. vision_full.rknn 对拍(io_full.npz) — ONNX 已在板端备好
3. 误差门槛: fp16 rel_l2<2e-2(初值), 记录三向误差表

## 5. 开放问题(待文档)

1. RK1828 输入 dtype(fp32 输入是否被接受/内部精度)
2. 动态形状(rknn3_set_shape 字符串存在 → 可能支持, 范围?)
3. KV cache 驻留 API 语义
4. 单进程多卡 vs 多进程; rknn3_find_devices 的枚举语义
5. LayerNormalization/Gemm/Softmax 的约束(维度上限、轴限制)
