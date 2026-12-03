# PI0.5 视觉单 block RK1828 验证方案

状态: 设计完成, 待转换开发机(WSL2)与板端权限就绪后执行。
依据: ApxInf 仓库 commit 5a75c5f8 (cpu_pi05 源码 + tiny fixture oracle)。

## 1. 里程碑定义(不得混淆)

- **A. 厂商示例成功**: 板端跑通一个现成厂商 .rknn 小模型 → 只证明 Runtime/驱动/卡可用。
- **B. PI0.5 CPU 参考成功**: ApxInf cpu_pi05 tiny fixture 测试通过(不加载完整模型)。
- **C. 部分模块上卡成功**: 视觉单 block(→后扩到完整 ViT)在单张 RK1828 输出与参考一致。
- **D. 完整部署成功**: ApxInf PI0.5 全链路(视觉+前缀+动作专家×10步)调用 RK1828 推理成功。

当前进度: A/B/C/D 均未达成。

## 2. 单 block I/O 契约(固定)

| 名称 | 形状 | 布局 | dtype | 说明 |
|---|---|---|---|---|
| hidden_in | [256, 1152] | row-major 连续 | FP32 | 单视图 patch 序列(224/14=16 → 16×16=256) |
| hidden_out | [256, 1152] | row-major 连续 | FP32(比较前统一转 f64 计算误差) | 与输入同形 |

权重(内嵌于 ONNX): layer_norm1.{w,b} [1152]; self_attn.{q,k,v,out}_proj.w [1152,1152] + b [1152]; layer_norm2 同 ln1; mlp.fc1.w [4304,1152]+b [4304]; mlp.fc2.w [1152,4304]+b [1152]。
HF 布局 [out,in], F.linear 语义; ApxInf 内部转置为 [in,out], 两边数学等价。

## 3. 算子清单与 RKNN 关注点(待 07_算子支持与约束 文档核对)

| 算子 | 参数 | 预期 ONNX 表达 | 待核对 |
|---|---|---|---|
| LayerNorm | eps=1e-6, 带 weight+bias | LayerNormalization / ReduceMean 组合 | NPU 原生支持或拆分的精度 |
| Linear(bias) | 1152→1152, 1152→4304, 4304→1152 | Gemm/MatMul+Add | 大 K 的 fp16 累加精度 |
| SDPA 非因果 | 16头×72, scale=1/√72, 无 mask | Matmul+Softmax+Matmul | Softmax 在 seq=256 的支持 |
| GELU | tanh 近似 | Gelu(approximate=tanh) 或算子组合 | 近似模式是否一致 |
| 残差 Add | — | Add | — |
| 数据类型 | 全程 FP32 输入输出 | — | RK1828 是否支持 fp32 计算, 或强制 fp16/int8 |

## 4. 文件格式

- `vision_block{i}.onnx`: opset 17, 静态形状, FP32。
- `io_block{i}.npz`: `hidden_in`, `ref_out`(numpy savez, f32)。
- `meta_block{i}.json`: checkpoint 路径、权重键名、形状、种子、SHA256(onnx/输入/输出)。
- 板端输入输出二进制: f32 little-endian row-major `.bin`(rknn3_model_test 的具体输入格式待其 --help 确认后适配)。
- 误差报告: JSONL 追加, 字段见 compare_outputs.py。

## 5. 执行流程(标注机器)

1. **[开发机]** 导出: `python export_vision_block.py --checkpoint <pi05.safetensors> --layer 0 --out out/`
2. **[开发机]** ONNX 自检: onnxruntime 跑 io_block0.npz:hidden_in, 与 ref_out 比较 → 门槛 max_abs<1e-4(隔离导出错误)
3. **[开发机]** 转换: rknn3-toolkit(版本=板端 Runtime)ONNX→.rknn; 量化策略先 fp16(若支持 fp32 则两组都做)
4. **[传输]** .rknn + hidden_in.bin + ref_out.npz → 板端 /userdata 项目目录
5. **[板端]** 单卡运行: rknn3_model_test(或 SDK C 示例)加载 .rknn, 指定卡 0
6. **[板端或开发机]** 比较: compare_outputs.py --ref io_block0.npz:ref_out --got rknn_out.bin --shape 256,1152
7. 门槛(初值, 实测后校准): fp16 路径 rel_l2<2e-2 且 cosine>0.999; 不达标先查导出/布局, 再查转换配置, 不先怪 NPU。

## 6. tiny fixture 与真实权重的明确分离

| 路径 | 数据 | 用途 | 容忍度 |
|---|---|---|---|
| tiny fixture | 仓库内 28KB 随机权重, 几何 width=8/depth=2 | ApxInf CPU 参考自身的功能正确性(cargo test, 里程碑B) | atol=rtol=2e-5 |
| 真实权重单 block | 从真实 checkpoint 抽 layer 0 | 验证导出/转换/上卡(里程碑C) | 见第 7 步 |

两者不得互相替代; tiny 通过不代表真实权重路径正确, 反之亦然。

## 7. 待厂商文档回答的问题(文档到位后逐条核对)

1. RK1828 支持的输入 dtype(fp32 输入是否允许, 内部计算精度)
2. rknn3 Python API 转换入口与 config 参数(target_platform 写法)
3. rknn3 C API: 双卡 device 选择、输入输出内存(zero-copy?)接口
4. rknn3_model_test 的输入文件格式与参数
5. 动态形状支持(后续前缀 LM 的 prompt 变长需要)
6. 双模组使用指导的模型切分/并行模式
