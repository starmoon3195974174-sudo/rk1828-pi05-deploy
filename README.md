# PI0.5 on RK3588 + 2×RK1828 (RKNN3)

在 RK3588 EVB + 双 RK1828 PCIe 加速卡上部署 PI0.5 视觉-语言-动作模型的完整工程记录与可复现脚本。

基于 [ApxInf](https://github.com/infinigence/ApxInf)(Rust 边缘推理引擎)的 CPU 参考路径 + RKNN3 图级编译推理。
**上游 ApxInf 官方不支持 RKNN**——本项目把 PI0.5 拆成四个静态子图(视觉塔/前缀LM×2/动作专家)分别离线转换为 RKNN3 模型,主机侧用自研 ctypes FFI 编排 10 步流匹配去噪。

## 结果一览(RK3588 + 2×RK1828, fp16, 8 核/卡)

| 指标 | 数值 | 验证方式 |
|---|---|---|
| 最终动作 vs CPU golden(f64) | rel_L2 = 7.4e-3, cosine = 0.999973(真实指令版) | 逐位对拍, 多轮一致 |
| 单请求延迟(常驻+零拷贝) | **1.11 s**(真实指令 P522 版) | 墙钟实测 |
| warm-start replan 模式 | ~0.90 s(动作段 10.9× 加速) | 对齐官方算法验证 |
| 吞吐(双卡流水线) | **1.16 req/s**(串行 0.915) | 4 请求压测 |
| 冷启动模型加载 | ~60 s(一次性) | — |
| 视觉塔 CPU 基线 | 5040ms → 卡上 139ms(**36×**) | torch f32 vs RK1828 fp16 |
| 官方 CPU 参考交叉验证 | 与自研 golden 一致到 1.2e-6 | ApxInf a8f0202 fp32_reference |
| 厂商同级 ViT 参考 | Qwen3-VL-4B vision 单卡 98ms | 厂商自带模型 |
| **LIBERO-10 闭环 50 局(当前生产 OPT-D)** | **47/50 = 94%, 推理 P50 578ms, P95max 591ms** | 10 任务×5 种子, 520 步 |
| 生产配置(OPT-D) | V5 FP16 + warm1 + P2-4 视觉塔图块输入 + P2-2 视觉零拷贝 + P2-7 KV_A 补同步交叠 | 见 `docs/production_optd_config.md` |

### 延迟演进(同一任务口径)
```
168s(工具链裸跑) → 2.8s(FFI常驻) → 1.27s(K/V驻留) → 1.11s(零拷贝) → 0.90s(warm-start replan) → 0.662s(V5+warm1 B组 50局) → 0.578s(OPT-D 50局, 当前生产)
```

### 10 步流匹配逐步误差(卡端 vs CPU golden)

| 步 | t | velocity rel_L2 | state rel_L2 | state cosine |
|---|---|---|---|---|
| 0 | 1.0 | 2.1e-3 | 2.3e-4 | 1.000000 |
| 5 | 0.5 | 2.2e-3 | 1.2e-3 | 0.999999 |
| 9 | 0.1 | 5.1e-3 | 3.6e-3 | 0.999993 |

全部有限值, 无发散; 最终动作范数比 1.0004。

## 关键设计结论

1. **RKNN3 是图级编译推理, 不是逐算子 kernel**——ApxInf 的 Backend trait(逐算子分发)不适合直接实现; 且 v1.2.0 独立 MatMul API 明确仅支持 RK3572 不支持 RK182X。正确路径: 子图整体转换 + 主机侧编排。
2. **子图划分**: 视觉塔(静态形状, 首选) → 前缀 LM(定长 516/522, 输出 36 路 K/V 显式张量) → 动作专家单步(K/V 作输入, 10 步循环)。Runtime 托管 KV cache 无跨模型共享证据, 不采用。
3. **core_num=8 必须显式设置**: load_onnx 默认只用 1 核(~639MB), 大模型直接 MODEL_SETUP 失败。
4. **K/V 驻留优化**: 前缀 K/V 在 10 步里不变, 输入缓冲驻留卡内, 每步只传 state+t_emb → 动作循环 4.3× 加速, 全程 2×。
5. **双卡是显存逼出来的分工**(四模型 ~5.5GB > 单卡 ~5.1GB), 改善的是吞吐不是单请求延迟。

## 目录

- `scripts/` — 全部可复现脚本(导出/参考/对拍/FFI/基线/压测)
- `docs/` — 设计文档: 接口契约、集成设计、验证方案、基线报告、真实指令接入计划
- `results/` — 基准数据(JSON): 各段验证报告、误差、时延
- `tools/` — 板端辅助(USB 文件传输等)

## 复现环境

- 硬件: RK3588 EVB + 2×RK1828(PCIe, pcie_rkep 驱动)
- 板端: Ubuntu 22.04 aarch64, RKNN3 Runtime v1.2.0(librknn3_api 1.2.0 b4806e01)
- 转换机: Ubuntu x86_64(WSL2), rknn3-toolkit v1.2.0(厂商 SDK, 需自行获取, 本项目不分发)
- 模型: [lerobot/pi05_libero_base](https://huggingface.co/lerobot/pi05_libero_base)(需自行下载)

## 快速开始(有卡有 SDK 的前提下)

```bash
# 板端环境核验
bash scripts/board_verify.sh
# CPU 参考正确性(tiny fixture)
bash scripts/run_tiny_fixture.sh
# ...完整流程见 docs/ 与 scripts/ 内注释
```

## 许可与边界

- 本项目代码/文档: Apache-2.0(与上游 ApxInf 对齐)
- 不包含: 瑞芯微 RKNN3 SDK/文档/runtime(厂商专有, 请从厂商渠道获取)、PI0.5 权重(上游 HuggingFace)、转换产物 .rknn/.weight(上游权重衍生品, 按需受控分享给协作者)
- 数值验证范围: 数值链路正确性(固定输入); 真实任务成功率需 LIBERO 仿真/实机评测, 不在本仓库范围内

## 致谢

ApxInf(infinigence)、Rockchip RKNN3 SDK、Physical Intelligence / LeRobot PI0.5、OpenPI。
