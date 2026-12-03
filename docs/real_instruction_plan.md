# 真实指令接入需求(阶段2第4步)

## 分词器(已解决 ✅)

- 来源: https://storage.googleapis.com/big_vision/paligemma_tokenizer.model (匿名可下, 4.26MB)
- 板端路径: /userdata/pi05-deploy/models/paligemma_tokenizer/tokenizer.model
- 词表 257152, 与 checkpoint 一致
- ApxInf 惯例(PromptTokenizer, processors/tokenize.py:124-137): BOS + 指令 + "\n", **不填充**(max_token_len=200 只是上限)

## 测试指令与实测长度

指令: "put both moka pots on the stove"
token 序列: [2, 1065, 2145, 705, 1161, 37801, 611, 573, 37932, 108]
**有效长度 10**(BOS + 8 + \n), 未截断未填充

## 形状差异: 当前图 vs 真实指令

| 项 | 当前已验证 | 真实指令需要 |
|---|---|---|
| 文本 token 数 | 4(占位) | 10 |
| 前缀长度 P | 516 | **522** |
| 前缀 A/B 输入 | [516, 2048] | [522, 2048] |
| 前缀 K/V 每层 | [516, 1, 256] | [522, 1, 256] |
| 动作专家 K/V 输入 | [516+H, ...] 处 concat | [522+H, ...] |
| 动作专家 RoPE 常量表 | 位置 516..525 | 位置 522..531 |

## 需要改动的文件(全部在板端仓库 devlocal)

1. `scripts/export_prefix_chunks.py` — P 从 516→522(RoPE 常量表按 P 生成)
2. `scripts/export_action_step.py` — 前缀 K/V 输入形状与 RoPE offset=522
3. 重新 ONNX 导出 → 笔记本重转 fp16/core8 → 新包回传(不覆盖现有已验证模型)
4. golden 链重算(make_prefix_action_reference.py 接受 --tokens)

## 仍缺的项(明确列出, 不算已验证)

1. **机器人状态接入**: pi05_libero_base 的 policy_preprocessor.json 含 `pi05_prepare_state_tokenizer_processor_step`(状态离散化进 prompt), ApxInf 的 discrete_state 路径标注为 Reserved —— 真实 LIBERO 语义复现需要核对这一步的具体编码; 本轮数值链路验证用零状态占位
2. **真实双视图**: 本轮用一张照片复用两视图, 已注明
3. **归一化统计应用**: norm_stats.json 在 CPU 参考里用于反归一化动作; 卡端链路目前输出归一化域动作, 后处理在 CPU

## 不做的事(本轮)

- 不截短指令冒充真实验证
- 不覆盖已通过验证的 P=516 模型与产物
- 不启动双卡优化 / LIBERO 成功率评测
