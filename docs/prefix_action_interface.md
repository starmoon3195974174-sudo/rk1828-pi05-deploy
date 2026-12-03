# PI0.5 前缀与动作专家接口契约(已核实源码)

依据: ApxInf commit 5a75c5f8, cpu_pi05/{model.rs,config.rs,weights.rs}, apxinf-cpu/dense.rs

## 1. 前缀拼接(embed_prefix, cpu_pi05/model.rs:178-191)

| 项 | 值 | 代码位置 |
|---|---|---|
| 视觉特征 | vision 塔输出 [views*256, 2048](projector 后) | model.rs:125-176 |
| 文本 token | token_embedding 查表 [n_tokens, 2048] × **√2048** 缩放 | model.rs:186-190 |
| 拼接 | `concat(vision, lang)` 沿行轴 → **prefix [512+n_tokens, 2048]** f32 | model.rs:38-47(concat 沿 dim0) |
| 无 mask 元数据 | 不允许 padding mask / extra embodiment 元数据(参考路径直接拒绝) | pi05-cpu-reference.md:102 |

token 上限 max_token_len=200(config), LIBERO 实际 prompt 通常 <30。固定输入选 n_tokens=16(见复现实验)。

## 2. 位置编号与注意力 mask(prefix, model.rs:192-213)

- RoPE: theta=10000, **offset=0**(前缀从位置 0 开始), 1D half-split(head_dim=256, 128 个频率对)
- **注意力 mask: 无**。apxinf-cpu dense.rs:8-48 的 attention() 为纯非因果: scores=q@k^T/√256 + 稳定 softmax, 无任何 mask; GQA 按 kh=h/(nh/nkh) 分组(语言/动作专家均为 8 查询头 + 1 KV 头)
- 每层输出: 写回 hidden;**KV 留存**: k,v 各 [prefix_len, 1, 256] f32, 18 层共 36 个张量(model.rs:210-211 keys/values.push)

## 3. 动作专家读取点(step_with_modulation, model.rs:238-272)

- 输入: state [H,32] → action_in_proj → [H,1024]
- RoPE: **offset=prefix.tokens**(动作 token 位置排在前缀之后, model.rs:250-256)
- 每层: `k = concat(prefix.keys[i], k_new)` → 注意力 Q=[H,8,256] 对 K/V=[prefix_len+H,1,256](model.rs:257-262)
- adaRMSNorm 调制: modulation=[scale,shift,gate] ∈ R^{3×1024}, 由时间嵌入 → time_mlp_in(→silu)→time_mlp_out(→silu)→每层 modulation linear(model.rs:105-122)
- 门控残差: x + update×gate(model.rs:82-98)
- 输出: action_out_proj → velocity [H,32]; Euler: state += v×dt, dt=-1/10

## 4. 关键 dtype/布局

全程 f32(CPU 参考); 线性层已转置为 [in,out] 存储; RMSNorm 学习偏移已 1+w 折叠入 q/k/v/gate/up 权重(weights.rs:192-211)。

## 5. 与 CUDA 版差异提示

pi05/(CUDA) 有 fused kernel 与 BF16 路径; 数值契约以 cpu_pi05 + fixtures oracle 为准(已在本板验证 tiny fixture 全过)。
