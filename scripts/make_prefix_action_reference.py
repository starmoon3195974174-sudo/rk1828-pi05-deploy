#!/usr/bin/env python3
"""PI0.5 前缀 + 单步动作专家前向参考(NumPy f64, 流式读权重, 板端内存安全)。

语义依据: docs/prefix_action_interface.md (已核对的 cpu_pi05 契约)。
内存策略: safetensors 按层流式读取, 每层算完即弃, 只保留 K/V; 峰值 < 1GB。

输入:
  --vision-npy   视觉特征 [512,2048] f32 (io_full.npz:ref_out 或 RK1828 的 rt_output0.npy)
  --tokens       固定 token id 列表(默认 16 个固定 id; 有分词器后可换成真实指令)
  --noise-seed   初始动作噪声种子(默认 7), 形状 [H=10,32]
  --time         流时间步(默认 1.0 = 10步 Euler 的第一步)
输出(--out 目录):
  prefix_kv.npz      每层 K/V (post-RoPE), prefix_out, 输入快照
  velocity.npy       动作专家单步速度场 [10,32]
  meta.json          全部形状/SHA256/参数
"""
import argparse, hashlib, json, os, struct
import numpy as np

CKPT = "/userdata/pi05-deploy/models/pi05_libero_base/model.safetensors"
W_L, D_L, MLP_L, NH, NKV, HD = 2048, 18, 16384, 8, 1, 256   # Gemma-2B
W_A, MLP_A = 1024, 4096                                       # Gemma-300M
THETA, EPS = 10000.0, 1e-6
DTYPE = np.float64  # golden 计算精度


class CKPTReader:
    """按需流式读取 safetensors 张量(不常驻内存)。"""

    def __init__(self, path):
        self.f = open(path, "rb")
        n = struct.unpack("<Q", self.f.read(8))[0]
        self.hdr = json.loads(self.f.read(n))
        self.base = 8 + n

    def get(self, key, dtype=DTYPE):
        k = key if key in self.hdr else f"model.{key}"
        info = self.hdr[k]
        assert info["dtype"] == "F32", (key, info["dtype"])
        self.f.seek(self.base + info["data_offsets"][0])
        buf = self.f.read(info["data_offsets"][1] - info["data_offsets"][0])
        return np.frombuffer(buf, dtype="<f4").reshape(info["shape"]).astype(dtype)

    def get_rows(self, key, rows, dtype=DTYPE):
        """按行读取 [vocab, dim] 大表, 只取需要的行。"""
        k = key if key in self.hdr else f"model.{key}"
        info = self.hdr[k]
        vocab, dim = info["shape"]
        out = np.empty((len(rows), dim), dtype=dtype)
        for i, r in enumerate(rows):
            off = self.base + info["data_offsets"][0] + r * dim * 4
            self.f.seek(off)
            out[i] = np.frombuffer(self.f.read(dim * 4), dtype="<f4")
        return out


def rms_norm(x, scale):  # Gemma RMSNorm: (1+w) 在算子内
    return x * (1.0 / np.sqrt((x * x).mean(-1, keepdims=True) + EPS)) * (1.0 + scale)


def rope(x, offset):  # x [n, heads, 256], half-split, theta=10000
    n, h, d = x.shape
    half = d // 2
    freqs = 1.0 / (THETA ** (2.0 * np.arange(half, dtype=DTYPE) / d))
    pos = offset + np.arange(n, dtype=DTYPE)
    ang = pos[:, None] * freqs[None, :]            # [n, half]
    c, s = np.cos(ang)[:, None, :], np.sin(ang)[:, None, :]
    x1, x2 = x[..., :half], x[..., half:]
    return np.concatenate([x1 * c - x2 * s, x1 * s + x2 * c], axis=-1)


def attend(q, k, v):  # 非因果, GQA, scale=1/sqrt(256)
    n, nh, d = q.shape
    nk, nkh, _ = k.shape
    qT = q.transpose(1, 0, 2)                      # [nh,n,d]
    rep = nh // nkh
    kT = k.transpose(1, 0, 2).repeat(rep, 0)       # [nh,nk,d]
    vT = v.transpose(1, 0, 2).repeat(rep, 0)
    scores = qT @ kT.transpose(0, 2, 1) / np.sqrt(d)
    scores -= scores.max(-1, keepdims=True)
    p = np.exp(scores)
    p /= p.sum(-1, keepdims=True)
    return (p @ vT).transpose(1, 0, 2).reshape(n, nh * d)


def linear(x, w):  # 权重为 HF [out,in]
    return x @ w.T


def time_embedding(t, dim=W_A):
    half = dim // 2
    frac = np.arange(half, dtype=DTYPE) / (half - 1)
    period = 4e-3 * (4.0 / 4e-3) ** frac
    phase = t * 2 * np.pi / period
    return np.concatenate([np.sin(phase), np.cos(phase)])[None, :]  # [1,1024]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vision-npy", required=True)
    ap.add_argument("--tokens", default=None,
                    help="逗号分隔 token id; 默认 16 个固定 id")
    ap.add_argument("--horizon", type=int, default=10)
    ap.add_argument("--noise-seed", type=int, default=7)
    ap.add_argument("--time", type=float, default=1.0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    ck = CKPTReader(CKPT)

    tokens = ([int(x) for x in args.tokens.split(",")] if args.tokens
              else [2, 105, 2364, 107])  # 占位固定 id(无语义); 有分词器后换真实指令
    H = args.horizon

    # ---- 前缀 ----
    vision = np.load(args.vision_npy).astype(DTYPE)
    assert vision.shape == (512, 2048), vision.shape
    emb = ck.get_rows("paligemma_with_expert.paligemma.lm_head.weight", tokens)
    x = np.concatenate([vision, emb * np.sqrt(W_L)], axis=0)  # [512+ntok, 2048]
    P = x.shape[0]
    prefix_in = x.copy()

    keys, vals = [], []
    for i in range(D_L):
        p = f"paligemma_with_expert.paligemma.model.language_model.layers.{i}"
        h = rms_norm(x, ck.get(f"{p}.input_layernorm.weight"))
        q = rope(linear(h, ck.get(f"{p}.self_attn.q_proj.weight")).reshape(P, NH, HD), 0)
        k = rope(linear(h, ck.get(f"{p}.self_attn.k_proj.weight")).reshape(P, NKV, HD), 0)
        v = linear(h, ck.get(f"{p}.self_attn.v_proj.weight")).reshape(P, NKV, HD)
        keys.append(k.copy()); vals.append(v.copy())
        a = linear(attend(q, k, v), ck.get(f"{p}.self_attn.o_proj.weight"))
        x = x + a
        h = rms_norm(x, ck.get(f"{p}.post_attention_layernorm.weight"))
        gate = 0.5 * (hg := linear(h, ck.get(f"{p}.mlp.gate_proj.weight"))) \
            * (1 + np.tanh(np.sqrt(2 / np.pi) * (hg + 0.044715 * hg ** 3)))
        x = x + linear(gate * linear(h, ck.get(f"{p}.mlp.up_proj.weight")),
                       ck.get(f"{p}.mlp.down_proj.weight"))
        print(f"  前缀层 {i+1}/{D_L} 完成", flush=True)
    prefix_out = x.copy()

    # ---- 动作专家单步 ----
    rng = np.random.default_rng(args.noise_seed)
    noise = rng.standard_normal((H, 32), dtype=DTYPE)
    t_emb = time_embedding(args.time)
    cond = linear(t_emb, ck.get("time_mlp_in.weight")) + ck.get("time_mlp_in.bias")
    cond = cond / (1.0 + np.exp(-cond))  # silu = x*sigmoid(x)
    cond = linear(cond, ck.get("time_mlp_out.weight")) + ck.get("time_mlp_out.bias")
    cond = cond / (1.0 + np.exp(-cond))

    st = linear(noise, ck.get("action_in_proj.weight")) + ck.get("action_in_proj.bias")
    for i in range(D_L):
        p = f"paligemma_with_expert.gemma_expert.model.layers.{i}"
        for stage in ("input_layernorm", "post_attention_layernorm"):
            pass  # 调制在每层两处使用, 先算好
        m_att = linear(cond, ck.get(f"{p}.input_layernorm.dense.weight")) + ck.get(f"{p}.input_layernorm.dense.bias")
        m_mlp = linear(cond, ck.get(f"{p}.post_attention_layernorm.dense.weight")) + ck.get(f"{p}.post_attention_layernorm.dense.bias")

        def ada(x_, m):
            y = x_ * (1.0 / np.sqrt((x_ * x_).mean(-1, keepdims=True) + EPS))
            sc, sh, gt = np.split(m[0], 3)
            return y * (1.0 + sc) + sh, gt

        def gated(x_, upd, gt):
            return x_ + upd * gt

        h, gate_a = ada(st, m_att)
        q = rope(linear(h, ck.get(f"{p}.self_attn.q_proj.weight")).reshape(H, NH, HD), P)
        k = rope(linear(h, ck.get(f"{p}.self_attn.k_proj.weight")).reshape(H, NKV, HD), P)
        v = linear(h, ck.get(f"{p}.self_attn.v_proj.weight")).reshape(H, NKV, HD)
        kf = np.concatenate([keys[i], k], axis=0)
        vf = np.concatenate([vals[i], v], axis=0)
        a = linear(attend(q, kf, vf), ck.get(f"{p}.self_attn.o_proj.weight"))
        st = gated(st, a, gate_a)
        h, gate_m = ada(st, m_mlp)
        gate = 0.5 * (hg := linear(h, ck.get(f"{p}.mlp.gate_proj.weight"))) \
            * (1 + np.tanh(np.sqrt(2 / np.pi) * (hg + 0.044715 * hg ** 3)))
        st = gated(st, linear(gate * linear(h, ck.get(f"{p}.mlp.up_proj.weight")),
                              ck.get(f"{p}.mlp.down_proj.weight")), gate_m)
        print(f"  动作专家层 {i+1}/{D_L} 完成", flush=True)

    m_fin = linear(cond, ck.get("paligemma_with_expert.gemma_expert.model.norm.dense.weight")) \
        + ck.get("paligemma_with_expert.gemma_expert.model.norm.dense.bias")
    y = st * (1.0 / np.sqrt((st * st).mean(-1, keepdims=True) + EPS))
    sc, sh, _ = np.split(m_fin[0], 3)
    y = y * (1.0 + sc) + sh
    velocity = linear(y, ck.get("action_out_proj.weight")) + ck.get("action_out_proj.bias")

    np.savez_compressed(
        os.path.join(args.out, "prefix_action_ref.npz"),
        tokens=np.array(tokens, dtype=np.int64),
        vision_in=vision.astype(np.float32), prefix_in=prefix_in.astype(np.float32),
        prefix_out=prefix_out.astype(np.float32),
        **{f"layer{i}_k": keys[i].astype(np.float32) for i in range(D_L)},
        **{f"layer{i}_v": vals[i].astype(np.float32) for i in range(D_L)},
        noise=noise.astype(np.float32), time=np.array([args.time]),
        velocity=velocity.astype(np.float32))
    sha = lambda a: hashlib.sha256(np.ascontiguousarray(a, dtype=np.float32).tobytes()).hexdigest()
    json.dump({
        "vision_npy": os.path.abspath(args.vision_npy), "tokens": tokens,
        "horizon": H, "noise_seed": args.noise_seed, "time": args.time,
        "prefix_len": P, "velocity_sha256": sha(velocity),
        "velocity_absmax": float(np.abs(velocity).max()),
        "compute_dtype": "float64 -> f32 存储",
        "semantics": "docs/prefix_action_interface.md (cpu_pi05 契约)",
    }, open(os.path.join(args.out, "meta.json"), "w"), indent=2, ensure_ascii=False)
    print("OK ->", args.out)
    print(f"  prefix_len={P}  velocity {velocity.shape} absmax={np.abs(velocity).max():.4f}")


if __name__ == "__main__":
    main()
