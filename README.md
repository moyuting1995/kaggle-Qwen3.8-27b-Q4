# Qwen3.8-27B Q4_K_M · 160K 上下文 · MTP 投机解码（Kaggle 双 T4）

在 Kaggle 免费双 T4（30 GiB）上跑 **Qwen3.8-27B Q4_K_M**，上下文 **160K**，KV cache 用 **q8_0**，
并开启 **MTP 投机解码**（multi-token prediction）提升生成速度。

对外暴露 OpenAI 兼容 API：`https://xxxx.trycloudflare.com/v1`，任何 OpenAI 客户端直接接。

---

## 为什么是这个组合

| 项目 | 选择 | 原因 |
|---|---|---|
| 模型 | `qtum/Qwen3.8-27B-GGUF` 的 `Qwen3.8-27B-Q4_K_M.gguf`（16.53 GiB） | 只有上游仓库带 MTP head；`Uncensored` 系列没有 |
| 上下文 | 163840（160K） | 显存与 prefill 时间的平衡点 |
| KV cache | `q8_0` | 160K 时 5.31 GiB，f16 要 10.7 GiB 装不下 |
| MTP | `mtp-Qwen3.8-27B-Q8_0.gguf`（2.95 GiB） | 一次前向出多个 token，实测 1.5–1.8 倍 |
| 分片 | 交给 llama.cpp 的 `--fit` | 自动按两卡可用显存分配，不需要手调 `--tensor-split` |

### 显存账（双 T4 约 30.2 GiB）

```
Q4_K_M 权重        15.66
mmproj              0.59
MTP head (Q8_0)     2.95
KV 160K (q8_0)      5.31
CUDA 缓冲           ~2.0
──────────────────────────
合计               26.51 GiB   余量 3.7 GiB
```

`ORIG` 注意：mmproj 和 MTP head 默认都落在 device 0，如果手动写死 `--tensor-split` 反而会让
llama.cpp 放弃自动分配。这里刻意**不写** `--tensor-split`，由 `--fit`（默认开启）处理。

---

## 三步跑起来

### 1. 建模型数据集（跑一次）

`1_setup_dataset.ipynb`，Internet ON，不需要 GPU。

下载三个文件并打包成私有 Kaggle Dataset `qwen38-27b-q4-k-m-gguf`：

| 文件 | 大小 |
|---|---:|
| `Qwen3.8-27B-Q4_K_M.gguf` | 16.53 GiB |
| `mmproj-Qwen3.8-27B-Q8_0.gguf` | 0.59 GiB |
| `mtp-Qwen3.8-27B-Q8_0.gguf` | 2.95 GiB |

### 2. 编译 llama.cpp（跑一次）

`1b_setup_llama.ipynb`，GPU T4 x2 + Internet ON，约 26 分钟，产出 `llama-cpp-bin` 数据集。

MTP 投机解码需要较新的 llama.cpp（含 `--spec-type draft-mtp`）。如果你的 `llama-cpp-bin`
是 2025 年之前编译的，重新跑一次这个 notebook。

### 3. 起服务

`2_run_server.ipynb`：GPU T4 x2 + Internet ON，**Add Input 挂上两个数据集**（`qwen38-27b-q4-k-m-gguf`
和 `llama-cpp-bin`），Run All。

输出的关键日志：

```
Configuration validated
   model file   : .../Qwen3.8-27B-Q4_K_M.gguf
   mmproj       : .../mmproj-Qwen3.8-27B-Q8_0.gguf
   mtp head     : .../mtp-Qwen3.8-27B-Q8_0.gguf
   context size : 163840
```

启动参数（由 notebook 拼出）：

```
llama-server --model Qwen3.8-27B-Q4_K_M.gguf
  --spec-type draft-mtp --spec-draft-model mtp-Qwen3.8-27B-Q8_0.gguf
  --mmproj mmproj-Qwen3.8-27B-Q8_0.gguf
  --n-gpu-layers 999 --ctx-size 163840 --parallel 1
  --cache-type-k q8_0 --cache-type-v q8_0
  --flash-attn on --fit-print on --jinja
```

---

## 速度预期

| 场景 | t/s |
|---|---:|
| 短上下文 + MTP | 24–28 |
| 160K 填满 + MTP | 18–22 |
| 不开 MTP（对照） | 13–15 |

首次把 160K 上下文灌满时，prefill 约 **9 分钟**（T4 上 27B Q4 的 prefill 速度约 300 t/s）。
这是长上下文最疼的地方：一次塞一本书、后面多轮提问没问题，但别每轮都重开。

---

## 隧道

`TUNNEL_MODE = "auto"` 依次尝试：自有 relay → cloudflared（QUIC 被 429 时自动换 HTTP/2）
→ pinggy → serveo → localtunnel。

自有 relay 的 IP 不写死，从 `relay.txt` 读：

```
https://raw.githubusercontent.com/moyuting1995/kaggle-Qwen3.8-27b-Q4/main/relay.txt
```

换中继机器只改这个文件。中继侧用 `relay-kit/` 里的 kit 一键配置（见 `relay-kit/README.md`）。

---

## 常见问题

**`libcudart.so.12: cannot open shared object file`**
→ Cell 3 会 pip 装 `nvidia-cuda-runtime-cu12` / `nvidia-cublas-cu12`，确保 Internet ON。

**`unknown speculative type: mtp`**
→ 参数值必须是 `draft-mtp`（带连字符），不是 `mtp`。另外 llama.cpp 太旧也会不认，重跑 1b。

**`CUDA error: out of memory (device 0)`**
→ 总显存够但单卡爆了。把 `CTX_SIZE` 降到 131072，或从启动命令里删掉 `--mmproj`（纯文本不需要）。

**启动日志里看不到 `draft-mtp`**
→ MTP head 没挂上。检查数据集里是否有 `mtp-Qwen3.8-27B-Q8_0.gguf`，Cell 1 会打印 `mtp head :` 那行。

**速度没变化**
→ 投机解码对结构化输出（代码、JSON）接受率高，对闲聊低。用生成代码测才看得出差距。
