# Qwen3.8-27B Q4_K_M · Kaggle 免费双 T4 · 160K 上下文 + MTP

在 Kaggle 免费 **GPU T4 ×2** 上运行 27B 模型，通过自建中继的反向 SSH 隧道提供 OpenAI 兼容 API。
这里是当前实际部署版本的源码；**运行配置以 [`2_run_server.ipynb`](2_run_server.ipynb) 为准**。

## 当前已验证配置

| 项目 | 实际值 |
|---|---|
| 模型 | `Qwen3.8-27B-TurboFCFusion-735-882-Here-Uncen-NEO-CODER-MAX-MTP-Q4_K_M.gguf` |
| 模型数据集 | `herminenliu/davidau-qwen3-8-27b-uncensored-mtp-gguf` |
| 运行时数据集 | `tahsinekajolasalami/llama-cpp-bin` |
| 加速器 | GPU T4 ×2；Internet ON |
| 上下文 | `--ctx-size 163840`（160K），`--parallel 1` |
| 主 KV cache | `q8_0 / q8_0`，`--flash-attn on` |
| MTP | `--spec-type draft-mtp`，嵌入主 GGUF，无需单独 draft 模型 |
| Draft KV cache | `--spec-draft-type-k q8_0 --spec-draft-type-v q8_0` |
| 实际成功启动参数 | `--n-gpu-layers 999 --batch-size 512 --ubatch-size 128` |
| API 模型名 | `qwen3.8-27b`，客户端可使用任意非空 `api_key` |

**不是**旧版的 64K / Q5_K_M / 独立 `mtp-Qwen3.8-27B-Q8_0.gguf`。当前模型的 MTP 张量已嵌入主 GGUF。

## 新开 Kaggle Notebook：Input 只挂这两项，不要猜文件

换到全新的 Notebook 时，模型文件根本不需要你手动挑。**你只需要在右侧 `Input → Add Input → Datasets` 里按完整名字添加下面两个数据集（整个数据集，不是里面的单个文件）**，剩下的路径查找、文件校验和启动都交给 `2_run_server.ipynb`：

| 在 Datasets 搜这个完整名字 | 用途 | 是否必需 |
|---|---|---|
| `herminenliu/davidau-qwen3-8-27b-uncensored-mtp-gguf` | 里面包含主模型 `Qwen3.8-27B-TurboFCFusion-735-882-Here-Uncen-NEO-CODER-MAX-MTP-Q4_K_M.gguf`；同目录的 `mmproj-F16.gguf` 也已包含 | 必需 |
| `tahsinekajolasalami/llama-cpp-bin` | 已编译好的 `llama-server` 运行时；脚本会优先选含 `sm_75` 的 T4 版本 | 必需 |

- **不要**去搜索框里挑一个 `.gguf`、`.bin` 或 `llama-server` 文件；按上表添加**整个数据集**，文件由脚本在 `/kaggle/input` 下递归查找。
- **不需要**第三个数据集，不需要单独找 MTP/draft 模型，也不需要 `1_setup_dataset.ipynb` 或 `1b_setup_llama.ipynb`。MTP 已嵌入主 GGUF；`mmproj` 对当前纯文本用法是可选的。
- 不要换成名字相近的旧模型（64K/Q5_K_M）或自选量化版本；如搜索结果很多，认准**发布者 + 数据集 slug 的完整组合**。
- 同时确认 Notebook 的 Session options 为 **GPU T4 ×2**、**Internet ON**。
- 添加后就按顺序 Run All。Cell 1 打印 `Configuration validated` 及实际的 `model dir` / `llama.cpp` 路径即说明挂载正确；若挂了其他文件，脚本会报错并点名缺少的模型或运行时，不会随便加载一个猜中的文件。
- 每次新建 Notebook 都要重新添加 Input（Kaggle 不会从旧 Notebook 自动继承）。

## 内存回退顺序

1. 160K + MTP + draft q8 + 全 GPU + 默认 compute batch。
2. 默认启动在 T4 ×2 上因图计算缓冲区显存不足失败：`failed to allocate CUDA1 buffer`。
3. 自动降到 `--batch-size 512 --ubatch-size 256`，实测仍因 `failed to allocate CUDA1 buffer` 失败。
4. 自动降到 `--batch-size 512 --ubatch-size 128`，**160K 全 GPU + MTP 启动成功**。
5. 若仍失败才逐级减少 GPU 层；128K 仅作为最后回退。实际选中的设置会打印在 Kaggle 日志中。

判断是否真的为 160K：`/slots` 返回 `n_ctx: 163840, speculative: true`；`/v1/models` 的 `n_ctx` 同为 `163840`。

## 使用已部署的服务

当前中继主机取自仓库 [`relay.txt`](relay.txt) 第一条非注释行；当前地址：

```text
OpenAI Base URL: http://8.217.149.139:18080/v1
Model:           qwen3.8-27b
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://8.217.149.139:18080/v1", api_key="none")
reply = client.chat.completions.create(
    model="qwen3.8-27b",
    messages=[{"role": "user", "content": "你好"}],
)
print(reply.choices[0].message.content)
```

或直接使用仓库的 [`chat.py`](chat.py)：

```powershell
python chat.py --url http://8.217.149.139:18080 --thinking
```

> 这是公网 HTTP 接口，未设置 API Key 鉴权，请勿发送密码、私钥或其他敏感数据。中继地址变化时只改 `relay.txt`。

## 网络路径：固定中继，而不是临时隧道

```text
OpenAI 客户端
   ↓ HTTP :18080
8.217.149.139（自建中继，sshd 只做端口转发）
   ↑ 反向 SSH（由 Kaggle worker 发起）
Kaggle T4 ×2 上的 llama-server 127.0.0.1:8080
```

- `TUNNEL_MODE = "ssh"`：只使用自有中继，不创建 `trycloudflare` 等临时公网地址。
- 中继端 sshd 需要 `GatewayPorts clientspecified`、`AllowTcpForwarding yes`，并允许 TCP 18080 入站。
- 同一个中继端口同时只能有一条反向转发。重跑前先在 Kaggle 中停止旧 worker；旧连接占用 18080 时，新会话会报 `remote port forwarding failed for listen port 18080`。
- Kaggle 会话结束后反向隧道随之消失；免费 GPU 会话有运行时限，这不是永久托管服务。

## 重新部署

1. Kaggle Notebook 设置 **GPU T4 ×2**、**Internet ON**，挂载上面的模型与 runtime 两个数据集。
2. 使用**私有副本**运行，不要在公开仓库或公开 Notebook 中写入真实 SSH 私钥。
3. 公开版 [`2_run_server.ipynb`](2_run_server.ipynb) 已清空输出并把私钥替换为环境变量 `RELAY_SSH_PRIVATE_KEY`；中继 IP 从 `relay.txt` 读取，也可用 `RELAY_HOST` 覆盖。
4. 按顺序执行 Run All。启动成功后查看日志里的 `provider : ssh-relay` 与 `SERVER URL`，再验证 `/health`、`/slots` 和一次真实 `/v1/chat/completions`。
5. 公开版不含私钥。若使用自己的中继，请放入自己的、仅对该中继有效的部署密钥，并设置好 `authorized_keys`。

## 速度和 MTP 验证

MTP（multi-token prediction）使用嵌入的 next-token 预测头作为草稿分支，由主模型验证，能减少逐 token 解码的往返；draft KV 也量化为 q8_0，避免额外显存把 160K 挤爆。

- 此前同环境对照：关闭 MTP 约 10.11 token/s，开启 MTP 约 11.09 token/s，约 **+9.6%**。
- 当前稳定中继上首次冷启动短请求实测：输出 32 tokens / 2576 ms ≈ **12.42 token/s**；`draft_n = 33`、`draft_n_accepted = 19`，证明草稿分支实际工作。
- 速度随输入长度、是否 thinking、采样参数与 GPU 分配波动；以 `/v1/chat/completions` 返回的 `timings` 为准。

## 常见故障

| 现象 | 处理 |
|---|---|
| 默认或 ubatch 256：`failed to allocate CUDA1 buffer` | 正常；当前笔记本会自动降级到 batch 512 / ubatch 128，不要手动取消中间重试 |
| `remote port forwarding failed for listen port 18080` | 中继端口被旧反向隧道占用或未释放；停掉旧 Kaggle/隧道，确认中继 `ss -ltnp` 中 18080 空闲后重启 |
| `Permission denied (publickey)` | 私有部署中的 SSH 密钥与中继 `authorized_keys` 不匹配；公开版需自行设置 `RELAY_SSH_PRIVATE_KEY` |
| 能连 SSH 但公网打不开 | 检查 sshd `GatewayPorts clientspecified`、中继云安全组/防火墙 TCP 18080 |
| `/health` 返回 503 | 模型仍在加载或启动失败；加载期可通过 `/slots` 看槽位是否出现，就绪后 `/health` 为 200 |
| 只看到 128K | 启动回退到了最后档；查 Kaggle 日志的 `Selected runtime settings` 和实际 `/slots`，不要仅凭配置常量判断 |

## 仓库文件

- [`2_run_server.ipynb`](2_run_server.ipynb)：当前部署主程序（Kaggle 上实际执行的 notebook；公开副本已脱敏、清空输出）。
- [`relay.txt`](relay.txt)：当前稳定中继公网地址。
- [`chat.py`](chat.py)：OpenAI 兼容流式命令行客户端。
- [`README.md`](README.md)：本文件，记录实测配置、部署与排错。
- `1_setup_dataset.ipynb`、`1b_setup_llama.ipynb`：早期其他模型方案的准备脚本，不是当前已验证部署的运行步骤。
