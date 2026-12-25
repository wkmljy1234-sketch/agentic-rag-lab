# Agentic RAG Lab

一个可复现的 **检索增强生成（RAG）与工具调用 Agent 对照实验项目**。项目不只演示“能回答”，还把固定 RAG、重排序、工具调用 Agent 和带证据门控的自适应 LangGraph Agent 放在同一评测集、同一模型与同一语料上比较答案质量、证据覆盖和资源成本。

## 它能做什么

输入一道需要跨文档推理的问题，例如：

> Were Scott Derrickson and Ed Wood of the same nationality?

`adaptive_rag` 会先规划查询、通过 MCP 搜索本地语料，再判断证据是否足够。第一轮只找到其中一位导演的国籍时，它会生成第二条针对另一位导演的查询；补齐两份依据后输出 `yes`，并给出 `[Scott Derrickson]`、`[Ed Wood (film)]` 两个可核对的来源。

项目包含检索侧重不同、但共享同一评测框架的方法：

1. 不使用检索的直接回答基线；
2. Dense、Hybrid RRF、Hybrid + CrossEncoder 重排序的固定 RAG；
3. 可自主决定工具与查询次数的 Tool-calling Agent；
4. `plan → retrieve → grade → retry/answer → verify → revise` 的 LangGraph 自适应流程。

## 架构

```mermaid
flowchart LR
    Q[Question] --> G[LangGraph state machine]
    G -->|plan / grade / verify| D[DeepSeek flash]
    G -->|MCP stdio| M[MCP retrieval server]
    M --> H[Hybrid retriever]
    H --> E[BGE dense embeddings]
    H --> B[BM25 lexical index]
    H --> R[CrossEncoder reranker]
    G --> T[Answer + exact title citations]
    T --> A[EM / F1 / evidence / citation / cost metrics]
```

关键点：

- **真实 MCP 服务**：`search_corpus`、`get_document`、`calculator` 由独立 stdio 子进程提供；Agent 侧使用官方 MCP Client 发现并调用工具。
- **混合检索**：`BAAI/bge-small-en-v1.5` 本地嵌入与 BM25 排名通过 Reciprocal Rank Fusion 融合，再由 `cross-encoder/ms-marco-MiniLM-L-6-v2` 重排。
- **可控证据循环**：证据门控不足时最多补检索到 3 轮；回答后再核验事实是否被引用支持，最多修订一次。工具调用次数、Token、延迟和每一步决策都写入 JSONL trace。
- **公平比较**：所有生成方法共享 `deepseek-flash`、temperature 0、top-4 检索深度和小型封闭语料；固定基线与 Agent 的成本一并报告。

## 实测结果

执行日期：2026-12-25。12 道来自 HotpotQA `distractor` validation 的多跳题，汇集为 120 篇文档的封闭语料。以下是该小型诊断集的结果，**不是 HotpotQA 全维基榜单成绩**。

| 方法 | EM | Answer F1 | 支持文档最终覆盖 | 首轮 Recall@4 | 引用召回 | 平均 LLM 调用 | 平均工具调用 | 平均延迟 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Direct LLM | 50.0% | 70.1% | — | — | — | 1.00 | 0.00 | 3.57 s |
| Dense RAG | 66.7% | 77.0% | 87.5% | 87.5% | 87.5% | 1.00 | 1.00 | 2.79 s |
| Hybrid RAG (RRF) | 66.7% | 71.4% | 83.3% | 83.3% | 83.3% | 1.00 | 1.00 | 2.62 s |
| Hybrid + rerank RAG | 66.7% | 77.0% | 91.7% | 91.7% | 91.7% | 1.00 | 1.00 | 2.83 s |
| Tool-calling Agent | **75.0%** | 87.8% | **100%** | 87.5% | **100%** | 2.33 | 2.00 | 5.18 s |
| Adaptive RAG Graph | 66.7% | **88.8%** | **100%** | 87.5% | **100%** | 4.25 | 1.25 | 8.30 s |

如何解读：

- 固定方案里，Hybrid + rerank 的支持文档覆盖最高（91.7%）；两种 Agent 最终都覆盖了 100% 的支持文档。
- Tool-calling Agent 的 EM 为 75.0%，比最佳固定方案高 8.3 个百分点，同时把平均输入 Token 从约 582 提高到 3,925，延迟从 2.83 秒提高到 5.18 秒。
- Adaptive RAG 的答案 F1 最高（88.8%），但 EM 没有同步提高；它的平均延迟为 8.30 秒、平均输出 Token 为 913。12 道题中有 3 道触发了额外检索，说明“需要时才补检索”的机制确实被使用。
- 样本只有 12 题、每个配置只运行一次，因此这些数字适合证明实验闭环和展示权衡，不能当成普遍结论。完整表格、分类结果和低分案例见 [实验报告](artifacts/evaluations/final-hotpotqa-12/report.md)。

## 快速运行

需要 Python 3.11 稳定版；首次运行会下载约几百 MB 的嵌入/重排模型，并调用 DeepSeek API。

```bash
cd outputs/agentic-rag-lab

# 在全新环境中
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt

# 本工作区已经准备共享稳定环境时：
export PYTHONPATH=src
export HF_HOME="$PWD/../../work/hf-cache"

# 1. 下载公开数据、生成本地向量并建立索引
../../work/env/bin/python scripts/prepare_data.py --limit 12

# 2. 只跑一个问题，查看实际检索和答案
../../work/env/bin/python scripts/ask.py \
  "Were Scott Derrickson and Ed Wood of the same nationality?" \
  --method adaptive_rag

# 3. 复现完整对照评测
../../work/env/bin/python scripts/run_eval.py \
  --limit 12 --run-name my-replication
```

`.env` 需要 `DEEPSEEK_API_KEY`，仓库只提交空值的 `.env.example`。模型名、服务地址和超时时间都可配置。

## 测试

```bash
../../work/env/bin/pytest -q
```

当前 6 项单元测试通过，覆盖 HotpotQA 归一化与 F1、引用解析、证据覆盖率、三种检索模式、非法查询处理以及 MCP 计算器的安全表达式限制。真实 API、MCP 子进程和 LangGraph 流程由正式评测的 72 次 live 运行验证，全部状态为 `ok`。

## 目录

```text
src/agentic_rag_lab/
  agents/               # 固定 RAG、工具调用 Agent、Adaptive LangGraph
  evaluation/           # 指标、运行器、报告生成
  dataset.py            # HotpotQA 小型封闭语料构建
  embeddings.py         # BGE 与 CrossEncoder 封装
  index.py              # Dense / BM25 / RRF / rerank
  mcp_server.py         # 独立 MCP stdio 服务
  mcp_client.py         # 持久 MCP Client
  llm.py                # ChatOpenAI + 用量与延迟计量
scripts/                # 建索引、运行评测、单题演示
data/mini_hotpot/       # 可审计的 12 题 / 120 文档数据快照
artifacts/evaluations/  # 结果 JSONL、配置、汇总和 Markdown 报告
tests/
```

## 简历表述参考

以下数字来自本次实测；投递前建议自己重新运行并调整措辞。

- 设计并实现 4 种 RAG/Agent 策略，在统一模型、语料与检索深度下完成 12 道 HotpotQA 多跳题对照实验；工具调用 Agent 的 EM 达 75.0%、答案 F1 达 87.8%，支持文档覆盖由最佳固定基线的 91.7% 提升至 100%。
- 基于 LangGraph 实现带证据充分性判断、查询重写、迭代检索和回答核验的状态机，并以 MCP 暴露检索、文档读取和计算工具；所有 12 道题最终覆盖到支持文档，平均 LLM 调用 4.25 次。
- 构建可复现评测框架，同时记录 EM、Token F1、Recall@k、引用召回、Token、延迟与逐步 trace；通过成本分析量化发现 Tool Agent 将延迟从 2.83 秒提高到 5.18 秒，为方案选择提供依据。

## 局限与下一步

- 这是封闭小语料上的诊断实验，不是全维基检索或论文级新方法；论文投稿需要更多题、多次重复、置信区间和更强基线。
- 当前“核验”是模型辅助判断，不是形式化证明；下一步可加入人工标注的支持事实定位、引用忠实度评审和校准研究。
- 可扩展的方向包括 Multi-Agent Solver/Critic 对照、query router、成本约束下的早点停止策略，以及小模型 reranker/router 的轻量微调。
- HotpotQA 数据来自 [hotpotqa/hotpot_qa](https://huggingface.co/datasets/hotpotqa/hotpot_qa)，使用时请保留原数据集许可与引用信息。
