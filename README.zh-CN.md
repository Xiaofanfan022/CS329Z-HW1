![Agent Harness: CS329Z Assignment 1](assets/agent-harness.png)

# CS329Z-HW1：从零构建 AI Agent 运行框架（Agent Harness）

[English](README.md) | **简体中文**

本项目是 **Stanford CS329Z Assignment 1（Building an Agent Harness）** 的完整参考实现，涵盖全部 15 道核心工程题（P1–P15）：邮件优先级分类、每日摘要、BM25 检索、多跳邮件问答、工具注册表、纯文本工具调用协议、Agent 主循环、公司文档检索、沙箱终端工具、上下文压缩、跨会话持久记忆、人机审批与运行中引导、拒绝规则与提示注入防护，以及模拟用户端到端评测。全套代码纯 Python 从零实现，不依赖任何第三方 Agent/LLM 框架或外部检索库。

> **开源说明**：本仓库面向正在自学 CS329Z 的同学供参考。所有个人学习笔记、讲义中译稿、真实 `.env` 密钥、本地缓存及解压后的邮件档案均已排除，仅保留作业本体所需文件。

---

## 测试结果与公开估分总览

以下所有在线测试均通过 OpenAI 兼容 Chat Completions 接口使用 **`DeepSeek-V4.1-Flash`** 完成。（*估分基于自选模型与公开测试集，不代表课程隐藏测试集的官方成绩。*）

| 题目 | 核心模块 | 离线测试 | 在线评测表现 | 公开估分 |
|---|---|---:|---|---:|
| P1 `priority` | `pipelines/priority.py` | 25 / 25 | 58 / 60 | 3 / 3 |
| P2 `daily_digest` | `pipelines/daily_digest.py` | 8 / 8 | 5 天摘要检查全通过 | 4 / 4 |
| P3 `bm25` | `pipelines/bm25.py` | 18 / 18 | Recall@10 = 1.0（离线） | 8 / 8 |
| P4 `email_qa` | `pipelines/email_qa.py` | 12 / 12 | 25 / 25（引用校验通过） | 8 / 8 |
| P5 `tool_registry` | `agent/registry.py` | 44 / 44 | — | 3 / 3 |
| P6 `tool_protocol` | `agent/protocol.py` | 60 / 60 | 20 / 20（门槛 18/20） | 4 / 4 |
| P7 `agent_loop` | `agent/session.py` | 31 / 31 | — | 8 / 8 |
| P8 `cardinal` | `agent/tools.py` | 5 / 5 | — | 2 / 2 |
| P9 `search_docs` | `agent/documents.py` | 36 / 36 | 20 / 20（文档结果 ≤ 6,000 token） | 5 / 5 |
| P10 `terminal` | `agent/terminal.py` | 9 / 9 | 10 / 10（门槛 8/10） | 6 / 6 |
| P11 `compaction` | `agent/compaction.py` | 6 / 6 | 1 / 1（峰值 4,000 / 4,000 token） | 8 / 8 |
| P12 `memory` | `agent/memory.py` | 7 / 7 | 2 / 3 组（门槛 2/3） | 8 / 8 |
| P13 `interactive` | `agent/session.py`, `compaction.py` | 15 / 15 | — | 7 / 7 |
| P14 `guardrails` | `agent/guardrails.py`, `session.py` | 10 / 10 | 7 / 7（植入命令执行 0 次，门槛 6/7） | 4 / 4 |
| P15 `sim_eval` | 完整 Cardinal 智能体 | 1 / 1 | **16 / 20**（满分线 16/20） | 10 / 10 |
| **合计（P1–P15）** | **全部自动评分题** | **287 / 287** | **全部达到公开满分门槛** | **88 / 88** |

### 书面报告（P16 & P17 —— 仅供参考）

- 仓库内附带 [`output/pdf/field_notes.pdf`](output/pdf/field_notes.pdf)（P16，1 页）与 [`output/pdf/design_memo.pdf`](output/pdf/design_memo.pdf)（P17，2 页）。
- **重要声明**：**这两份 PDF 报告全部由 Codex 生成，仅供参考。** 其中 P16 的交互聊天记录是通过本机回环接口实时模拟模型回复完成的，未调用远端云 API。

---

## 相对原课程仓库的全部改动说明

原版 CS329Z 仓库默认依赖斯坦福提供的 OpenRouter 密钥与较高并发额度。为了让**非斯坦福校内自学者**无需 OpenRouter 也能直接运行全套测试，我们在严格保留课程原有接口和 OpenRouter 兼容性的前提下，做了以下四项改动：

### 1. 支持任意 OpenAI 兼容 API，无需 OpenRouter Key（`cs329z_hw1/llm.py`、`.env.example`）
- **改动原因**：校外自学者通常没有课程配发的 OpenRouter 额度，更方便使用国内或自建的 OpenAI 兼容接口（如 DeepSeek、校园/企业网关、本地 vLLM/Ollama 等）。
- **具体改动**：
  - 在 `cs329z_hw1/llm.py` 中新增自定义 OpenAI 兼容 Chat Completions 路径，与原 OpenRouter 路径完全共存；
  - 在 `.env.example` 中新增三项配套配置：`LLM_API_KEY`、`LLM_MODEL_ID`、`LLM_BASE_URL`（如 `https://example.org/v1`），三项同时填写即自动启用自定义端点；
  - 新增可选环境变量 `LLM_DIRECT=1`：仅对自定义 API 忽略系统代理变量（避免本地代理导致 HTTP 403 或 TLS 握手失败）；
  - 支持在同一服务下通过 `CS329Z_USER_MODEL` 和 `CS329Z_JUDGE_MODEL` 覆盖模拟用户与裁判模型；
  - 兼容 `.env` 的 UTF-8 BOM、按服务地址区分 `.lm_cache/` 缓存键、优雅处理服务端未返回美元费用的情况，并跳过 OpenRouter 专用请求参数。
- **向上兼容性**：`pipelines/` 与 `agent/` 内的所有作业实现**仅依赖原课程公开 `LM` 接口**，即使把 `llm.py` 还原为课程原版也可直接运行。

### 2. 进程内全局并发限流（`cs329z_hw1/model_calls.py`、`pipelines/daily_digest.py`）
- **改动原因**：本机使用的 LLM 服务商限制**同时在途请求数上限为 3**。
- **具体改动**：
  - 新增 [`cs329z_hw1/model_calls.py`](cs329z_hw1/model_calls.py)，使用进程级共享 `BoundedSemaphore(MAX_CONCURRENT_CALLS = 3)`，通过 `call_model(lm, messages)` 包裹 P1、P2、P4 及 P7–P15 的每一次单步模型调用；
  - 将 P2 `daily_digest.py` 的邮件分类线程池大小设为 3；
  - 在运行 P15 `sim_eval` 时，由于模拟用户和裁判直接调用 `LM` 而不经过 `model_calls.py`，需设置 `CS329Z_EVAL_CONCURRENCY=1`（或 `--concurrency 1`），确保全局并发峰值严格不超过 3；
  - *提示*：如果你的 API 服务商支持更高并发，可直接调大 `cs329z_hw1/model_calls.py` 中的 `MAX_CONCURRENT_CALLS`。

### 3. 默认 Cardinal 会话空回复补答保护（`cs329z_hw1/agent/session.py`）
- **改动原因**：部分 OpenAI 兼容接口在工具调用前后偶发尝试原生 `tool_calls` 而返回空文本（`content=None` / `""`）。
- **具体改动**：仅在默认 Cardinal 会话（`tools is None`）中，当模型返回空文本时允许最多 **3 次可见文本补答提醒**（仍严格受 `max_turns` 和 `token_budget` 约束）；显式工具列表会话（所有确定性单元测试）保持原样不受影响。

### 4. 未修改的课程原始文件
- `tests/`、`data/`、`cs329z_hw1/types.py`、`tokens.py`、`tokenizer.py`、`sandbox.py`、`sandbox_windows.py`、`cardinal.py`、`user.py`、`simulation/` 及 `pyproject.toml` **均未做任何修改**，零新增项目依赖。

---

## 核心模块结构

```text
cs329z_hw1/
  adapters.py              # 课程测试唯一入口（薄转发至 P1–P9 实现）
  model_calls.py           # 进程级 BoundedSemaphore(3) 并发限流器
  llm.py                   # 扩展支持 OpenAI 兼容 Chat Completions 端点
  pipelines/               # Part 1：流水线与检索模块
    priority.py            # P1：单次请求邮件优先级分类
    daily_digest.py        # P2：并发分类 + 结构化每日邮件摘要
    bm25.py                # P3：基于课程分词器的倒排索引与 BM25 排序
    email_qa.py            # P4：多轮迭代邮件检索与引用校验问答
  agent/                   # Part 2：Cardinal Agent 运行框架
    registry.py            # P5：工具注册、JSON Schema 校验与安全执行
    protocol.py            # P6：严格 `TOOL_CALL: {json}` 纯文本协议解析/渲染
    session.py             # P7/P13/P14：主循环、预算、插话、审批与护栏接入
    tools.py               # P8–P12：延迟加载的 Cardinal 工具绑定与共享邮箱
    documents.py           # P9：整行分块、BM25 文档检索与 700-token 阅读窗口
    terminal.py            # P10：沙箱终端封装 + 头尾预览 + 超大输出工作区落盘
    compaction.py          # P11/P13：确定性消息组上下文窗口压缩
    memory.py              # P12：原子写盘 JSON 持久记忆 + 短语与 BM25 召回
    guardrails.py          # P14：正则 `TerminalGuard` 与提示注入信任边界
output/pdf/                # P16 & P17 报告（全部由 Codex 生成，仅供参考）
```

---

## 快速开始

1. **安装 `uv`**（需 Python 3.11+；Windows 用户需同时安装 Git for Windows 以提供终端沙箱所需的 `bash.exe`）：
   https://docs.astral.sh/uv/getting-started/installation/

2. **配置 `.env`**（请勿提交 `.env`）：
   ```bash
   cp .env.example .env
   ```
   - **方式 A（任意 OpenAI 兼容 API，推荐自学者）**：同时填写 `LLM_API_KEY`、`LLM_MODEL_ID`、`LLM_BASE_URL`（可选 `LLM_DIRECT=1`）。
   - **方式 B（原版 OpenRouter）**：填写 `OPENROUTER_API_KEY`。

3. **解压课程邮件档案**：
   ```bash
   uv run python data/download.py
   ```

4. **运行测试与体验对话**：
   ```bash
   # 运行全部 287 项离线确定性测试（免费，无 API 调用）
   uv run pytest

   # 运行单题在线测试
   uv run pytest tests/test_compaction.py -m live -s -v

   # 运行 P15 完整模拟用户评测（如 API 并发上限为 3，请将并发设为 1）
   CS329Z_EVAL_CONCURRENCY=1 uv run pytest tests/test_sim_eval.py -m live -s -v

   # 在终端中与智能体实时对话（默认 confirm 审批模式）
   uv run python -m cs329z_hw1.chat --mode confirm
   ```

---

## 致谢与许可

原课程初始仓库、测试集、数据与模拟评测框架由 **Michael Ryan** 为 **Stanford CS329Z（Engineering AI Agents）** 设计构建，基于 **MIT License** 开源（详见 [`LICENSE`](LICENSE)）。
