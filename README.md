# 面试官模拟 RAG Agent

面向求职者的 AI 面试陪练工具：上传简历 / 项目文档 / 目标岗位 JD，AI 模拟面试官自由对话、即兴追问、复盘点评，且所有提问与点评均有原文依据、绝不编造。

支持纯 Python 本地轻量运行，也提供完整 `Dockerfile` + `docker-compose.yml` 容器化部署、多租户数据隔离与接口治理。

## 技术栈

`LangChain` · `LangGraph (SqliteSaver 持久化)` · `LangGraph CLI (Harness)` · `ChromaDB` · `FastAPI` · `Streamlit` · `Docker Compose` · 多后端可切换（DeepSeek 实测默认 + OpenAI 兼容端点接 GLM 等国内模型）· `BM25 + RRF` · `CrossEncoder 重排` · 本地 `bge-small-zh-v1.5` embedding

## 核心特性

- **混合检索**：BM25 关键词召回 + 向量语义召回，RRF（k=60）融合排序
- **重排精排**：本地 CrossEncoder（bge-reranker-base）对候选精排
- **端到端可用交互体验（UI & HTTP 全栈闭环）**：问答流式返回结构化 `[1]` 原文引用卡片（文件名 + 原文摘录可折叠核查），侧边栏支持知识库文档列表查看、一键删除与 `.docx` 自动解析入库；面试页支持**多工作空间（租户）与多目标岗位切换**、实时轮次/话题覆盖进度条、随时**提前结束并生成复盘报告**、五维均分进步趋势折线图与能力雷达图，以及复盘报告在线预览与 `.md` 一键下载；FastAPI 同步暴露完整 HTTP 面试状态机接口（`/interview/start`、`/interview/{thread_id}/reply`、`/interview/history`）
- **流式输出 + 生产级接口治理**：`/chat` 走 SSE 边生成边返回；支持 `X-API-Key` 常量时间鉴权、按客户端 IP 滑动窗口限流（`429 Retry-After`）、上传文件大小上限校验（`413`）、`/health` 健康探针，以及检索超时（`504`）+ 上游 LLM 三态熔断器（`closed → open → half_open`）与本地拒答优雅降级
- **多租户隔离 + 单文档增量索引**：支持通过 `X-Tenant-ID` 隔离物理文档目录、Chroma collection、BM25 内存索引、面试历史与跨会话记忆（重型 Embedding/Reranker 权重全局共享一份）；基于文档短 SHA-256 指纹做单文档增量 `upsert`（未改动文件幂等跳过零重算，彻底告别 `delete_collection` 全量重建）及 `DELETE /documents/{filename}` 精确删除
- **Langfuse 追踪**：配置 key 后所有 LLM 调用自动上报 trace（token 成本、延迟）；未配置零开销
- **对话质量评估（LLM-as-judge）**：三维 rubric（相关性/具体性/深挖引导力）1-5 分带锚点，judge 与生成端异源防偏袒；每条打分必须附一段**逐字引用的对话原文**作为证据锚点，报告会把它拿回原文里程序化回查（编造的引文会被标出来）——分数没法核对，引文可以。judge 本身再与异构模型 GLM-5.3 做跨模型一致性校准：20 条混合样本（12 条真实面试问题 + 8 条负面对照），二次加权 kappa **0.870**（相关性 0.804 / 具体性 0.879 / 深挖引导力 0.908）
- **决策路由指标与重复测量**：构造 good / vague / evasive 三场景对比追问率与追问饱和率——追问率中位数 45% vs 75%，追问饱和率 17% vs 100%，两项 margin 在 5 次重复运行中全部成立。生成侧 temperature=0.3 使单次结果不可复现，所以评估默认跑 5 次取中位数与跨度，而不是只看一次快照
- **会话落盘 + 单场评估**：每场面试结束自动把逐轮明细（决策动作、话题、问答原文）存到 `reports/sessions/`；`evaluation/eval_session.py` 可对任意一场真实面试逐轮跑 judge 并出报告。报告先看**决策分布**——追问占比为 0 意味着决策路由没在工作（曾因 structured output 静默失败整场零追问，只有这个指标能看出来）
- **跨会话记忆 + 固定 8 类目话题归一化**：从 JD + 简历抽取的话题锚点统一收敛至固定 8 大类目（`检索架构`、`Agent编排`、`评估与质量`、`工程与运维`、`视觉与算法`、`后端与全栈`、`AI辅助开发`、`综合与规划`），消除 LLM 自由起名导致的跨场话题漂移。每场结束后按归一化类目聚合强弱项（追问撞到 3 轮护栏记弱项、一次问过记强项），写入 Chroma `interview_memory` 并按租户 + 岗位分区；下一场同归属类目只保留最新一条（新强项稳定覆盖旧弱项）。抽取走规则不调 LLM，零额外成本；异常自动降级为空记忆
- **引用溯源 + 无出处拒答**：检索层向量相似度门限（0.2）硬约束，搜不到相关内容直接拒答，LLM 无编造空间
- **LangGraph Harness 调试**：`langgraph dev` 一条命令起本地服务 + 网页调试 UI（无需自研前端），图内 `interrupt()` 驱动多轮对话、平台按 thread 托管状态，每轮的 state / 决策路由 / 消息流都可在 UI 里逐步回放
- **自由对话式面试官**：无固定题单，面试官即兴提问 + 深入追问，最接近真人面试
- **LLM 决策路由**：每轮由 LLM 结构化决策（深挖追问 / 切换话题 / 结束面试），LangGraph 状态机保证流程可控
- **话题锚点**：从目标岗位 JD + 候选人简历/项目文档抽取 8 个话题锚点，面试围绕锚点自由发挥、不跑题
- **简历 / JD 上传即用**：面试页可直接上传 PDF、Word(.docx)（表格版式一并提取）、md、txt，提取出的文字先预览确认再作为本场面试的出题依据；上传的简历优先于 data/ 里的历史资料，其余文档继续供证据核实
- **程序化护栏**：同话题最多追问 3 轮（超限强制切题，代码硬校验）+ 话题覆盖率 + 20 轮上限强制收尾；LLM 决策非法（指向已覆盖话题等）时自动兜底；候选人回答不足 20 字或命中回避话术时由确定性规则强制追问——实测 LLM 会把「答不出来」读成「聊透了」，含糊场景追问率反而更低；充分度另由独立评分调用映射动作，评分与决策解耦避免互相污染
- **Prompt 注入防护**：候选人回答拼进 prompt 前先中和——折叠换行（轮次靠换行分隔，候选人内容里没有换行，就伪造不出新的一轮「面试官: ...」）、转义角色前缀、超长截断；命中「忽略以上指令」等特征时记日志
- **证据核实**：复盘时检索知识库比对回答中的硬事实（只核含数字/指标的声明，宁可漏报不可错报），与简历/论文矛盾处直接指出
- **Tool Calling**：复盘报告导出封装为 LangChain Tool（JSON Schema 定义），由 LLM 自主决定调用
- **离线评估**：自建 23 题测试集（含口语化问法），Recall@5 / MRR 指标

## 架构

```
┌──────────────────────────────────────────────┐
│                Streamlit UI                 │
│      💬 知识库问答         🎤 模拟面试         │
└──────────────┬──────────────────┬────────────┘
               │ HTTP             │ 直接调用
        ┌──────▼───────┐   ┌──────▼──────────────┐
        │  FastAPI     │   │  LangGraph 面试状态机 │
        │  /chat       │   │  决策路由 → 提问/追问 │
        │  /upload     │   │  → 复盘核实 → 报告    │
        └──────┬───────┘   └──────┬──────────────┘
               │                  │
        ┌──────▼──────────────────▼─────────────┐
        │           检索管线                     │
        │  BM25 ──┐                             │
        │  Vector ─┴─ RRF 融合 → CrossEncoder 重排│
        └──────┬────────────────────────────────┘
               │
    ┌──────────▼─────────┐    ┌──────────────────┐
    │  ChromaDB 向量库    │    │  DeepSeek LLM    │
    │  (bge-small-zh)    │    │  (生成/点评/核实)  │
    └────────────────────┘    └──────────────────┘
```

面试状态机（LangGraph）分两层：

**单轮子图**（一次面试官发言，`build_turn_graph()`，纯 DAG）：

```
START → 护栏检查（轮数≥20 或话题全覆盖？）──是──→ 复盘总结 + 证据核实
        │                                         → 调用 export_report → END
        └─否→ LLM 决策节点（结构化输出）
               ├─ 深挖追问 ──→ 面试官生成追问 → END
               ├─ 切换话题 ──→ 面试官挑未覆盖话题提问 → END
               └─ 结束 ─────→ 复盘总结 + 证据核实 → export_report → END
```

**整场循环图**（`build_interview_graph()`，Harness / CLI / Streamlit 共用）：

```
START → 话题锚点准备 → 问候语 → interrupt（等候选人回答）
                                   ↑                    ↓ 回答到达
                                   └── 单轮子图 ←───────┘
                                        │（决策=结束）
                                        └──→ 复盘打分 → 报告导出 → END
```

循环由 `interrupt()` 驱动：每轮结束图挂起等用户回答，由 `get_checkpointer()` 按 thread 持久化状态——优先使用 `SqliteSaver` 落盘到 `data/checkpoints.sqlite`（进程重启不丢会话），未安装 SQLite 扩展时自动优雅降级为 `MemorySaver`。子图单独编译成 DAG，供离线评估脚本按「每轮 invoke 一次」的方式复用。

## 消融实验（自建 23 题测试集）

| 检索方案 | Recall@5 | MRR |
|---|---|---|
| 纯向量检索（基线） | 0.725 | 0.597 |
| 纯 BM25 关键词检索 | 0.841 | 0.725 |
| 混合检索（BM25+向量，RRF） | 0.819 | 0.757 |
| **混合检索 + CrossEncoder 重排** | **0.978** | **0.906** |

混合检索将 Recall@5 从 0.725 提升至 0.819（+13.0%），叠加重排后达 0.978（较基线 +34.9%），MRR 从 0.597 提升至 0.906（+51.8%）。

**实测延迟**（本地 CPU，2026-10-20）：检索链路（门限+双路召回+重排）单次 P50 3.07s / P95 3.39s，4 线程并发吞吐 0.40 req/s（串行 0.32 req/s，+25%），瓶颈是本地 CrossEncoder 的 CPU 推理；端到端 7-11s（2026-09-04 测），波动主要来自 LLM 服务端首 token 延迟。

**实测成本**（2026-10-20，GLM-5.2）：一场 21 轮面试共 44 次 LLM 调用、88,413 token（输入 51,240 / 输出 37,173），按国内定价（输入 ¥8 / 输出 ¥28 每百万 token）折算约 **¥1.45/场**；单次调用平均延迟 13.9s（推理模型），整场约 10 分钟。

> 测试集含书面问法与真实口语化问法两类；指标为关键词命中口径的自建评测，仅供项目内消融对比。

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 配置

复制 `.env` 并填入 DeepSeek API Key（模型走 hf-mirror 国内镜像，默认已配置）。模型层配置集中在 `settings.py`（pydantic-settings），缺 key 会在第一次 LLM 调用时报清晰错误而非静默失败：

```
DEEPSEEK_API_KEY=sk-xxx
HF_ENDPOINT=https://hf-mirror.com
```

可选：Langfuse 追踪（langfuse.com 免费注册，填三个变量即自动启用，留空则零开销）：

```
LANGFUSE_PUBLIC_KEY=pk-lf-xxx
LANGFUSE_SECRET_KEY=sk-lf-xxx
LANGFUSE_HOST=https://cloud.langfuse.com
```

可选：生产加固与容错配置（均在 `settings.py` 有安全默认值，留空即保持本地零配置开发体验）：

```
API_KEY=your-secret-key          # 非空时开启 X-API-Key 请求头鉴权
RATE_LIMIT_RPM=60                # 每 IP 每分钟请求上限（0 = 关闭）
MAX_UPLOAD_BYTES=10485760        # 单文件上传大小上限（默认 10MB）
RETRIEVAL_TIMEOUT_SEC=15         # 检索超时阈值（超限返回 504）
LLM_STREAM_TIMEOUT_SEC=45        # 流式生成总超时阈值
CB_FAILURE_THRESHOLD=3           # 连续失败触发上游 LLM 熔断的阈值
CB_RECOVERY_SEC=30               # 熔断冷却恢复窗口（秒）
```

### 3. 准备知识库

将简历 / 项目文档 / 目标 JD 的 `.md` 或 `.txt` 文件放入 `data/` 目录（该目录已 gitignore，不会上传 GitHub）。

### 4. 运行方式

**A. 命令行问答**（混合检索 + 拒答）：

```bash
python app.py
```

**B. 命令行模拟面试**（自由对话式面试官：话题锚点 + 即兴追问 + 复盘 + 证据核实 + 报告导出）：

```bash
python agent.py
```

**C. 网页版**（推荐演示用，两个终端）：

```bash
uvicorn api:fastapi_app --host 127.0.0.1 --port 8000
streamlit run ui.py
```

Windows 也可直接双击 `start_ui.bat`（首次启动若出现 Streamlit 欢迎页，回车跳过即可）。面试标签页里可直接上传简历 / JD（PDF、Word、md、txt），提取出的文字先预览确认，再点开始面试——上传后约半分钟重建检索索引。

**D. LangGraph Harness 调试界面**（`langgraph dev`，本地一条命令起服务 + 网页调试 UI）：

```bash
langgraph dev          # 中文 Windows 用 dev.bat，或先 set PYTHONUTF8=1
```

启动后浏览器自动打开调试 UI（也可手动访问 `https://smith.langchain.com/studio/?baseUrl=http://127.0.0.1:2024`），在页面里**新建 Thread → Run** 开始面试，输入框提交回答即可，无需任何自定义前端。面试状态由平台按 thread 持久化，可随时查看每轮的 state、决策路由和消息流。首次启动需加载本地 embedding 模型，请耐心等待。

> 中文 Windows 注意：必须设置 `PYTHONUTF8=1`（`dev.bat` 已内置），否则 langgraph-api 会用 GBK 读取内置配置直接崩溃。

**E. Docker 容器化一键部署**（含 `/health` 探针与持久化卷挂载）：

```bash
docker compose up -d --build
```

启动后 FastAPI 服务监听 `http://127.0.0.1:8000`（健康检查 `GET /health`），Streamlit 界面在 `api` 健康就绪后自动监听 `http://127.0.0.1:8501`。

### 5. 测试

```bash
pytest tests/                     # 一键全跑；无 DEEPSEEK_API_KEY 时自动跳过 live 测试
pytest tests/ -m "not live"       # 只跑不依赖 API key 的纯逻辑测试
python tests/eval_retrieval.py    # 四模式消融评估（单独跑）
python evaluation/eval_judge.py   # 对话质量评估：三场景面试 + LLM-as-judge 跑分，默认重复 5 次（单独跑）
python evaluation/eval_session.py # 单场真实面试评估：读落盘的会话明细 + judge 跑分（单独跑）
python evaluation/route_repeat.py # 决策路由重复测量：三场景 × N 次，输出中位数与跨度（单独跑）
python evaluation/judge_calibration.py # judge 跨模型一致性校准：与第二评审比对照二次加权 kappa（单独跑）
python memory.py                  # 回填历史会话为记忆条目（冷启动跑一次，重复跑会跳过已回填场次）
```

CI：`.github/workflows/tests.yml`，push 后 GitHub Actions 自动跑（共 206 条测试用例；无 key 自动跑 191 条纯逻辑与架构用例，配 `DEEPSEEK_API_KEY` secret 后连 live 测试一起全跑）。

## 项目结构

```
├── app.py            # RAG 问答：加载→切分→向量化→混合检索→重排→拒答→生成
├── retrieval.py      # BM25 索引、RRF 融合、CrossEncoder 重排
├── agent.py            # LangGraph 面试状态机 + LLM 决策路由 + 话题锚点 + 证据核实 + Tool
├── memory.py         # 跨会话记忆：话题级强弱项抽取、写入、按岗位检索（复用 Chroma）
├── langgraph_app.py  # Harness 入口：暴露打好的循环图给 langgraph dev
├── langgraph.json    # LangGraph CLI 配置（graphs / env）
├── dev.bat           # Windows 一键启动 Harness（含 PYTHONUTF8）
├── models.py         # 模型工厂：DeepSeek / OpenAI 兼容（GLM 等），env 切换
├── settings.py       # pydantic-settings 集中配置，缺 key 启动即报错
├── api.py            # FastAPI 服务层（/chat SSE 流式、/upload）
├── ui.py             # Streamlit 界面（问答 + 模拟面试）
├── evaluation/       # 对话质量评估（LLM-as-judge 跑分 + 跨模型校准 + 决策路由重复测量 + 单场评估 + 报告）
├── reports/          # 每场面试的报告、成绩历史与会话明细（gitignore）
├── data/             # 知识库（gitignore）
├── tests/            # 测试脚本 + 23 题测试集
└── chroma_db/        # 向量库持久化（gitignore）
```

## 设计决策

- **为什么模型层用 DeepSeek**：RAG 架构与模型解耦，模型层可插拔；DeepSeek 是成本/可用性决策，切换其他模型只需改配置（实测 DeepSeek + OpenAI 兼容端点）。
- **为什么自由对话用状态机实现而非纯 LLM 对话**：纯自由对话会跑偏（话题漂移、忘记面试目的、迟迟不结束）；状态机 + LLM 决策路由让对话自由但有边界——话题锚点限定出题范围，轮数与覆盖率护栏强制收尾，每轮决策结构化、可解释。
- **为什么跨会话记忆不注入评分 prompt**：记忆只影响「下一场问什么」，不参与复盘打分。把「上次这个话题答得差」喂给评分模型，上一场的低分会带进下一场，练习越多分数越单调下滑——记忆会变成自我实现的预言。
- **拒答门限为什么用向量相似度而非重排分数**：英文预训练的重排模型对中文口语问法打分不稳定（实测相关问法低至 0.019 与无关问法 0.028 无法区分）；中文 embedding 的相似度信号实测相关 0.283~0.656 vs 无关 0.011~0.127，可稳定分离。

v1 是反馈式循环：固定题单 + 每答必点评，点评占据主导、提问机械推进，不像真实面试；v2 把点评整体挪到 wrap 环节，中间过程变成面试官主导的连续追问。
