"""自动跑一场完整面试，用于统计单场 token 成本。

答案来自固定池、按顺序循环——目的是产生一场结构完整的会话（抽取话题 →
问候 → 多轮决策/提问 → 复盘 → 报告），不是模拟真实用户。会真实调用 LLM，
所以只在需要取成本数据时手动跑。

跑完后从 Langfuse 拉这段时间的 token 数：
    GET /api/public/v2/observations?fromStartTime=...&toStartTime=...

用法：
    python tests/bench_cost.py
"""
import logging
import os
import sys
import time

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

from dotenv import load_dotenv

load_dotenv(os.path.join(BASE_DIR, ".env"))

from langgraph.checkpoint.memory import MemorySaver  # noqa: E402
from langgraph.types import Command  # noqa: E402

import agent  # noqa: E402

# 覆盖检索、Agent 设计、评估、工程化四类，让决策路由有东西可追问
ANSWERS = [
    "我做过一个 AI 面试官项目。检索层是 BM25 加向量双路召回，RRF 融合之后用 CrossEncoder 重排，"
    "自建 23 题测试集上 Recall@5 从 0.725 提升到 0.978，MRR 从 0.597 到 0.906。",
    "选型上主用智谱 GLM，也验证过 DeepSeek。两个都走 OpenAI 兼容协议，所以模型层是可插拔的，"
    "切换只改配置，不动业务代码。",
    "Agent 部分用 LangGraph 状态机，每轮让 LLM 做结构化决策：深挖追问、切换话题、结束面试。"
    "决策输出用 Pydantic 约束，非法值有程序兜底。",
    "护栏有三层：同话题最多追问三轮、总轮数上限二十轮、话题覆盖率必须走完。"
    "这些是代码硬校验，不依赖 LLM 自觉。",
    "评估用 LLM-as-judge，三个维度相关性、具体性、深挖引导力，各 1 到 5 分带锚点。"
    "judge 和生成端异源，避免自己评自己。",
    "每条打分都要求先摘一段对话原文当证据，报告会拿这段引文回原文里程序化回查，"
    "编造的引文会被标出来。",
    "我发现过一个真实缺陷：候选人回答里打换行就能在 prompt 里伪造一轮面试官发言。"
    "修复是折叠换行加转义角色前缀，因为轮次分隔符本来就是换行。",
    "工程化方面有 GitHub Actions CI 和一百多个测试用例，覆盖检索、护栏、决策路由和接口层。",
    "可观测性接了 Langfuse，每次 LLM 调用的 token 成本和延迟都能看到。"
    "没配 key 的时候是零开销。",
    "性能实测检索链路单次 P50 约三秒，四线程并发只有零点四 QPS，瓶颈在本地 CrossEncoder 的 CPU 推理。",
    "毕设做的是交通视频分析，YOLOv8n 检测加 DeepSORT 跟踪，再做虚拟检测线计数和像素到物理的测速，"
    "mAP@0.5 到 93.2%，ID 切换比 SORT 降低 46.7%。",
    "毕设里对比过 Faster R-CNN、YOLOv5s 和 YOLOv8n，最后选 YOLOv8n 是因为它在 35 FPS 下精度够用，"
    "工程上更容易部署。",
    "我的开发方式是 Vibe Coding：先写 PRD 和接口契约，再让 AI 按契约生成代码，"
    "然后靠测试和实际运行结果验收。",
    "我在持续做代码审查，逐行过核心模块，确保每个技术决策都能自己讲清楚。",
]


def main() -> None:
    logging.basicConfig(level=logging.WARNING)
    graph = agent.build_interview_graph(MemorySaver())
    config = {"configurable": {"thread_id": f"cost-bench-{int(time.time())}"}}

    print("[i] 启动面试（会真实调用 LLM）")
    result = graph.invoke(agent.init_state(), config)
    rounds = 0
    while "__interrupt__" in result:
        answer = ANSWERS[rounds % len(ANSWERS)]
        result = graph.invoke(Command(resume=answer), config)
        rounds += 1
        print(f"[轮 {rounds}] {agent._last_ai_text(result)[:70]}")
    print(f"\n[i] 面试结束，共 {rounds} 轮")


if __name__ == "__main__":
    main()
