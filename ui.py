"""Streamlit UI（WBS 5.1 生产增强版）：知识库问答 Tab + 模拟面试 Tab。

分两个终端启动（或直接 docker compose up -d --build）：
  1. uvicorn api:fastapi_app --host 127.0.0.1 --port 8000
  2. streamlit run ui.py
"""
import json
import os
import uuid
from typing import Any

from langgraph.types import Command
import requests
import streamlit as st

# 与 agent 不同，history 只依赖标准库，charts 也只在函数内部才导入 plotly：
# 两者都可以在顶部导入，不会拖慢首屏。
import charts  # noqa: E402
import history as history_mod  # noqa: E402
from history import DEFAULT_JOB, SCORE_DIMENSIONS, load_history  # noqa: E402

# 注意：`agent` 与 `app` 在下面的函数内部延迟导入。
# 若在顶层导入，页面加载时就会拉起 torch / sentence-transformers，
# 把首屏阻塞 1-2 分钟（tests/test_ui.py 对此有回归锁）。

API = os.environ.get("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
DEFAULT_API_KEY = os.environ.get("API_KEY", "")

st.set_page_config(page_title="面试官模拟 RAG Agent", layout="centered")
st.title("🎯 面试官模拟 RAG Agent")


def _sanitize_tenant(raw: str) -> str:
    cleaned = (raw or "").strip()
    if not cleaned:
        return "default"
    if cleaned.isascii() and 1 <= len(cleaned) <= 64 and all(
        c.isalnum() or c in "_-" for c in cleaned
    ):
        return cleaned
    return "default"


def _api_headers(tenant_id: str) -> dict[str, str]:
    headers = {"X-Tenant-ID": _sanitize_tenant(tenant_id)}
    key = (st.session_state.get("ui_api_key") or DEFAULT_API_KEY or "").strip()
    if key:
        headers["X-API-Key"] = key
    return headers


def _parse_sse_with_sources(resp, holder: dict):
    """逐块产出回答文本，并把服务端推送的 sources 引用元数据收集进 holder。"""
    for line in resp.iter_lines(decode_unicode=True):
        if not line or not line.startswith("data: "):
            continue
        d = json.loads(line[6:])
        if "chunk" in d:
            yield d["chunk"]
        elif "answer" in d:
            yield d["answer"]
        elif "sources" in d:
            holder["sources"] = d["sources"]
        elif "error" in d:
            yield f"⚠️ {d['error']}"


def stream_qa(question: str, tenant_id: str) -> tuple[str, list[dict]]:
    """向 /chat 发 POST 请求并流式渲染回答；返回 (完整回答文本, 引用出处列表)。"""
    holder: dict[str, Any] = {"sources": []}
    try:
        with requests.post(
            f"{API}/chat",
            headers=_api_headers(tenant_id),
            json={"question": question},
            timeout=180,
            stream=True,
        ) as resp:
            if resp.status_code != 200:
                detail = "接口返回异常"
                try:
                    detail = resp.json().get("detail", detail)
                except Exception:
                    pass
                msg = f"⚠️ {detail}"
                st.warning(msg)
                return msg, []
            text = st.write_stream(_parse_sse_with_sources(resp, holder))
            return str(text or ""), holder.get("sources") or []
    except Exception as e:
        msg = f"⚠️ 无法连接后端（请确认 uvicorn 已启动于 {API}）：{e}"
        st.warning(msg)
        return msg, []


def _render_sources(sources: list[dict]) -> None:
    if not sources:
        return
    with st.expander(f"📎 引用原文核查（共 {len(sources)} 条检索依据）"):
        for s in sources:
            st.markdown(f"**[{s.get('id')}] `{s.get('source', '未知文档')}`**")
            st.caption(s.get("snippet", ""))


def _read_report_markdown(report_name: str, tenant_id: str) -> str:
    if not report_name:
        return ""
    safe = os.path.basename(report_name)
    base = (
        history_mod.REPORTS_DIR
        if tenant_id == "default"
        else history_mod.get_tenant_reports_dir(tenant_id)
    )
    path = os.path.join(base, safe)
    if not os.path.isfile(path):
        return ""
    try:
        with open(path, encoding="utf-8") as f:
            return f.read()
    except OSError:
        return ""


page = st.sidebar.radio("模式切换", ["💬 知识库问答", "🎤 模拟面试"], key="page")

with st.sidebar.expander("⚙️ 工作空间与目标岗位", expanded=False):
    raw_tenant = st.text_input(
        "用户空间 ID（多用户隔离）",
        value="default",
        help="仅限字母、数字、下划线与连字符；不同空间拥有独立知识库、历史成绩与跨场记忆。",
        key="ui_tenant_raw",
    )
    current_tenant = _sanitize_tenant(raw_tenant)
    if raw_tenant.strip() and current_tenant == "default" and raw_tenant.strip() != "default":
        st.warning("空间 ID 含非法字符，已回退至 default")
    current_job = (
        st.text_input(
            "目标岗位标签",
            value=DEFAULT_JOB,
            help="例如：AI 应用开发 / 软件测试 / 工业视觉。按岗位独立追踪跨场弱项记忆。",
            key="ui_job",
        ).strip()
        or DEFAULT_JOB
    )
    if DEFAULT_API_KEY or st.session_state.get("ui_api_key"):
        st.text_input("API Key", value=DEFAULT_API_KEY, type="password", key="ui_api_key")

# ---------------- 知识库问答页（经由 FastAPI） ----------------
if page == "💬 知识库问答":
    st.caption(
        f"当前空间：`{current_tenant}` ｜ 回答强制带原文引用并附出处摘录；检索不到相关内容明确拒答，绝不编造。"
    )
    with st.sidebar:
        st.header("📚 知识库管理")
        st.caption("支持 md / txt / pdf / docx；基于 SHA-256 指纹单文档增量入库（未变更文件秒级跳过）。")
        uploaded = st.file_uploader("上传知识文档", type=["md", "txt", "pdf", "docx"])
        if uploaded is not None and st.session_state.get("_last_kb_upload") != (
            current_tenant,
            uploaded.name,
            len(uploaded.getvalue()),
        ):
            upload_name = uploaded.name
            upload_bytes = uploaded.getvalue()
            # /upload 接口层锁定接收 md/txt/pdf；Word 简历在前端预提取表格+正文转为 .md 上传
            if upload_name.lower().endswith(".docx"):
                import app

                try:
                    extracted = app.extract_text(upload_bytes, upload_name)
                    upload_name = os.path.splitext(upload_name)[0] + ".md"
                    upload_bytes = extracted.encode("utf-8")
                except ValueError as e:
                    st.error(f"Word 文档解析失败：{e}")
                    upload_bytes = b""

            if upload_bytes:
                with st.spinner("增量同步索引中…"):
                    try:
                        resp = requests.post(
                            f"{API}/upload",
                            headers=_api_headers(current_tenant),
                            files={"file": (upload_name, upload_bytes)},
                            timeout=300,
                        )
                        if resp.ok:
                            data = resp.json()
                            st.session_state["_last_kb_upload"] = (
                                current_tenant,
                                uploaded.name,
                                len(uploaded.getvalue()),
                            )
                            status_map = {
                                "created": "新增入库",
                                "updated": "增量更新",
                                "unchanged": "内容未变，秒级跳过",
                            }
                            tag = status_map.get(data.get("index_status", ""), "已同步")
                            st.success(
                                f"{tag}：{data.get('saved')}（总片段 {data.get('chunks')}）"
                            )
                        else:
                            st.error(f"上传失败：{resp.json().get('detail', '接口返回异常')}")
                    except Exception as e:
                        st.error(f"无法连接后端上传接口：{e}")

        # 展示当前租户已入库文档列表与一键删除（后端未启动时静默降级）
        try:
            docs_resp = requests.get(
                f"{API}/documents",
                headers=_api_headers(current_tenant),
                timeout=1.5,
            )
            if docs_resp.ok:
                kb_docs = docs_resp.json().get("documents") or []
                if kb_docs:
                    st.caption(f"已入库文档（{len(kb_docs)} 份）：")
                    for doc_item in kb_docs:
                        d_name = doc_item["name"]
                        kb_col1, kb_col2 = st.columns([4, 1])
                        kb_col1.caption(
                            f"📄 {d_name} ({max(1, doc_item.get('size_bytes', 0) // 1024)} KB)"
                        )
                        if kb_col2.button("🗑️", key=f"del_{current_tenant}_{d_name}", help=f"删除 {d_name}"):
                            del_resp = requests.delete(
                                f"{API}/documents/{d_name}",
                                headers=_api_headers(current_tenant),
                                timeout=30,
                            )
                            if del_resp.ok:
                                st.rerun()
        except Exception:
            pass

        if st.session_state.get("qa_messages"):
            if st.button("🧹 清空问答对话"):
                st.session_state.qa_messages = []
                st.rerun()

    if "qa_messages" not in st.session_state:
        st.session_state.qa_messages = []
    for m in st.session_state.qa_messages:
        with st.chat_message(m["role"]):
            st.write(m["content"])
            if m["role"] == "assistant" and m.get("sources"):
                _render_sources(m["sources"])

    question = st.chat_input(
        "问点什么，例如：车辆计数误差控制在多少？（输入「开始面试」切换面试模式）",
        key="qa_input",
    )
    if question:
        if "开始面试" in question:
            st.session_state.page = "🎤 模拟面试"
            st.session_state.start_interview = True
            st.rerun()
        st.session_state.qa_messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.write(question)
        with st.chat_message("assistant"):
            with st.spinner("检索中…"):
                answer, sources = stream_qa(question, current_tenant)
                _render_sources(sources)
        st.session_state.qa_messages.append(
            {"role": "assistant", "content": answer, "sources": sources}
        )

# ---------------- 模拟面试页（本地持久化 LangGraph agent） ----------------
elif page == "🎤 模拟面试":
    st.caption(
        f"当前空间：`{current_tenant}` ｜ 目标岗位：`{current_job}` ｜ "
        "基于 JD+简历抽取固定 8 大类目话题锚点，自由追问 + 护栏防跑偏；支持随时提前收尾并下载复盘报告。"
    )

    def start_interview():
        import agent

        try:
            graph = agent.build_interview_graph(agent.get_checkpointer())
            thread_id = f"{current_tenant}__{uuid.uuid4().hex}"
            config: Any = {"configurable": {"thread_id": thread_id}}
            with st.spinner("正在加载模型并抽取话题锚点（首次约 1 分钟）…"):
                init = agent.init_state(tenant_id=current_tenant, job=current_job)
                result = graph.invoke(init, config)
            st.session_state.interview = {
                "graph": graph,
                "config": config,
                "tenant_id": current_tenant,
                "job": current_job,
                "state": dict(result),
                "log": [("assistant", agent._last_ai_text(result))],
                "finished": False,
            }
        except Exception as e:
            st.error(f"面试启动失败（请检查 .env 中的 API Key 配置或网络连接）：{e}")

    def advance(answer: str):
        import agent

        it_state = st.session_state.interview
        is_exit = answer.strip().lower() in agent.EARLY_EXIT_COMMANDS
        display_user = "（主动结束面试，请求生成复盘报告）" if is_exit else answer
        try:
            result = it_state["graph"].invoke(Command(resume=answer), it_state["config"])
        except Exception as e:
            st.error(f"本轮调用异常，会话进度已保留，可直接重试：{e}")
            return False
        it_state["log"].append(("user", display_user))
        it_state["state"] = dict(result)
        it_state["finished"] = bool(result.get("finished"))
        it_state["log"].append(("assistant", agent._last_ai_text(result)))
        return True

    def _sync_uploads() -> bool:
        """把编辑过的简历 / JD 预览内容写入对应租户目录，仅在内容变化时增量同步索引。"""
        import agent
        import app

        changed = False
        target_dir = app.get_tenant_data_dir(current_tenant, base_dir=agent.DATA_DIR)
        for kind, key in (("resume", "resume_preview"), ("jd", "jd_preview")):
            text = (st.session_state.get(key) or "").strip()
            if not text:
                continue
            name = agent.UPLOADED_RESUME if kind == "resume" else agent.UPLOADED_JD
            path = os.path.join(target_dir, name)
            current = ""
            if os.path.isfile(path):
                with open(path, encoding="utf-8") as f:
                    current = f.read().strip()
            if text != current:
                agent.save_uploaded_doc(text, kind, tenant_id=current_tenant)
                changed = True
        if changed:
            agent.reset_checker()
            with st.spinner("正在增量同步检索索引…"):
                app.rebuild_index(tenant_id=current_tenant)
        return changed

    it = st.session_state.get("interview")

    # ---------- 可选：上传本次面试要用的简历 / 岗位 JD ----------
    with st.expander("📄 上传简历 / 岗位 JD（可选）", expanded=not it):
        st.caption(
            "支持 PDF、Word(.docx)、md、txt。提取出的文字先显示在下面，确认无误再点开始按钮；"
            "不传则沿用当前空间 data 目录里已有的资料。"
        )
        col_resume, col_jd = st.columns(2)
        with col_resume:
            resume_up = st.file_uploader(
                "简历", type=["pdf", "docx", "md", "txt"], key="up_resume"
            )
        with col_jd:
            jd_up = st.file_uploader(
                "岗位 JD 文件（可选）", type=["pdf", "docx", "md", "txt"], key="up_jd"
            )

        if resume_up is not None and st.session_state.get("_seen_resume") != resume_up.name:
            import app

            st.session_state["_seen_resume"] = resume_up.name
            try:
                st.session_state.resume_preview = app.extract_text(
                    resume_up.getvalue(), resume_up.name
                )
            except ValueError as e:
                st.session_state.resume_preview = ""
                st.error(f"简历解析失败：{e}")

        if jd_up is not None and st.session_state.get("_seen_jd") != jd_up.name:
            import app

            st.session_state["_seen_jd"] = jd_up.name
            try:
                st.session_state.jd_preview = app.extract_text(jd_up.getvalue(), jd_up.name)
            except ValueError as e:
                st.error(f"JD 解析失败：{e}")

        if st.session_state.get("_seen_resume"):
            st.text_area("简历文字（提取结果，可直接修改）", key="resume_preview", height=220)
        st.text_area(
            "岗位 JD（可直接粘贴文字，也可上传文件；留空表示不用 JD）",
            key="jd_preview",
            height=120,
        )

    btn_col1, btn_col2 = st.columns([1, 1])
    with btn_col1:
        start_clicked = st.button("▶️ 开始 / 重新开始面试")
    with btn_col2:
        early_wrap_clicked = bool(
            it and not it.get("finished") and st.button("🛑 提前结束并生成复盘")
        )

    if start_clicked or st.session_state.pop("start_interview", False):
        _sync_uploads()
        start_interview()
    elif early_wrap_clicked:
        with st.spinner("正在汇总评分、核实简历硬数字并导出复盘报告…"):
            if advance("__finish__"):
                st.rerun()

    # ---------- 历史面试记录：趋势图 + 分数表 + 单场详情与报告下载 ----------
    with st.expander("📊 历史面试记录"):
        entries = (
            load_history()
            if current_tenant == "default"
            else load_history(tenant_id=current_tenant)
        )
        if not entries:
            st.caption("还没有记录。完成一场面试后，分数和点评会自动存到这里。")
        else:
            if len(entries) >= 2:
                st.plotly_chart(charts.score_trend(entries), use_container_width=True)
            st.dataframe(
                [
                    {
                        "时间": e.get("time", ""),
                        "岗位": e.get("job", ""),
                        "轮数": e.get("rounds", 0),
                        **{label: e.get(key, "") for key, label in SCORE_DIMENSIONS},
                    }
                    for e in entries
                ],
                hide_index=True,
            )
            pick = st.selectbox(
                "查看某一场的详情",
                range(len(entries)),
                index=len(entries) - 1,
                format_func=lambda i: (
                    f"{entries[i].get('time', '未知时间')}"
                    f"｜{entries[i].get('job', DEFAULT_JOB)}"
                    f"（{entries[i].get('rounds', 0)} 轮）"
                ),
            )
            entry = entries[pick]
            st.plotly_chart(charts.ability_radar(entries, pick), use_container_width=True)
            st.markdown(
                "\n".join(
                    f"- {label}：{entry.get(key, '?')}/10"
                    for key, label in SCORE_DIMENSIONS
                )
            )
            if entry.get("summary"):
                st.write(entry["summary"])
            if entry.get("strength"):
                st.success(f"✅ 最突出的优点：{entry['strength']}")
            if entry.get("improvement"):
                st.warning(f"⚠️ 最需改进的问题：{entry['improvement']}")
            if entry.get("topics"):
                st.caption("本场话题：" + "；".join(entry["topics"]))
            if entry.get("report"):
                rep_name = entry["report"]
                st.caption(f"📄 完整报告：{rep_name}")
                rep_md = _read_report_markdown(rep_name, current_tenant)
                if rep_md:
                    st.download_button(
                        "⬇️ 下载该场复盘报告 (.md)",
                        data=rep_md.encode("utf-8"),
                        file_name=rep_name,
                        mime="text/markdown",
                        key=f"dl_hist_{current_tenant}_{pick}",
                    )

    it = st.session_state.get("interview")
    if it:
        st_data = it.get("state") or {}
        rounds_done = int(st_data.get("round_count") or 0)
        topics_list = st_data.get("topics") or []
        covered_list = st_data.get("covered_topics") or []
        cur_idx = int(st_data.get("current_topic") or 0)
        cur_topic_name = (
            topics_list[cur_idx - 1].split("：", 1)[0]
            if 1 <= cur_idx <= len(topics_list)
            else "开场自我介绍"
        )
        progress_ratio = min(1.0, rounds_done / 20.0) if not it["finished"] else 1.0
        st.progress(
            progress_ratio,
            text=(
                f"面试进度：第 {rounds_done}/20 轮 ｜ "
                f"已覆盖类目：{len(covered_list)}/{len(topics_list) or 8} ｜ "
                f"当前考察：{cur_topic_name}"
            ),
        )

        for role, content in it["log"]:
            with st.chat_message(role):
                st.write(content)

        if it["finished"]:
            st.success("面试结束！复盘报告已生成。")
            latest_entries = (
                load_history()
                if it.get("tenant_id", "default") == "default"
                else load_history(tenant_id=it["tenant_id"])
            )
            if latest_entries and latest_entries[-1].get("report"):
                latest_rep = latest_entries[-1]["report"]
                rep_text = _read_report_markdown(latest_rep, it.get("tenant_id", "default"))
                if rep_text:
                    st.download_button(
                        "⬇️ 下载本场复盘报告 (.md)",
                        data=rep_text.encode("utf-8"),
                        file_name=latest_rep,
                        mime="text/markdown",
                        key="dl_latest_report",
                    )
                    with st.expander("📖 在线展开完整复盘报告"):
                        st.markdown(rep_text)
        else:
            answer = st.chat_input("你的回答…（输入 quit 或点击上方按钮可提前结束并复盘）", key="iv_input")
            if answer:
                with st.chat_message("user"):
                    st.write(answer)
                with st.chat_message("assistant"):
                    with st.spinner("面试官思考中…"):
                        ok = advance(answer)
                if ok:
                    st.rerun()
