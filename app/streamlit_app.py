"""Streamlit frontend for the hybrid KG multi-hop QA system.

Run (from the repository root, backend started separately):
    streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request

import streamlit as st
import streamlit.components.v1 as components

st.set_page_config(page_title="KG 多跳问答系统", page_icon="🧠", layout="wide")


def api_request(base: str, method: str, path: str, params: dict | None = None,
                payload: dict | None = None, timeout: float = 120.0):
    url = base.rstrip("/") + path
    if params:
        url += "?" + urllib.parse.urlencode(params)
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        url, data=data, method=method, headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")
        try:
            detail = json.loads(detail).get("detail", detail)
        except Exception:  # noqa: BLE001
            pass
        raise RuntimeError(f"HTTP {exc.code}: {detail}") from exc
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"无法连接后端 {base}: {exc}") from exc


def render_subgraph(sub: dict) -> None:
    """Draw the KB subgraph with pyvis; fall back to an edge table if pyvis is missing."""
    try:
        from pyvis.network import Network

        net = Network(height="520px", width="100%", directed=True, bgcolor="#ffffff",
                      font_color="#222222")
        net.toggle_physics(True)
        center = sub["entity"]
        for node in sub["nodes"]:
            label = node["label"]
            is_center = label == center
            net.add_node(
                node["id"], label=label,
                color="#ff9f43" if is_center else "#4c8bf5",
                size=22 if is_center else 14,
                shape="dot",
            )
        for edge in sub["edges"]:
            net.add_edge(
                edge["source"], edge["target"], label=edge["relation"],
                arrows="from" if edge.get("reverse") else "to",
                title=edge["text"],
            )
        components.html(net.generate_html(), height=540, scrolling=True)
    except Exception as exc:  # noqa: BLE001
        st.info(f"pyvis 渲染不可用（{exc}），以下为三元组列表。")
    if sub["edges"]:
        with st.expander(f"子图三元组（{len(sub['edges'])} 条）", expanded=False):
            st.dataframe(
                [{"路径文本": e["text"], "关系": e["relation"]} for e in sub["edges"]],
                use_container_width=True,
            )


st.title("🧠 基于混合路径搜索的知识图谱多跳问答")
st.caption("A*/MCTS + 遗传算法 + DeepSeek 语义引导 · 小样本校准 · 对比式检索增强")

with st.sidebar:
    st.header("⚙️ 设置")
    api_base = st.text_input("后端地址", value="http://127.0.0.1:8000")
    hop = st.selectbox("推理跳数（hop）", options=[1, 2, 3], index=1,
                       help="MetaQA 的 1/2/3-hop 问题；跳数应与问题复杂度对应")

    status = None
    try:
        status = api_request(api_base, "GET", "/health", timeout=10)
        st.success(f"后端在线 · 模式：{status['mode']}")
        st.caption(
            f"答案器：{status['answerer']}  \n"
            f"模型：{status['model'] or '—'}  \n"
            f"图谱：{status['n_entities']} 实体 / {status['n_triples']} 三元组  \n"
            f"校准：{'已加载' if status.get('calibration') else '未加载'}"
        )
    except RuntimeError as exc:
        st.error(str(exc))
        st.code("python -m uvicorn app.api:app --host 127.0.0.1 --port 8000", language="bash")

    st.divider()
    st.subheader("📚 示例问题")
    if st.button("加载示例", use_container_width=True):
        try:
            data = api_request(api_base, "GET", "/api/examples", params={"hop": hop, "limit": 8})
            st.session_state["examples"] = data["examples"]
        except RuntimeError as exc:
            st.error(str(exc))
    examples = st.session_state.get("examples") or []
    example_questions = [e["question"] for e in examples]
    picked = st.selectbox("选择示例（可选）", options=["（不使用示例）", *example_questions])
    if picked != "（不使用示例）":
        st.session_state["question_default"] = picked

st.subheader("💬 提问")
question = st.text_input(
    "输入自然语言问题（MetaQA 电影领域）",
    value=st.session_state.get("question_default", ""),
    placeholder="例如：who directed the movies starred by [Alice]?  或  what genres are the movies written by Rita Rudner in?",
)

col_ask, col_clear = st.columns([1, 5])
ask = col_ask.button("开始推理", type="primary", use_container_width=True)
col_clear.button(
    "清空结果", use_container_width=True,
    on_click=lambda: st.session_state.pop("result", None),
)

if ask:
    if not question.strip():
        st.warning("请先输入问题。")
    elif status is None:
        st.error("后端未连接，请先启动 FastAPI 服务。")
    else:
        with st.spinner("混合路径搜索与大模型推理中…"):
            try:
                st.session_state["result"] = api_request(
                    api_base, "POST", "/api/qa", payload={"question": question, "hop": hop}
                )
            except RuntimeError as exc:
                st.error(str(exc))

result = st.session_state.get("result")
if result:
    st.divider()
    st.markdown(f"**问题**：{result['question']}  ")
    st.caption(f"识别到主题实体：{', '.join(result['topic_entities'])} · hop={result['hop']} · 模式={result['mode']}")

    if result["abstain"]:
        st.warning("模型选择拒答（证据不足或置信度过低）。")
    else:
        st.success("答案：" + "；".join(result["answers"]))

    m1, m2, m3, m4 = st.columns(4)
    conf = result.get("confidence")
    m1.metric("最高路径置信度", f"{conf:.3f}" if isinstance(conf, (int, float)) else "—")
    m2.metric("LLM 调用次数", result["n_llm_calls"])
    m3.metric("端到端耗时", f"{result['latency_s']:.2f} s")
    m4.metric("支持证据数", len(result.get("evidence") or []))

    left, right = st.columns([3, 2])
    with left:
        st.subheader("🔎 候选推理路径（Top-k）")
        paths = result.get("paths") or []
        if paths:
            st.dataframe(
                [
                    {"排名": p["rank"], "路径": p["path"], "融合得分": p["score"], "来源": p["source"]}
                    for p in paths
                ],
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("无候选路径。")

        st.subheader("📌 支持证据")
        evidence = result.get("evidence") or []
        if evidence:
            for i, ev in enumerate(evidence, 1):
                st.markdown(f"{i}. `{ev}`")
        else:
            st.info("模型未返回路径级证据（direct_llm 基线或拒答时为空）。")

    with right:
        st.subheader("📈 推理统计")
        trace = result.get("trace") or {}
        stats_rows = []
        for key in ("prior_guide", "rerank_guide", "n_candidates", "n_contrastive_paths",
                    "confidence", "abstain_threshold"):
            if key in trace:
                stats_rows.append({"指标": key, "值": str(trace[key])})
        for comp in ("astar", "mcts", "ga"):
            if comp in trace and isinstance(trace[comp], dict):
                for k, v in trace[comp].items():
                    stats_rows.append({"指标": f"{comp}.{k}", "值": str(v)})
        if stats_rows:
            st.dataframe(stats_rows, use_container_width=True, hide_index=True)
        with st.expander("原始 trace（JSON）"):
            st.json(trace)

    # ---------------- subgraph visualization around topic entity / top path ends
    st.divider()
    st.subheader("🕸️ 知识图谱子图可视化")
    entity_options: list[str] = []
    for t in result["topic_entities"]:
        if t not in entity_options:
            entity_options.append(t)
    for p in result.get("paths") or []:
        end = str(p["path"]).split()[-1]
        if end not in entity_options:
            entity_options.append(end)
    if entity_options:
        c1, c2 = st.columns([2, 1])
        sub_entity = c1.selectbox("中心实体", options=entity_options, index=0)
        sub_hops = c2.selectbox("子图扩展跳数", options=[1, 2, 3], index=0)
        try:
            sub = api_request(
                api_base, "GET", "/api/kg/subgraph",
                params={"entity": sub_entity, "hops": sub_hops, "max_nodes": 40, "max_edges": 100},
                timeout=30,
            )
            st.caption(
                f"中心实体 `{sub['entity']}` 的 {sub['hops']} 跳邻域："
                f"{len(sub['nodes'])} 个节点 / {len(sub['edges'])} 条边"
                "（橙色为中心实体；箭头方向即原三元组方向）"
            )
            render_subgraph(sub)
        except RuntimeError as exc:
            st.error(str(exc))
