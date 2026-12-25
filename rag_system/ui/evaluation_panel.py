from __future__ import annotations

import concurrent.futures
from datetime import datetime, timezone
import hashlib
import json

import streamlit as st

from rag_system.config import EMBEDDING_MODEL_NAME, RERANK_MODEL_NAME, RETRIEVAL_TOP_K, RERANK_TOP_N, RERANK_SCORE_THRESHOLD
from rag_system.core.state import AppResources
from rag_system.services.evaluation import (generate_evaluation_dataset, process_single_evaluation,
                                            LLM_METRICS, summarize_results)
from rag_system.services.evaluation_dataset import load_local_questions


def _medical_collection():
    # Keep the evaluation panel importable without loading torch/model packages.
    from rag_system.core.resources import get_medical_collection
    return get_medical_collection()


def _generated_cases(resources: AppResources, gen_model: str) -> list[dict]:
    st.session_state.setdefault("test_cases", [])
    st.session_state.setdefault("generated_queries", [])
    left, right = st.columns(2)
    with left:
        count = st.number_input("新增题目数量", min_value=1, max_value=50, value=5, key="generated_case_count")
        generate = st.button("生成评测题目", width="stretch", key="generate_evaluation_cases")
    with right:
        st.caption("每次生成的题目可能不同；请在比较结果时记录题目内容。")
        if st.button("清空生成题集", width="stretch", key="clear_generated_cases"):
            st.session_state["test_cases"] = []
            st.session_state["generated_queries"] = []
            st.rerun()
    if generate:
        with st.spinner(f"正在调用 {gen_model} 生成题目..."):
            cases = generate_evaluation_dataset(
                st.session_state["chunks"], resources, count, gen_model,
                avoid=st.session_state["generated_queries"],
            )
        seen = set(st.session_state["generated_queries"])
        added = 0
        for case in cases:
            if not isinstance(case, dict) or not all(isinstance(case.get(k), str) and case[k].strip() for k in ("query", "ground_truth")):
                continue
            if case["query"] in seen:
                continue
            case = {**case, "id": f"GEN{len(st.session_state['test_cases'])+1:03d}"}
            st.session_state["test_cases"].append(case)
            st.session_state["generated_queries"].append(case["query"])
            seen.add(case["query"])
            added += 1
        if added:
            st.success(f"新增 {added} 题，当前共 {len(st.session_state['test_cases'])} 题。")
        else:
            st.warning("未获得有效的新题目，请重试。")
    return [{**case, "id": case.get("id", f"GEN{i+1:03d}")} for i, case in enumerate(st.session_state["test_cases"])]


def _render_saved_report(report: dict, metadata: dict) -> None:
    saved = report["dataset"]
    current = all(saved.get(key) == metadata.get(key) for key in ("benchmark_id", "version", "dataset_sha256"))
    if not metadata or not current:
        st.warning("下面保留的是旧题集或其他题目来源的历史结果，不代表当前题集的评测结果。请重新执行评测。")
        with st.expander(f"历史结果：{saved['benchmark_id']} · {saved.get('version') or '会话生成'}"):
            _render_report(report)
    else:
        _render_report(report)


def _render_report(report: dict) -> None:
    mode = report["scoring_mode"]
    labels = LLM_METRICS
    summary = report["summary"]
    st.markdown("#### 上次运行结果")
    st.caption(f"题集：{report['dataset']['benchmark_id']} · 版本：{report['dataset'].get('version') or '会话生成'} · 评分：{report['scorer_version']}")
    st.caption(f"答题模型：{report['rag_model']} · 题目：{', '.join(report['case_ids'][:3])}{' …' if len(report['case_ids'])>3 else ''} · 共 {summary['total']} 题 · 成功 {summary['success']} · 失败 {summary['failed']}")
    if summary["failed"]:
        st.warning("失败题单独计数，不按零分混入内容质量均分；请同时关注成功率。")
    for column, (key, label) in zip(st.columns(4), labels.items()):
        score = summary["scores"][key]
        column.metric(label, f"{score:.1f}%" if score is not None else "—")
    rows = []
    for result in report["results"]:
        rows.append({
            "题号": result.get("case_id"), "问题": result["query"], "状态": result["status"],
            **{label: result.get("eval_result", {}).get(key, {}).get("score") for key, label in labels.items()},
            "耗时（秒）": result.get("elapsed_seconds"), "错误": result.get("error"),
        })
    st.dataframe(rows, width="stretch", hide_index=True)
    st.download_button(
        "下载本次逐题评测报告", json.dumps(report, ensure_ascii=False, indent=2),
        file_name=f"evaluation_{mode}_{report['created_at'].replace(':','-')}.json", mime="application/json",
        key=f"download_report_{mode}",
    )
    for result in report["results"]:
        with st.expander(f"{result.get('case_id')}: {result['query']}"):
            st.markdown("**标准答案**")
            st.write(result["ground_truth"])
            st.markdown("**模型回答**")
            st.write(result.get("rag_ans", ""))
            if result.get("error"):
                st.error(result["error"])
            for key, label in labels.items():
                item = result.get("eval_result", {}).get(key, {})
                if item:
                    st.write(f"{label}：{item.get('score')}；{item.get('reason', '')}")
            st.markdown("**实际检索上下文**")
            st.text(result.get("retrieved_context", ""))


def render_evaluation_tab(
    resources: AppResources, selected_rag_model: str, selected_gen_model: str, selected_judge_model: str,
) -> None:
    st.subheader("RAG 系统评测")
    mode = "llm"
    st.info(f"由 {selected_judge_model} 对忠实性、回答相关性和检索质量进行模型评分；结果属于自定义 LLM 裁判评测。")
    source = st.radio("题目来源", ["本地 100 题", "模型生成题目"], horizontal=True, key="llm_case_source")
    if source == "本地 100 题":
        try:
            cases, metadata = load_local_questions()
            st.success(f"已加载本地题集：{metadata['benchmark_id']} · {metadata['version']} · {len(cases)} 题")
        except (OSError, ValueError, TypeError, KeyError) as exc:
            cases, metadata = [], {}
            st.warning(f"无法加载本地题集：{exc}。请检查 evaluation_data 下的题集文件和配置，或选择模型生成题目。")
    else:
        cases = _generated_cases(resources, selected_gen_model)
        metadata = {
            "benchmark_id": "session-generated", "version": None,
            "dataset_sha256": hashlib.sha256(
                json.dumps(cases, ensure_ascii=False, sort_keys=True).encode()
            ).hexdigest(),
        }
    report_key = f"evaluation_report_{mode}"
    if not cases:
        st.info("当前没有可用的评测题目。")
        if report_key in st.session_state:
            _render_saved_report(st.session_state[report_key], metadata)
        return
    with st.expander(f"查看问答题集（共 {len(cases)} 题）"):
        st.dataframe([{"题号": c["id"], "选题分组": c.get("selection_group"), "疾病": c.get("disease"), "维度": c.get("dimension"),
                       "问题": c["query"], "标准答案": c["ground_truth"]} for c in cases], width="stretch", hide_index=True)
    case_range = st.slider("本轮题号范围", 1, len(cases), (1, len(cases)), key=f"case_range_{mode}_{metadata.get('benchmark_id')}") if len(cases)>1 else (1,1)
    workers = st.number_input("并发题数", 1, 5, 1, key="evaluation_workers", help="CPU 重排建议从 1 开始。")
    selected = cases[case_range[0]-1:case_range[1]]
    if st.button(f"执行{len(selected)}题评测", type="primary", width="stretch", key=f"run_evaluation_{mode}"):
        collection = _medical_collection()
        knowledge_base = st.session_state["knowledge_base"]
        results = [None]*len(selected)
        progress = st.progress(0)
        status = st.empty()
        status.text(f"评测进度：0 / {len(selected)}")
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
            pending = {executor.submit(process_single_evaluation, case, selected_rag_model, selected_judge_model,
                                       resources, knowledge_base, collection): i for i, case in enumerate(selected)}
            for completed, future in enumerate(concurrent.futures.as_completed(pending), 1):
                index = pending[future]
                case = selected[index]
                try:
                    results[index] = future.result()
                except Exception as exc:
                    results[index] = {
                        "case_id": case["id"], "query": case["query"], "ground_truth": case["ground_truth"],
                        "rag_ans": "", "eval_result": {}, "status": "rag_failed", "error": str(exc),
                        "scoring_mode": mode,
                    }
                progress.progress(completed/len(selected))
                status.text(f"评测进度：{completed} / {len(selected)}")
        # Persist results across Streamlit reruns and mode changes.
        st.session_state[report_key] = {
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "scoring_mode": mode, "scorer_version": "llm-judge-v1",
            "rag_model": selected_rag_model, "judge_model": selected_judge_model if mode == "llm" else None,
            "dataset": {**metadata, "selected_cases_sha256": hashlib.sha256(json.dumps(selected, ensure_ascii=False, sort_keys=True).encode()).hexdigest()},
            "case_ids": [c["id"] for c in selected],
            "retrieval_config": {"embedding_model": EMBEDDING_MODEL_NAME, "reranker_model": RERANK_MODEL_NAME,
                                 "top_k": RETRIEVAL_TOP_K, "top_n": RERANK_TOP_N, "score_threshold": RERANK_SCORE_THRESHOLD},
            "summary": summarize_results(results), "results": results,
        }
    if report_key in st.session_state:
        _render_saved_report(st.session_state[report_key], metadata)
