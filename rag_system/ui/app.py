from __future__ import annotations

import html
import json
import re
import sys
import uuid
from pathlib import Path

import streamlit as st

if __package__ in (None, ""):
    project_root = Path(__file__).resolve().parents[2]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

from rag_system.config import (
    AVAILABLE_MODELS,
    CACHE_DIR,
    CUSTOM_CSS,
    DEFAULT_ANSWER_MODEL_INDEX,
    DEFAULT_GENERATOR_MODEL_INDEX,
    DEFAULT_JUDGE_MODEL_INDEX,
    MEDICAL_COLLECTION_NAME,
    MEDICAL_JSON_PATH,
    MODEL_INFO,
)
from rag_system.core.resources import configure_page, get_medical_collection, initialize_session_state, load_resources
from rag_system.core.state import AppResources
from rag_system.ui.evaluation_panel import render_evaluation_tab
from rag_system.services.feedback import (
    DISLIKE_REASON_BY_LABEL,
    DISLIKE_REASON_LABELS,
    get_feedback_summary,
    list_feedback,
    save_feedback,
)
from rag_system.services.indexing import clear_index, load_knowledge_base, save_knowledge_base
from rag_system.services.medical_loader import load_medical_chunks
from rag_system.services.rag_pipeline import rag_pipeline_stream
from rag_system.services.emergency import detect_emergency, EMERGENCY_MESSAGE
from rag_system.core.state import KnowledgeBase
import jieba
from rank_bm25 import BM25Okapi


def clean_display_text(text: str) -> str:
    """把 HTML 标签清洗为普通换行，并规范化 Markdown 显示格式。"""
    if not text:
        return ""
    text = re.sub(r"<br\s*/?>\s*", "\n", str(text), flags=re.IGNORECASE)
    text = re.sub(r"<[^>]+>", "", text)
    text = html.unescape(text)

    # 1) 确保 # 标题标记后有空格，否则 Streamlit 不会识别为标题而挤成一段
    text = re.sub(r"(^|\n)(#{1,6})([^ #])", r"\1\2 \3", text, flags=re.MULTILINE)

    # 2) 修复压缩编号列表：中文或标点后的 "1. " 前补换行
    text = re.sub(r"([\u4e00-\u9fa5；;。])\s*(\d+\.\s+)", r"\1\n\2", text)

    # 3) 把开头可能出现的 #/## 大标题降级为 ###，避免首段字过大
    text = re.sub(r"^(#{1,2})\s+", "### ", text)

    text = re.sub(r"\n+", "\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


# ---------------------------------------------------------------------------
# 来源溯源：把答案中的 [来源: 疾病名·字段名] 渲染为可展开的原始疾病卡片
# ---------------------------------------------------------------------------

# 完整标注：支持 [来源: 疾病名·字段] 或 [来源: 疾病名]（后者为按疾病合并后的新格式）
_SOURCE_TAG_RE = re.compile(
    r"\[\s*来源\s*[:：]\s*([^·\[\]\n]+?)\s*(?:·\s*([^\[\]\n]+?))?\s*\]"
)
# 流式过程中尚未闭合的标注前缀（以及任何未闭合的方括号片段），用于暂不显示
_SOURCE_OPEN_RE = re.compile(r"\[[^\[\]]*$")


def _extract_disease_name(parent_text: str) -> str:
    """从父块中解析【疾病名称】，用于把标注映射回原始卡片。"""
    if not parent_text:
        return ""
    match = re.search(r"【疾病名称】\s*(.+)", parent_text)
    return match.group(1).strip() if match else ""


def _build_source_map(parents: list | None) -> dict:
    """构建 {疾病名: 原始卡片全文} 映射。"""
    source_map: dict = {}
    for parent in parents or []:
        name = _extract_disease_name(parent)
        if name and name not in source_map:
            source_map[name] = parent
    return source_map


def _find_source_card(disease: str, source_map: dict) -> str:
    """按疾病名查找卡片：先精确匹配，再退化为包含匹配。"""
    if not disease:
        return ""
    if disease in source_map:
        return source_map[disease]
    for name, card in source_map.items():
        if disease in name or name in disease:
            return card
    return ""


def render_answer_with_sources(text: str, parents: list | None) -> str:
    """把答案中的来源标注抽出到末尾 ### 来源 小节，渲染为点击弹出对话框的徽章。

    蓝色来源徽章统一在回答末尾罗列；点击徽章弹出一个独立对话框显示原始疾病卡片，
    避免 inline 展开撑爆回答区域。注意：必须在 clean_display_text 之后调用。
    """
    if not text:
        return ""
    source_map = _build_source_map(parents)
    if not source_map:
        return text

    # 1) 收集所有标注并按首次出现顺序去重
    tags = _SOURCE_TAG_RE.findall(text)
    if not tags:
        return text
    seen: set = set()
    diseases: list = []
    for disease, _ in tags:
        disease = disease.strip()
        if disease and disease not in seen:
            seen.add(disease)
            diseases.append(disease)
    if not diseases:
        return text

    # 2) 从正文中删除所有来源标注
    body = _SOURCE_TAG_RE.sub("", text)

    # 3) 移除原文可能已有的 ### 来源 小节，避免重复
    body = re.sub(r"\n\s*### 来源\s*\n.*?(?=\n\s*### |$)", "", body, flags=re.DOTALL)
    body = re.sub(r"^### 来源\s*\n.*?(?=\n\s*### |$)", "", body, flags=re.DOTALL)
    body = body.strip()

    # 4) 构建统一的 ### 来源 小节：徽章 + 纯 CSS 弹窗
    #    注意：Streamlit 的 markdown 会剥离 onclick 等内联 JS，因此不能用
    #    <dialog> + showModal()。改用 checkbox + label：隐藏 checkbox 控制弹窗显隐，
    #    label 既可当作蓝色徽章（打开弹窗），也可放在弹窗 header 里当 × 关闭按钮。
    badges: list = []
    for idx, disease in enumerate(diseases):
        card = _find_source_card(disease, source_map)
        if card:
            cid = f"src-chk-{idx}-{abs(hash(disease)) % 1000000}"
            badges.append(
                f'<input type="checkbox" id="{cid}" class="src-toggle">'
                f'<label for="{cid}" class="src-badge" title="点击查看原始卡片">'
                f"{html.escape(disease)}</label>"
                f'<div class="src-modal">'
                f'<label class="src-modal-backdrop" for="{cid}"></label>'
                f'<div class="src-modal-box"><div class="src-modal-panel">'
                f'<div class="src-modal-header">'
                f'<span class="src-modal-title">来源：{html.escape(disease)}</span>'
                f'<label for="{cid}" class="src-modal-close-x">×</label>'
                f"</div>"
                f'<div class="src-modal-body">{html.escape(card)}</div>'
                f"</div></div></div>"
            )
        else:
            badges.append(
                f'<span class="src-ref src-ref--miss">{html.escape(disease)}</span>'
            )

    source_section = (
        '\n\n### 来源\n<div class="src-section">' + "".join(badges) + "</div>\n"
    )

    # 5) 将 ### 来源 小节放在免责声明之前
    disclaimer_start = "以上内容基于医学知识库整理"
    insert_pos = body.find(disclaimer_start)
    if insert_pos != -1:
        text_with_section = body[:insert_pos] + source_section + body[insert_pos:]
    else:
        text_with_section = body + source_section

    return text_with_section


def mask_incomplete_sources(text: str) -> str:
    """流式显示时移除来源标注，避免用户看到原始 [来源: ...] 文本。"""
    if not text:
        return ""
    text = _SOURCE_TAG_RE.sub("", text)
    match = _SOURCE_OPEN_RE.search(text)
    return text[: match.start()] if match else text


def render_thinking_panel(reasoning: str, *, streaming: bool = False) -> str:
    """把模型思维链渲染成可折叠的「思考过程」面板（details/summary 纯 CSS，无需 JS）。

    streaming=True 时默认展开并提示「正在思考」，内容边生成边刷新；
    生成结束后收起为一行标题（点击可再次展开）。
    """
    if not reasoning or not reasoning.strip():
        return ""
    chars = len(reasoning)
    if streaming:
        label = f"正在思考…（{chars:,} 字）"
    else:
        label = f"模型思考过程 · {chars:,} 字"
    open_attr = " open" if streaming else ""
    return (
        f'<details class="think-panel"{open_attr}>'
        f"<summary>{label}</summary>"
        f'<div class="think-panel-body">{html.escape(reasoning)}</div>'
        f"</details>"
    )


def _active_collection():
    return get_medical_collection()


def _build_bm25_cache(chunks):
    child_texts = [item["child"] for item in chunks]
    tokenized_corpus = [list(jieba.cut(text)) for text in child_texts]
    bm25_engine = BM25Okapi(tokenized_corpus)
    return KnowledgeBase(chunks_data=chunks, child_texts=child_texts, bm25_engine=bm25_engine)


def _set_medical_kb_state(kb: KnowledgeBase, chunks: list) -> None:
    """统一设置医疗知识库会话状态并触发页面刷新。"""
    st.session_state["knowledge_base"] = kb
    st.session_state["chunks"] = chunks
    st.session_state["kb_mode"] = "medical"
    st.session_state.setdefault("messages", [])
    st.session_state.pop("test_cases", None)
    st.rerun()


def load_medical_knowledge_base(resources: AppResources, *, auto: bool = False) -> bool:
    """
    加载医疗知识库到会话状态。
    若索引已完整构建则直接读取缓存；否则执行一次增量构建批次。
    返回 True 表示已成功加载并可进入问答界面。
    """
    medical_collection = get_medical_collection()

    try:
        chunks = load_medical_chunks(MEDICAL_JSON_PATH)
    except Exception as exc:
        st.error(f"医疗数据加载失败：{exc}")
        return False

    if not chunks:
        st.warning("未能从医疗数据中提取到有效分块。")
        return False

    current_count = medical_collection.count()

    # Fully built: load from cache/collection directly
    if current_count == len(chunks):
        cached_kb = load_knowledge_base(MEDICAL_COLLECTION_NAME, CACHE_DIR)
        if cached_kb:
            if not auto:
                st.success(f"医疗知识库已就绪（共 {len(chunks)} 子块）")
            _set_medical_kb_state(cached_kb, cached_kb.chunks_data)
            return True

        kb = _build_bm25_cache(chunks)
        save_knowledge_base(kb, MEDICAL_COLLECTION_NAME, CACHE_DIR)
        if not auto:
            st.success(f"医疗知识库已就绪（共 {len(chunks)} 子块）")
        _set_medical_kb_state(kb, chunks)
        return True

    # Incremental build: add one batch to avoid process kills in constrained envs
    batch_size = 3000
    next_index = current_count
    end_index = min(next_index + batch_size, len(chunks))

    with st.spinner(f"正在增量构建索引 {current_count} → {end_index} / {len(chunks)} ..."):
        batch = chunks[next_index:end_index]
        child_texts = [item["child"] for item in batch]
        metadatas = [{"parent": item["parent"]} for item in batch]
        ids = [f"id_{index}" for index in range(next_index, end_index)]
        embeddings = resources.embed_model.encode(
            child_texts, batch_size=32, show_progress_bar=False
        ).tolist()
        medical_collection.add(
            documents=child_texts,
            embeddings=embeddings,
            metadatas=metadatas,
            ids=ids,
        )

    if end_index == len(chunks):
        kb = _build_bm25_cache(chunks)
        save_knowledge_base(kb, MEDICAL_COLLECTION_NAME, CACHE_DIR)
        st.success(f"医疗知识库构建完成（共 {len(chunks)} 子块）")
        _set_medical_kb_state(kb, chunks)
        return True

    # Still building
    st.info(f"已构建 {end_index}/{len(chunks)} 子块，继续自动构建中...")
    partial_chunks = chunks[:end_index]
    kb = _build_bm25_cache(partial_chunks)
    _set_medical_kb_state(kb, partial_chunks)
    return True


def auto_load_medical_knowledge_base(resources: AppResources) -> None:
    """页面启动时自动尝试加载医疗知识库；若已加载则跳过。"""
    if st.session_state.get("kb_mode") == "medical" and st.session_state.get("knowledge_base"):
        return

    with st.spinner("正在自动加载医疗知识库，请稍候..."):
        load_medical_knowledge_base(resources, auto=True)


def _model_icon_html(info: dict) -> str:
    """渲染灰色感叹号 + 悬停气泡（简介与输入输出价格）。"""
    return (
        '<span class="model-tip">ⓘ'
        '<span class="model-tip-box">'
        f'<b>{info["id"]}</b>（{info.get("name", "")}）· {info.get("modality", "")}<br>'
        f'{info.get("desc", "")}<br>'
        f'上下文：{info.get("context", "—")}<br>'
        f'输入：{info.get("input_price", "—")} 元 / 百万 tokens<br>'
        f'输出：{info.get("output_price", "—")} 元 / 百万 tokens'
        "</span></span>"
    )


def _render_model_select(label: str, default_index: int, key: str) -> str:
    """带右侧灰色感叹号（悬停弹简介/价格）的模型下拉。"""
    st.markdown(f"**{label}**")
    c1, c2 = st.columns([6, 1])
    with c1:
        sel = st.selectbox("", AVAILABLE_MODELS, index=default_index,
                           label_visibility="collapsed", key=key)
    with c2:
        st.markdown(_model_icon_html(MODEL_INFO[sel]), unsafe_allow_html=True)
    return sel


def render_sidebar(resources: AppResources):
    with st.sidebar:
        st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
        st.header("系统模型配置")
        st.markdown("请选择相应模型；每个下拉**右侧灰色 ⓘ** 悬停可查看简介与价格。")

        selected_rag_model = _render_model_select("答题模型 (被测对象)", DEFAULT_ANSWER_MODEL_INDEX, "rag_model")
        selected_gen_model = _render_model_select("出题模型 (标准生成)", DEFAULT_GENERATOR_MODEL_INDEX, "gen_model")
        selected_judge_model = _render_model_select("裁判模型 (智能评分)", DEFAULT_JUDGE_MODEL_INDEX, "judge_model")

        st.markdown("---")
        st.header("医疗知识库")

        kb_mode = st.session_state.get("kb_mode")
        if kb_mode == "medical":
            chunks = st.session_state.get("chunks", [])
            st.success(
                f"当前模式：医疗知识库\n"
                f"疾病子块总数：{len(chunks)}"
            )
            if st.button("重新构建医疗知识库", use_container_width=True):
                clear_index(get_medical_collection())
                st.session_state["knowledge_base"] = None
                st.session_state["kb_mode"] = None
                st.session_state["chunks"] = []
                st.rerun()
        else:
            st.info("医疗知识库尚未加载")
            if st.button("一键加载 medical.json", use_container_width=True):
                load_medical_knowledge_base(resources)

        st.markdown("---")
        _render_feedback_sidebar_summary()

    return selected_rag_model, selected_gen_model, selected_judge_model


def _render_feedback_sidebar_summary() -> None:
    """在侧边栏底部折叠展示已收集的显式反馈汇总，便于查看归因分布。"""
    try:
        summary = get_feedback_summary()
    except Exception:
        return
    with st.expander(f"用户反馈统计（共 {summary['total']} 条）", expanded=False):
        c1, c2 = st.columns(2)
        c1.metric("👍 有帮助", summary["up"])
        c2.metric("👎 待改进", summary["down"])
        if summary["down"] > 0:
            st.caption("点踩归因分布：")
            for label, count in summary["reason_counts"].items():
                if count > 0:
                    hint = DISLIKE_REASON_BY_LABEL[label]["pipeline_hint"]
                    st.caption(f"- {label}：**{count}**（{hint}）")
        if summary["total"] > 0:
            records = list_feedback(limit=500)
            st.download_button(
                "导出反馈日志 (JSON)",
                data=json.dumps(records, ensure_ascii=False, indent=2),
                file_name="rag_user_feedback.json",
                mime="application/json",
                use_container_width=True,
                key="download_feedback_logs",
            )
        else:
            st.caption("暂无反馈记录；可在每条回答底部点击 👍 / 👎 提交。")


def _extract_cited_diseases(text: str, parents: list | None) -> list[str]:
    """提取回答中引用的疾病名，用于反馈日志留痕。"""
    tags = _SOURCE_TAG_RE.findall(text or "")
    seen: set[str] = set()
    diseases: list[str] = []
    for disease, _ in tags:
        name = disease.strip()
        if name and name not in seen:
            seen.add(name)
            diseases.append(name)
    if diseases:
        return diseases
    return [name for name in (_extract_disease_name(p) for p in (parents or [])) if name]


def _render_message_feedback(
    message: dict,
    msg_index: int,
    user_query: str,
    selected_rag_model: str,
) -> None:
    """在每条助手回答底部渲染 👍 / 👎 反馈；点踩后展开单选归因标签与选填补充框。"""
    turn_id = message.setdefault("turn_id", f"msg-{msg_index}-{uuid.uuid4().hex[:8]}")
    session_id = st.session_state.setdefault("session_id", uuid.uuid4().hex[:12])
    rag_model = message.get("rag_model") or selected_rag_model
    cited_diseases = _extract_cited_diseases(message.get("content", ""), message.get("sources"))

    prev_saved: dict = message.get("feedback") or {}

    if hasattr(st, "feedback"):
        thumb_val = st.feedback("thumbs", key=f"fb_thumb_{turn_id}")
        rating = "up" if thumb_val == 1 else ("down" if thumb_val == 0 else None)
    else:
        choice = st.radio(
            "这条回答有帮助吗？",
            options=["👍", "👎"],
            index=None,
            horizontal=True,
            key=f"fb_thumb_fallback_{turn_id}",
            label_visibility="collapsed",
        )
        rating = "up" if choice == "👍" else ("down" if choice == "👎" else None)

    reason_label = None
    comment = ""
    submitted_comment = False

    if rating == "down":
        if hasattr(st, "pills"):
            reason_label = st.pills(
                "点踩原因（单选，帮助定位改进环节）",
                options=DISLIKE_REASON_LABELS,
                selection_mode="single",
                key=f"fb_reason_{turn_id}",
                label_visibility="collapsed",
            )
        else:
            reason_label = st.radio(
                "点踩原因（单选）",
                options=DISLIKE_REASON_LABELS,
                index=None,
                horizontal=True,
                key=f"fb_reason_{turn_id}",
                label_visibility="collapsed",
            )

        col_input, col_btn = st.columns([5, 1])
        with col_input:
            comment = st.text_input(
                "补充说明（选填）",
                placeholder="可选一句话补充，例如：没找到某个病、漏了某项检查或等待过久…",
                key=f"fb_comment_{turn_id}",
                label_visibility="collapsed",
            )
        with col_btn:
            submitted_comment = st.button(
                "提交",
                key=f"fb_submit_{turn_id}",
                use_container_width=True,
            )

    current_state = {
        "rating": rating,
        "reason_label": reason_label if rating == "down" else None,
        "comment": comment.strip() if rating == "down" else "",
    }
    state_changed = (
        current_state["rating"] != prev_saved.get("rating")
        or current_state["reason_label"] != prev_saved.get("reason_label")
        or (
            rating == "down"
            and current_state["comment"] != prev_saved.get("comment", "")
            and (submitted_comment or bool(current_state["comment"]))
        )
    )

    if state_changed and (rating is not None or prev_saved.get("rating") is not None):
        try:
            save_feedback(
                turn_id=turn_id,
                session_id=session_id,
                rating=rating,
                rag_model=rag_model,
                user_query=message.get("query") or user_query,
                assistant_answer=message.get("content", ""),
                cited_diseases=cited_diseases,
                reason_label=current_state["reason_label"],
                comment=current_state["comment"],
            )
            message["feedback"] = current_state
        except Exception:
            pass

    saved = message.get("feedback") or {}
    if rating == "up":
        st.caption("已记录 👍，感谢反馈。")
    elif rating == "down":
        if reason_label:
            hint = DISLIKE_REASON_BY_LABEL[reason_label]["pipeline_hint"]
            suffix = " · 已保存补充说明" if saved.get("comment") else ""
            st.caption(f"已记录 👎 · {reason_label}（定位方向：{hint}）{suffix}")
        elif saved.get("comment"):
            st.caption("已记录 👎 · 已保存补充说明，感谢反馈。")
        else:
            st.caption("已记录 👎，可点选上方标签或补充一句话帮助我们改进（非必填）。")


def _extract_clarification_questions(text: str, source_parents: list | None) -> list[str]:
    """判断本轮回复是否为模型发起的主动澄清追问（1~2 个以问号结尾的问题且未进入检索）。"""
    if source_parents or not text:
        return []
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not 1 <= len(lines) <= 2:
        return []
    if all(line.endswith(("？", "?")) for line in lines):
        return lines
    return []


def _render_clarification_dialog(pending: dict) -> None:
    """主动弹出澄清追问对话框，引导用户逐项补充关键信息后自动继续检索。"""
    questions: list[str] = pending.get("questions") or []
    if not questions:
        return
    turn_id = pending.get("turn_id", "clarify")
    original_query = pending.get("original_query", "")

    @st.dialog("需要补充一点信息，帮您更准确检索")
    def _clarify_modal() -> None:
        if original_query:
            st.caption(f"您的提问：{original_query}")
        st.markdown("为了更准确地匹配医学知识库内容，请补充以下关键信息（可只填了解的部分）：")

        answers: list[tuple[str, str]] = []
        for idx, question in enumerate(questions):
            ans = st.text_input(
                question,
                placeholder="请输入您的情况，不清楚可留空…",
                key=f"clarify_ans_{turn_id}_{idx}",
            )
            answers.append((question, ans.strip()))

        col_submit, col_skip = st.columns([3, 2])
        with col_submit:
            submit_clicked = st.button(
                "提交补充并继续检索",
                type="primary",
                use_container_width=True,
                key=f"clarify_submit_{turn_id}",
            )
        with col_skip:
            skip_clicked = st.button(
                "不清楚，直接检索",
                use_container_width=True,
                key=f"clarify_skip_{turn_id}",
            )

        if submit_clicked:
            filled = [f"{q} {a}" for q, a in answers if a]
            if not filled:
                st.warning("请至少填写一项补充信息，或点击右侧「不清楚，直接检索」。")
                return
            reply_text = "；".join(filled)
            st.session_state["pending_clarification"] = None
            st.session_state.setdefault("messages", []).append(
                {"role": "user", "content": clean_display_text(reply_text)}
            )
            st.rerun()

        if skip_clicked:
            st.session_state["pending_clarification"] = None
            st.session_state.setdefault("messages", []).append(
                {"role": "user", "content": "暂时不清楚更多细节，请结合我刚才的问题直接按已知信息检索。"}
            )
            st.rerun()

    _clarify_modal()


def render_chat_tab(resources: AppResources, selected_rag_model: str) -> None:
    st.subheader("医疗知识问答")
    st.caption(f"当前使用的生成模型：{selected_rag_model}")

    messages = st.session_state.setdefault("messages", [])

    # 1) 先渲染全部历史消息
    last_user_query = ""
    for idx, message in enumerate(messages):
        if message["role"] == "user":
            last_user_query = message.get("content", "")
        with st.chat_message(message["role"]):
            content = clean_display_text(message["content"])
            sources = message.get("sources") if message["role"] == "assistant" else None
            if message["role"] == "assistant":
                # 思维链面板置于答案正文之前，与生成时的位置保持一致
                thinking_html = render_thinking_panel(message.get("reasoning", ""))
                if thinking_html:
                    st.markdown(thinking_html, unsafe_allow_html=True)
            if message.get("is_emergency"):
                st.error(message["content"], icon="🚨")
                st.markdown("[📞 拨打 120（中国大陆）](tel:120)")
            elif sources:
                st.markdown(
                    render_answer_with_sources(content, sources), unsafe_allow_html=True
                )
            else:
                st.markdown(content)
            if message["role"] == "assistant":
                if message.get("is_clarification") and idx == len(messages) - 1:
                    if st.button(
                        "打开追问补充弹窗",
                        key=f"reopen_clarify_{message.get('turn_id', idx)}",
                    ):
                        st.session_state["pending_clarification"] = {
                            "turn_id": message.get("turn_id", f"clarify-{idx}"),
                            "original_query": message.get("query") or last_user_query,
                            "questions": message.get("clarification_questions")
                            or _extract_clarification_questions(content, None),
                        }
                        st.rerun()
                _render_message_feedback(message, idx, last_user_query, selected_rag_model)

    # 2) 若最后一条是用户提问，则生成助手回复（生成完毕后会 rerun，使输入框回到最下方）
    if messages and messages[-1]["role"] == "user":
        _generate_assistant_response(resources, selected_rag_model, messages)
        return

    # 3) 若上一轮触发了主动追问，自动弹出补充信息对话框
    pending_clarification = st.session_state.get("pending_clarification")
    if pending_clarification and hasattr(st, "dialog"):
        _render_clarification_dialog(pending_clarification)

    # 4) 输入框始终放在所有消息之后，即页面底部
    prompt = st.chat_input("请输入您关于文档的问题")
    if prompt:
        st.session_state["pending_clarification"] = None
        messages.append({"role": "user", "content": clean_display_text(prompt)})
        st.rerun()


def _generate_assistant_response(
    resources: AppResources, selected_rag_model: str, messages: list
) -> None:
    """为最后一条用户消息生成流式回复，并追加到会话历史中。"""
    if detect_emergency(messages[-1]["content"]):
        st.session_state["pending_clarification"] = None
        messages.append({
            "turn_id": uuid.uuid4().hex[:12],
            "role": "assistant",
            "query": messages[-1]["content"],
            "content": EMERGENCY_MESSAGE,
            "is_emergency": True,
            "sources": [],
            "feedback": {},
        })
        st.rerun()
        return
    with st.chat_message("assistant"):
        history_for_rag = messages[:-1]
        with st.spinner("正在处理你的问题..."):
            stream_generator, _, source_parents = rag_pipeline_stream(
                messages[-1]["content"],
                resources=resources,
                knowledge_base=st.session_state["knowledge_base"],
                collection=_active_collection(),
                history=history_for_rag,
                answer_model=selected_rag_model,
                clarify=True,
            )

            # 思考面板与回答正文各占一个占位符：
            # 思考阶段实时刷新面板内容，进入回答阶段后正文在下方流式追加。
            # 流式阶段：对累计全文统一清洗后显示（避免逐块 strip 丢空格），
            # 并隐藏来源标注，待生成结束后统一渲染为可展开卡片。
            thinking_placeholder = st.empty()
            placeholder = st.empty()
            reasoning_parts: list = []
            raw_parts: list = []
            for kind, text in stream_generator:
                if kind == "reasoning":
                    reasoning_parts.append(text)
                    thinking_placeholder.markdown(
                        render_thinking_panel("".join(reasoning_parts), streaming=True),
                        unsafe_allow_html=True,
                    )
                else:
                    raw_parts.append(text)
                    placeholder.markdown(
                        mask_incomplete_sources(clean_display_text("".join(raw_parts)))
                    )

            full_response = clean_display_text("".join(raw_parts))
            reasoning_text = "".join(reasoning_parts).strip()

        # 生成结束：思考面板收起为一行标题（点击可再次展开）
        if reasoning_text:
            thinking_placeholder.markdown(
                render_thinking_panel(reasoning_text), unsafe_allow_html=True
            )
        else:
            thinking_placeholder.empty()

        # 生成结束：把 [来源: 疾病名·字段] 渲染成可点击展开的原始卡片
        placeholder.markdown(
            render_answer_with_sources(full_response, source_parents),
            unsafe_allow_html=bool(source_parents),
        )

    turn_id = uuid.uuid4().hex[:12]
    clarification_questions = _extract_clarification_questions(full_response, source_parents)
    messages.append(
        {
            "turn_id": turn_id,
            "role": "assistant",
            "query": messages[-1]["content"],
            "rag_model": selected_rag_model,
            "content": full_response,
            "sources": source_parents,
            "reasoning": reasoning_text,
            "feedback": {},
            "is_clarification": bool(clarification_questions),
            "clarification_questions": clarification_questions,
        }
    )
    if clarification_questions:
        st.session_state["pending_clarification"] = {
            "turn_id": turn_id,
            "original_query": messages[-2]["content"],
            "questions": clarification_questions,
        }
    else:
        st.session_state["pending_clarification"] = None
    st.rerun()


def main() -> None:
    configure_page()
    st.warning("如遇紧急情况，请立即联系当地急救服务；中国大陆可拨打 120。请勿等待系统回复。", icon="🚨")

    try:
        resources = load_resources()
    except RuntimeError as exc:
        st.error(f"系统配置错误：{exc}")
        st.stop()

    initialize_session_state()

    # 页面启动即自动加载医疗知识库（若已构建则秒级完成）
    auto_load_medical_knowledge_base(resources)

    st.title("基于通义千问的医疗 RAG 检索增强生成系统")
    st.markdown("---")

    selected_rag_model, selected_gen_model, selected_judge_model = render_sidebar(resources)

    kb = st.session_state.get("knowledge_base")
    kb_mode = st.session_state.get("kb_mode")
    if kb and kb_mode:
        tab1, tab2 = st.tabs(["交互式文档问答", "系统多维准确度测评"])
        with tab1:
            render_chat_tab(resources, selected_rag_model)
        with tab2:
            render_evaluation_tab(
                resources,
                selected_rag_model,
                selected_gen_model,
                selected_judge_model,
            )
    else:
        st.info("医疗知识库正在初始化，请稍候；若长时间无响应，请检查左侧“一键加载 medical.json”按钮。")


if __name__ == "__main__":
    main()
