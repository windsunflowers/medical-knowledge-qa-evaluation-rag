"""Explicit user feedback persistence for medical RAG answers."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sqlite3
from typing import Dict, List, Optional

from rag_system.config import CACHE_DIR

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_FEEDBACK_DB_PATH = PROJECT_ROOT / CACHE_DIR / "feedback.db"

# 点踩快捷归因标签（单选）：展示文案 -> (内部归因码, 对应链路说明)
DISLIKE_REASONS: List[Dict[str, str]] = [
    {
        "label": "找不到这个病 / 资料缺失",
        "code": "coverage_or_recall",
        "pipeline_hint": "知识库覆盖或召回失败",
    },
    {
        "label": "答非所问 / 没答到我想问的",
        "code": "rewrite_or_rerank",
        "pipeline_hint": "查询改写、维度匹配或重排偏差",
    },
    {
        "label": "内容疑似有误 / 看不懂",
        "code": "accuracy_or_format",
        "pipeline_hint": "数据过时、幻觉或排版问题",
    },
    {
        "label": "响应太慢",
        "code": "latency",
        "pipeline_hint": "当前 CPU 重排 + 双重生成的延迟瓶颈",
    },
]

DISLIKE_REASON_LABELS: List[str] = [item["label"] for item in DISLIKE_REASONS]
DISLIKE_REASON_BY_LABEL: Dict[str, Dict[str, str]] = {
    item["label"]: item for item in DISLIKE_REASONS
}

_PHONE_RE = re.compile(r"(?<!\d)(1[3-9]\d)\d{4}(\d{4})(?!\d)")
_ID_CARD_RE = re.compile(r"(?<!\d)(\d{4})\d{10,12}(\d{2}[\dxX])(?!\d)")


def sanitize_text(text: str) -> str:
    """对落库文本中的常见个人敏感号段做基础脱敏。"""
    if not text:
        return ""
    cleaned = _PHONE_RE.sub(r"\1****\2", str(text))
    cleaned = _ID_CARD_RE.sub(r"\1**********\2", cleaned)
    return cleaned


def _connect(db_path: str | Path = DEFAULT_FEEDBACK_DB_PATH) -> sqlite3.Connection:
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=5.0)
    conn.row_factory = sqlite3.Row
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS answer_feedback (
            turn_id TEXT PRIMARY KEY,
            session_id TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            rag_model TEXT,
            user_query TEXT,
            assistant_answer TEXT,
            cited_diseases TEXT,
            rating TEXT NOT NULL,
            reason_label TEXT,
            reason_code TEXT,
            comment TEXT
        )
        """
    )
    return conn


def save_feedback(
    *,
    turn_id: str,
    session_id: str,
    rating: Optional[str],
    rag_model: str = "",
    user_query: str = "",
    assistant_answer: str = "",
    cited_diseases: Optional[List[str]] = None,
    reason_label: Optional[str] = None,
    comment: str = "",
    db_path: str | Path = DEFAULT_FEEDBACK_DB_PATH,
) -> Dict[str, Optional[str]]:
    """按 turn_id 幂等写入/更新单条回答的显式反馈。

    rating 取值：'up' | 'down' | None（取消选择时记为 'cleared'）。
    """
    if not turn_id:
        raise ValueError("turn_id 不能为空")
    normalized_rating = rating if rating in {"up", "down"} else "cleared"
    if normalized_rating != "down":
        reason_label = None
        comment = ""

    reason_info = DISLIKE_REASON_BY_LABEL.get(reason_label or "")
    reason_code = reason_info["code"] if reason_info else None
    clean_reason_label = reason_info["label"] if reason_info else None
    clean_comment = sanitize_text(comment.strip()) if comment else ""
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    diseases_json = json.dumps(list(cited_diseases or []), ensure_ascii=False)

    with _connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO answer_feedback (
                turn_id, session_id, created_at, updated_at,
                rag_model, user_query, assistant_answer, cited_diseases,
                rating, reason_label, reason_code, comment
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(turn_id) DO UPDATE SET
                updated_at = excluded.updated_at,
                rag_model = excluded.rag_model,
                rating = excluded.rating,
                reason_label = excluded.reason_label,
                reason_code = excluded.reason_code,
                comment = excluded.comment
            """,
            (
                turn_id,
                session_id,
                now,
                now,
                rag_model,
                sanitize_text(user_query),
                sanitize_text(assistant_answer),
                diseases_json,
                normalized_rating,
                clean_reason_label,
                reason_code,
                clean_comment,
            ),
        )
        conn.commit()

    return {
        "turn_id": turn_id,
        "rating": normalized_rating,
        "reason_label": clean_reason_label,
        "reason_code": reason_code,
        "comment": clean_comment,
        "updated_at": now,
    }


def list_feedback(
    limit: int = 100,
    db_path: str | Path = DEFAULT_FEEDBACK_DB_PATH,
) -> List[Dict]:
    """读取最近提交的有效反馈记录（排除已取消选择的记录）。"""
    path = Path(db_path)
    if not path.exists():
        return []
    with _connect(path) as conn:
        rows = conn.execute(
            """
            SELECT turn_id, session_id, created_at, updated_at, rag_model,
                   user_query, assistant_answer, cited_diseases,
                   rating, reason_label, reason_code, comment
            FROM answer_feedback
            WHERE rating IN ('up', 'down')
            ORDER BY updated_at DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    result: List[Dict] = []
    for row in rows:
        item = dict(row)
        try:
            item["cited_diseases"] = json.loads(item["cited_diseases"] or "[]")
        except json.JSONDecodeError:
            item["cited_diseases"] = []
        result.append(item)
    return result


def get_feedback_summary(
    db_path: str | Path = DEFAULT_FEEDBACK_DB_PATH,
) -> Dict:
    """统计点赞、点踩及各归因标签的计数。"""
    records = list_feedback(limit=10000, db_path=db_path)
    up_count = sum(1 for r in records if r["rating"] == "up")
    down_count = sum(1 for r in records if r["rating"] == "down")
    reason_counts = {item["label"]: 0 for item in DISLIKE_REASONS}
    for r in records:
        label = r.get("reason_label")
        if label in reason_counts:
            reason_counts[label] += 1
    return {
        "total": up_count + down_count,
        "up": up_count,
        "down": down_count,
        "reason_counts": reason_counts,
    }
