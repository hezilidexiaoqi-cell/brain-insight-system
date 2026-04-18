import os
from datetime import datetime
from pathlib import Path
from typing import Dict, List

import pandas as pd
import streamlit as st
from pymongo import MongoClient

DEFAULT_MONGO_URI = "mongodb://localhost:27017"
DEFAULT_DB_NAME = "literature"
DEFAULT_WORKS_COLLECTION = "openalex_works"
DEFAULT_RUNS_COLLECTION = "openalex_pipeline_runs"
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "outputs" / "pmc_fulltext"

LABEL_KEY_PRIORITY = "paper_label.labels.\u5185\u5bb9\u4f18\u5148\u7ea7"
LABEL_KEY_THEME = "paper_label.labels.\u4e3b\u9898\u89d2\u8272"
LABEL_KEY_CONFIDENCE = "paper_label.labels.\u7f6e\u4fe1\u5ea6"
LABEL_KEY_USE = "paper_label.labels.\u4e1a\u52a1\u7528\u9014"
LABEL_KEY_SCENARIO = "paper_label.labels.\u9002\u7528\u573a\u666f"
LABEL_KEY_REASON = "paper_label.labels.\u6807\u7b7e\u7406\u7531"


@st.cache_data(ttl=60)
def load_docs(mongo_uri: str, db_name: str, works_collection: str) -> pd.DataFrame:
    client = MongoClient(mongo_uri)
    try:
        docs = list(client[db_name][works_collection].find({}))
    finally:
        client.close()
    if not docs:
        return pd.DataFrame()
    return pd.json_normalize(docs)


@st.cache_data(ttl=60)
def load_runs(mongo_uri: str, db_name: str, runs_collection: str) -> pd.DataFrame:
    client = MongoClient(mongo_uri)
    try:
        docs = list(client[db_name][runs_collection].find({}).sort("started_at", -1).limit(200))
    finally:
        client.close()
    if not docs:
        return pd.DataFrame()
    return pd.json_normalize(docs)


def safe_col(df: pd.DataFrame, key: str, default=None) -> pd.Series:
    if key in df.columns:
        return df[key]
    return pd.Series([default] * len(df), index=df.index)


def count_files_and_size(folder: Path) -> Dict[str, float]:
    if not folder.exists():
        return {"count": 0, "size_mb": 0.0}
    files = [p for p in folder.glob("*.json") if p.is_file()]
    total_bytes = sum(p.stat().st_size for p in files)
    return {"count": len(files), "size_mb": round(total_bytes / (1024 * 1024), 2)}


def build_main_metrics(df: pd.DataFrame) -> Dict[str, float]:
    total = len(df)
    passed = int((safe_col(df, "target_filter.final_pass", False) == True).sum())
    pmc_ok = int((safe_col(df, "pmc.status", "") == "ok").sum())
    pmc_failed = int(
        (
            safe_col(df, "pmc.status", "").isin(
                ["idconv_failed", "no_pmc_mapping", "bioc_failed"]
            )
        ).sum()
    )
    label_ok = int((safe_col(df, "paper_label.status", "") == "ok").sum())
    label_failed = int(
        (safe_col(df, "paper_label.status", "").isin(["failed", "missing_fulltext_file"]))
        .sum()
    )
    label_pending = int(total - label_ok - label_failed)

    confidence = pd.to_numeric(safe_col(df, LABEL_KEY_CONFIDENCE, None), errors="coerce").dropna()
    confidence_avg = round(float(confidence.mean()), 3) if not confidence.empty else 0.0

    total_tokens = pd.to_numeric(
        safe_col(df, "paper_label.usage.total_tokens", 0),
        errors="coerce",
    ).fillna(0)

    return {
        "total": total,
        "passed": passed,
        "pmc_ok": pmc_ok,
        "pmc_failed": pmc_failed,
        "label_ok": label_ok,
        "label_failed": label_failed,
        "label_pending": label_pending,
        "confidence_avg": confidence_avg,
        "label_total_tokens": int(total_tokens.sum()),
    }


def format_list_field(value) -> str:
    if isinstance(value, list):
        return "\u3001".join([str(v) for v in value if str(v).strip()])
    if value is None:
        return ""
    return str(value)


def apply_filters(df: pd.DataFrame) -> pd.DataFrame:
    filtered = df.copy()

    query_col = "query_used"
    if query_col in filtered.columns:
        options = ["\u5168\u90e8"] + sorted(
            [v for v in filtered[query_col].dropna().unique().tolist() if str(v).strip()]
        )
        selected = st.sidebar.selectbox("\u67e5\u8be2\u6279\u6b21", options=options, index=0)
        if selected != "\u5168\u90e8":
            filtered = filtered[filtered[query_col] == selected]

    label_status_options = ["\u5168\u90e8", "\u4ec5\u6210\u529f", "\u4ec5\u5931\u8d25", "\u672a\u8bc4\u4f30"]
    label_status = st.sidebar.selectbox("\u6807\u7b7e\u72b6\u6001", options=label_status_options, index=0)
    if label_status == "\u4ec5\u6210\u529f":
        filtered = filtered[safe_col(filtered, "paper_label.status", "") == "ok"]
    elif label_status == "\u4ec5\u5931\u8d25":
        filtered = filtered[
            safe_col(filtered, "paper_label.status", "").isin(["failed", "missing_fulltext_file"])
        ]
    elif label_status == "\u672a\u8bc4\u4f30":
        filtered = filtered[
            ~safe_col(filtered, "paper_label.status", "").isin(["ok", "failed", "missing_fulltext_file"])
        ]

    if LABEL_KEY_PRIORITY in filtered.columns:
        priority_options = ["\u5168\u90e8"] + sorted(
            [v for v in filtered[LABEL_KEY_PRIORITY].dropna().unique().tolist() if str(v).strip()]
        )
        selected_priority = st.sidebar.selectbox(
            "\u5185\u5bb9\u4f18\u5148\u7ea7",
            options=priority_options,
            index=0,
        )
        if selected_priority != "\u5168\u90e8":
            filtered = filtered[filtered[LABEL_KEY_PRIORITY] == selected_priority]

    return filtered


def build_label_detail_table(df: pd.DataFrame) -> pd.DataFrame:
    detail_df = pd.DataFrame()
    detail_df["publication_date"] = safe_col(df, "publication_date", "")
    detail_df["title"] = safe_col(df, "title", "")

    detail_df["paper_label_status"] = safe_col(df, "paper_label.status", "")
    detail_df["priority"] = safe_col(df, LABEL_KEY_PRIORITY, "")
    detail_df["theme_role"] = safe_col(df, LABEL_KEY_THEME, "")
    detail_df["confidence"] = safe_col(df, LABEL_KEY_CONFIDENCE, None)
    detail_df["reason"] = safe_col(df, LABEL_KEY_REASON, "")
    detail_df["business_uses"] = safe_col(df, LABEL_KEY_USE, "").apply(format_list_field)
    detail_df["scenarios"] = safe_col(df, LABEL_KEY_SCENARIO, "").apply(format_list_field)

    detail_df["source_name"] = safe_col(df, "source_name", "")
    detail_df["doi"] = safe_col(df, "doi_value", safe_col(df, "doi", ""))
    detail_df["pmc_status"] = safe_col(df, "pmc.status", "")
    detail_df["openalex_id"] = safe_col(df, "openalex_id", "")
    detail_df["token_total"] = safe_col(df, "paper_label.usage.total_tokens", 0)
    detail_df["error"] = safe_col(df, "paper_label.error", "")
    detail_df["raw_output"] = safe_col(df, "paper_label.raw", "")
    detail_df["fulltext_json_path"] = safe_col(df, "pmc.fulltext_json_path", "")

    detail_df["confidence"] = pd.to_numeric(detail_df["confidence"], errors="coerce")
    detail_df["token_total"] = (
        pd.to_numeric(detail_df["token_total"], errors="coerce").fillna(0).astype(int)
    )

    if "publication_date" in detail_df.columns:
        detail_df = detail_df.sort_values("publication_date", ascending=False)

    return detail_df


def main() -> None:
    st.set_page_config(page_title="OpenAlex PMC \u76d1\u63a7\u53f0", layout="wide")
    st.title("OpenAlex + PMC \u76d1\u63a7\u53f0")

    st.sidebar.header("\u6570\u636e\u6e90")
    mongo_uri = st.sidebar.text_input("Mongo URI", value=os.getenv("MONGO_URI", DEFAULT_MONGO_URI))
    db_name = st.sidebar.text_input("\u6570\u636e\u5e93", value=os.getenv("MONGO_DB", DEFAULT_DB_NAME))
    works_collection = st.sidebar.text_input(
        "\u6587\u732e\u96c6\u5408",
        value=os.getenv("MONGO_WORKS_COLLECTION", DEFAULT_WORKS_COLLECTION),
    )
    runs_collection = st.sidebar.text_input(
        "\u8fd0\u884c\u8bb0\u5f55\u96c6\u5408",
        value=os.getenv("MONGO_RUNS_COLLECTION", DEFAULT_RUNS_COLLECTION),
    )
    output_dir = Path(st.sidebar.text_input("\u5168\u6587JSON\u76ee\u5f55", value=str(DEFAULT_OUTPUT_DIR)))
    st.sidebar.caption("\u9875\u9762\u6bcf60\u79d2\u81ea\u52a8\u5237\u65b0\u7f13\u5b58\uff0c\u53ef\u624b\u52a8\u70b9\u51fb\u53f3\u4e0a\u89d2 Rerun\u3002")

    df = load_docs(mongo_uri, db_name, works_collection)
    runs_df = load_runs(mongo_uri, db_name, runs_collection)

    if df.empty:
        st.warning("\u5f53\u524d\u6587\u732e\u96c6\u5408\u4e3a\u7a7a\uff0c\u8bf7\u5148\u8fd0\u884c pipeline.py\u3002")
        return

    df = apply_filters(df)
    metrics = build_main_metrics(df)
    file_stat = count_files_and_size(output_dir)

    c1, c2, c3, c4, c5, c6, c7 = st.columns(7)
    c1.metric("\u6587\u732e\u603b\u6570", int(metrics["total"]))
    c2.metric("\u76ee\u6807\u7b5b\u9009\u901a\u8fc7", int(metrics["passed"]))
    c3.metric("PMC\u6210\u529f", int(metrics["pmc_ok"]))
    c4.metric("PMC\u5931\u8d25/\u65e0\u6620\u5c04", int(metrics["pmc_failed"]))
    c5.metric("\u6807\u7b7e\u6210\u529f", int(metrics["label_ok"]))
    c6.metric("\u6807\u7b7e\u5e73\u5747\u7f6e\u4fe1\u5ea6", metrics["confidence_avg"])
    c7.metric("\u672c\u5730JSON", f'{file_stat["count"]} ({file_stat["size_mb"]} MB)')

    st.subheader("\u72b6\u6001\u5206\u5e03")
    left, middle, right = st.columns(3)
    pmc_status = (
        safe_col(df, "pmc.status", "unknown")
        .fillna("unknown")
        .value_counts()
        .rename_axis("status")
        .reset_index(name="count")
    )
    pass_reason = (
        safe_col(df, "target_filter.pass_reason", "unknown")
        .fillna("unknown")
        .value_counts()
        .rename_axis("reason")
        .reset_index(name="count")
    )
    label_status = (
        safe_col(df, "paper_label.status", "not_labeled")
        .fillna("not_labeled")
        .value_counts()
        .rename_axis("status")
        .reset_index(name="count")
    )
    left.bar_chart(pmc_status.set_index("status"))
    middle.bar_chart(pass_reason.set_index("reason"))
    right.bar_chart(label_status.set_index("status"))

    st.subheader("LLM\u8bc4\u4f30\u6982\u89c8")
    g1, g2, g3 = st.columns(3)
    priority_dist = (
        safe_col(df, LABEL_KEY_PRIORITY, "\u672a\u6807\u6ce8")
        .fillna("\u672a\u6807\u6ce8")
        .value_counts()
        .rename_axis("priority")
        .reset_index(name="count")
    )
    theme_dist = (
        safe_col(df, LABEL_KEY_THEME, "\u672a\u6807\u6ce8")
        .fillna("\u672a\u6807\u6ce8")
        .value_counts()
        .rename_axis("theme")
        .reset_index(name="count")
    )
    usage_dist = pd.DataFrame(
        {
            "metric": ["\u6210\u529f", "\u5931\u8d25", "\u5f85\u8bc4\u4f30"],
            "count": [
                int(metrics["label_ok"]),
                int(metrics["label_failed"]),
                int(metrics["label_pending"]),
            ],
        }
    )
    g1.bar_chart(priority_dist.set_index("priority"))
    g2.bar_chart(theme_dist.set_index("theme"))
    g3.bar_chart(usage_dist.set_index("metric"))
    st.caption(f"\u5f53\u524d\u7b5b\u9009\u8303\u56f4\u5185\u7d2f\u8ba1 LLM token\uff1a{int(metrics['label_total_tokens'])}")

    st.subheader("\u65f6\u95f4\u8d8b\u52bf")
    t1, t2 = st.columns(2)
    pub = pd.to_datetime(safe_col(df, "publication_date", None), errors="coerce").dropna()
    if not pub.empty:
        pub_month = (
            pub.dt.to_period("M")
            .astype(str)
            .value_counts()
            .sort_index()
            .rename_axis("month")
            .reset_index(name="count")
        )
        t1.line_chart(pub_month.set_index("month"))
    else:
        t1.info("\u6682\u65e0 publication_date \u6570\u636e")

    fetched = pd.to_datetime(safe_col(df, "fetched_at", None), errors="coerce").dropna()
    if not fetched.empty:
        fetched_day = (
            fetched.dt.to_period("D")
            .astype(str)
            .value_counts()
            .sort_index()
            .rename_axis("day")
            .reset_index(name="count")
        )
        t2.line_chart(fetched_day.set_index("day"))
    else:
        t2.info("\u6682\u65e0 fetched_at \u6570\u636e")

    st.subheader("Top \u671f\u520a")
    source_df = (
        safe_col(df, "source_name", "unknown")
        .fillna("unknown")
        .value_counts()
        .head(20)
        .rename_axis("source")
        .reset_index(name="count")
    )
    st.bar_chart(source_df.set_index("source"))

    st.subheader("LLM\u8bc4\u4f30\u660e\u7ec6")
    detail_df = build_label_detail_table(df)
    table_df = detail_df.head(200).reset_index(drop=True)
    table_state = st.dataframe(
        table_df,
        use_container_width=True,
        hide_index=True,
        on_select="rerun",
        selection_mode="single-row",
        key="llm_detail_table",
    )

    selected_idx = None
    if not table_df.empty:
        try:
            selected_rows = table_state.selection.rows
        except Exception:
            selected_rows = []
        if selected_rows:
            selected_idx = int(selected_rows[0])
        else:
            selected_idx = 0

    if selected_idx is not None and 0 <= selected_idx < len(table_df):
        picked = table_df.iloc[selected_idx]
        st.subheader("\u8bc4\u4f30\u7ed3\u679c\u8be6\u60c5")

        if str(picked.get("paper_label_status", "")) == "ok":
            label_json = {
                "\u4e3b\u9898\u89d2\u8272": picked.get("theme_role", ""),
                "\u4e1a\u52a1\u7528\u9014": picked.get("business_uses", ""),
                "\u9002\u7528\u573a\u666f": picked.get("scenarios", ""),
                "\u5185\u5bb9\u4f18\u5148\u7ea7": picked.get("priority", ""),
                "\u7f6e\u4fe1\u5ea6": picked.get("confidence", None),
                "\u6807\u7b7e\u7406\u7531": picked.get("reason", ""),
                "token_total": int(picked.get("token_total", 0)),
            }
            with st.expander("\u70b9\u51fb\u5c55\u5f00\u8bc4\u4f30\u8be6\u60c5", expanded=True):
                st.json(label_json, expanded=True)
        else:
            st.info("\u8be5\u6587\u732e\u6682\u65e0LLM\u6807\u7b7e\u6216\u6807\u7b7e\u5931\u8d25\u3002")

        raw_text = picked.get("raw_output", "")
        if isinstance(raw_text, str) and raw_text.strip():
            st.text_area("\u6a21\u578b\u539f\u59cb\u8f93\u51fa\uff08\u622a\u65ad\uff09", value=raw_text, height=180)

        fulltext_path_value = str(picked.get("fulltext_json_path", "")).strip()
        if fulltext_path_value:
            fulltext_path = Path(fulltext_path_value)
            st.caption(f"\u5168\u6587JSON\u8def\u5f84\uff1a{fulltext_path_value}")
            if fulltext_path.exists() and fulltext_path.is_file():
                file_name = fulltext_path.name
                try:
                    payload = fulltext_path.read_bytes()
                    st.download_button(
                        label="\u4e0b\u8f7d\u8fd9\u7bc7\u6587\u732e\u7684JSON",
                        data=payload,
                        file_name=file_name,
                        mime="application/json",
                    )
                except Exception as exc:
                    st.warning(f"\u8bfb\u53d6JSON\u5931\u8d25\uff1a{exc}")
            else:
                st.warning("\u672a\u627e\u5230\u5bf9\u5e94\u7684\u5168\u6587JSON\u6587\u4ef6\u3002")

    st.subheader("Pipeline \u8fd0\u884c\u8bb0\u5f55")
    if runs_df.empty:
        st.info("\u6682\u65e0\u8fd0\u884c\u8bb0\u5f55\u96c6\u5408\u6570\u636e\uff08\u53ef\u5728 pipeline.py \u4e2d\u5199\u5165\uff09\u3002")
    else:
        cols = [
            c
            for c in [
                "run_id",
                "started_at",
                "ended_at",
                "status",
                "summary.fetched_unique",
                "summary.target_passed_total",
                "summary.fulltext_json_saved",
                "summary.paper_label_called",
                "summary.paper_label_success",
                "summary.paper_label_failed",
                "summary.paper_label_total_tokens",
            ]
            if c in runs_df.columns
        ]
        st.dataframe(runs_df[cols], use_container_width=True, hide_index=True)

    st.caption(f"\u6700\u540e\u5237\u65b0\u65f6\u95f4\uff1a{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")


if __name__ == "__main__":
    main()
