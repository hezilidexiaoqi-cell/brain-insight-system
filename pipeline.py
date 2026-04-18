import argparse
import csv
import json
import pathlib
import re
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import requests
from pymongo import MongoClient
from pymongo.collection import Collection
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

OPENALEX_BASE_URL = "https://api.openalex.org"
PMC_IDCONV_URL = "https://pmc.ncbi.nlm.nih.gov/tools/idconv/api/v1/articles/"
PMC_BIOC_URL_TEMPLATE = (
    "https://www.ncbi.nlm.nih.gov/research/bionlp/RESTful/pmcoa.cgi/"
    "BioC_json/{article_id}/unicode"
)

DEFAULT_QUERY = (
    '"cognitive neuroscience" neuroimaging '
    '"functional brain connectivity" "brain network" fMRI'
)
DEFAULT_PER_PAGE = 30
DEFAULT_YEAR_FROM = 2021
DEFAULT_YEAR_TO = 2026
DEFAULT_SORT = "publication_date:desc"
DEFAULT_MIN_CITATIONS = 3

DEFAULT_MONGO_URI = "mongodb://localhost:27017"
DEFAULT_DB_NAME = "literature"
DEFAULT_COLLECTION_NAME = "openalex_works"
DEFAULT_RUNS_COLLECTION = "openalex_pipeline_runs"

THIS_DIR = pathlib.Path(__file__).resolve().parent
DEFAULT_OUTPUT_DIR = THIS_DIR / "outputs" / "pmc_fulltext"
DEFAULT_LLM_CONFIG_CSV = THIS_DIR.parent / "默认业务空间-apiKey-4507158.csv"
DEFAULT_PAPER_LABEL_MAX_CHARS = 12000
DEFAULT_PAPER_LABEL_MAX_ITEMS = 30

PAPER_LABEL_THEME_ROLES = {"机制", "表现", "进展", "检测", "干预", "其他"}
PAPER_LABEL_BUSINESS_USES = {
    "内容选题",
    "用户教育",
    "产品逻辑支撑",
    "专业背书",
    "功能启发",
    "知识储备",
}
PAPER_LABEL_SCENARIOS = {
    "老龄化",
    "认知下降",
    "脑神经风险",
    "康复监测",
    "卒中恢复",
    "面神经问题",
    "日常监测",
}
PAPER_LABEL_PRIORITIES = {"高", "中", "低", "跳过"}


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def build_filter(
    year_from: int,
    year_to: int,
    journal_only: bool = True,
    journal_article_only: bool = False,
    min_citations: Optional[int] = 3,
) -> str:
    filters: List[str] = [f"publication_year:{year_from}-{year_to}"]

    if journal_article_only:
        filters.append("type_crossref:journal-article")
    else:
        filters.append("type:article")

    if journal_only:
        filters.append("primary_location.source.type:journal")

    filters.append("is_retracted:false")

    if min_citations is not None and min_citations >= 0:
        filters.append(f"cited_by_count:>{min_citations}")

    return ",".join(filters)





def create_retry_session() -> requests.Session:
    session = requests.Session()
    retry = Retry(
        total=3,
        backoff_factor=1.5,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET"],
    )
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


def reconstruct_abstract(inverted_index: Optional[Dict[str, List[int]]]) -> str:
    if not inverted_index:
        return ""

    max_pos = -1
    for positions in inverted_index.values():
        if positions:
            max_pos = max(max_pos, max(positions))
    if max_pos < 0:
        return ""

    words = [""] * (max_pos + 1)
    for token, positions in inverted_index.items():
        for pos in positions:
            words[pos] = token
    return " ".join(words).strip()


def normalize_doi(doi_value: Optional[str]) -> Optional[str]:
    if not doi_value:
        return None
    doi = doi_value.strip()
    if not doi:
        return None

    lowered = doi.lower()
    prefixes = ("https://doi.org/", "http://doi.org/", "doi:")
    for prefix in prefixes:
        if lowered.startswith(prefix):
            return doi[len(prefix):].strip()
    return doi


def normalize_journal_name(name: Optional[str]) -> str:
    if not name:
        return ""
    compact = re.sub(r"[^a-z0-9]+", "", name.lower())
    return compact


def load_high_level_journal_set(
    mongo_uri: str,
    db_name: str,
    collection_name: str,
    rank_whitelist: List[str],
) -> Tuple[set, Dict[str, int]]:
    client = MongoClient(mongo_uri)
    try:
        col = client[db_name][collection_name]
        query = {
            "$or": [
                {"top": "Top"},
                {"xinrui_ranking": {"$in": rank_whitelist}},
            ]
        }
        projection = {"title": 1, "_id": 0}
        names = set()
        raw_count = 0
        for item in col.find(query, projection):
            raw_count += 1
            normalized = normalize_journal_name(item.get("title"))
            if normalized:
                names.add(normalized)
        return names, {"xr_candidates": raw_count, "xr_unique_titles": len(names)}
    finally:
        client.close()


def load_qwen_config(csv_path: str) -> Dict[str, str]:
    path = pathlib.Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"LLM config csv not found: {path}")

    config: Dict[str, str] = {}
    with path.open("r", encoding="utf-8-sig") as fp:
        reader = csv.reader(fp)
        for row in reader:
            if len(row) < 2:
                continue
            key = row[0].strip()
            value = row[1].strip()
            if key:
                config[key] = value

    api_key = config.get("apiKey", "")
    base_url = (
        config.get("openAiCompatible")
        or "https://dashscope.aliyuncs.com/compatible-mode/v1"
    )
    if not api_key:
        raise ValueError("apiKey not found in LLM config csv.")

    return {
        "api_key": api_key,
        "base_url": base_url.rstrip("/"),
        "fallback_base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
    }


def call_llm_chat_completion(
    payload: Dict[str, Any],
    config: Dict[str, str],
    timeout: int,
) -> Dict[str, Any]:
    headers = {
        "Authorization": f"Bearer {config['api_key']}",
        "Content-Type": "application/json",
    }
    primary_url = f"{config['base_url']}/chat/completions"
    fallback_base = (config.get("fallback_base_url") or "").rstrip("/")
    urls = [primary_url]
    if fallback_base:
        fallback_url = f"{fallback_base}/chat/completions"
        if fallback_url != primary_url:
            urls.append(fallback_url)

    last_exc: Optional[Exception] = None
    for url in urls:
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=timeout)
            if (
                resp.status_code >= 400
                and "response_format" in (resp.text or "").lower()
                and "response_format" in payload
            ):
                retry_payload = dict(payload)
                retry_payload.pop("response_format", None)
                resp = requests.post(
                    url,
                    headers=headers,
                    json=retry_payload,
                    timeout=timeout,
                )
            resp.raise_for_status()
            return resp.json()
        except requests.exceptions.SSLError as exc:
            last_exc = exc
            continue
        except requests.RequestException as exc:
            last_exc = exc
            if url != urls[-1]:
                continue
            raise

    if last_exc is not None:
        raise last_exc
    raise RuntimeError("LLM request failed unexpectedly.")


def llm_usage_from_response(data: Dict[str, Any]) -> Dict[str, int]:
    usage = data.get("usage") or {}
    prompt_tokens = int(usage.get("prompt_tokens") or 0)
    completion_tokens = int(usage.get("completion_tokens") or 0)
    total_tokens = int(usage.get("total_tokens") or (prompt_tokens + completion_tokens))
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
    }


def llm_content_from_response(data: Dict[str, Any]) -> str:
    return (
        ((data.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
    ).strip()


def strip_code_fence(raw_text: str) -> str:
    txt = (raw_text or "").strip()
    if txt.startswith("```"):
        txt = txt.replace("```json", "").replace("```", "").strip()
    return txt


def llm_judge_relevance(
    title: str,
    abstract: str,
    source_name: str,
    model: str,
    config: Dict[str, str],
    timeout: int = 30,
) -> Dict[str, Any]:
    prompt = (
        "请判断这篇论文是否属于“脑神经科学相关研究成果”（偏神经机制、神经影像、脑网络、认知神经科学）。\n"
        "只输出一行JSON：{\"decision\":\"yes|no\",\"reason\":\"<=20字\"}\n"
        f"title: {title}\n"
        f"source: {source_name}\n"
        f"abstract: {abstract[:500]}"
    )
    payload = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": "你是严格的文献筛选器，只返回JSON，不要额外解释。",
            },
            {"role": "user", "content": prompt},
        ],
        "temperature": 0,
        "max_tokens": 60,
    }
    data = call_llm_chat_completion(payload=payload, config=config, timeout=timeout)
    content = llm_content_from_response(data)

    decision = "no"
    reason = "llm输出为空"
    usage = llm_usage_from_response(data)
    try:
        parsed = json.loads(strip_code_fence(content))
        decision = str(parsed.get("decision", "no")).lower()
        reason = str(parsed.get("reason", "")).strip() or reason
    except Exception:
        # fallback parsing to avoid wasting another LLM call
        lowered = content.lower()
        decision = "yes" if "yes" in lowered else "no"
        reason = content[:80] if content else reason

    return {
        "decision": "yes" if decision == "yes" else "no",
        "reason": reason,
        "raw": content[:200],
        "usage": usage,
    }


def collect_strings_by_key(data: Any, target_key: str, out: List[str]) -> None:
    if isinstance(data, dict):
        for key, value in data.items():
            if key == target_key and isinstance(value, str):
                cleaned = value.strip()
                if cleaned:
                    out.append(cleaned)
            collect_strings_by_key(value, target_key, out)
    elif isinstance(data, list):
        for item in data:
            collect_strings_by_key(item, target_key, out)


def extract_fulltext_for_labeling(data: Any, max_chars: int) -> str:
    chunks: List[str] = []
    collect_strings_by_key(data, "content", chunks)
    if not chunks:
        collect_strings_by_key(data, "text", chunks)
    if not chunks:
        raise ValueError("JSON中未找到可用于评估的content或text字段")

    merged = "\n".join(chunks).strip()
    if len(merged) > max_chars:
        merged = merged[:max_chars]
    return merged


def build_paper_label_prompt(article_text: str) -> str:
    return f"""你是医学论文内容标签助手。请基于给定论文内容，输出一个且仅一个 JSON 对象。
必须严格遵循目标字段，不要输出任何额外说明、不要使用 Markdown。

标签定义如下：

主题角色
- 机制：解释脑神经变化为什么发生
- 表现：描述症状、行为、能力变化
- 进展：描述疾病或功能如何发展、恶化
- 检测：描述如何发现、评估、测量
- 干预：描述治疗、康复、训练、管理
- 其他：无法明确归类时兜底

业务用途
- 内容选题：适合做内容选题、研究快讯、专题内容
- 用户教育：适合做用户科普、症状解释、健康教育
- 产品逻辑支撑：可用于解释产品为什么有价值、为什么需要长期监测
- 专业背书：可作为官网、宣传材料中的科学依据或专业背书
- 功能启发：可启发产品功能、指标、监测逻辑设计
- 知识储备：适合先沉淀进知识库，后续再使用

适用场景
- 老龄化
- 认知下降
- 脑神经风险
- 康复监测
- 卒中恢复
- 面神经问题
- 日常监测

内容优先级
- 高：优先进入内容池，适合后续写成快讯、专题、科普
- 中：有一定价值，建议保留
- 低：价值一般，留档即可
- 跳过：当前基本没有内容价值，可忽略

输出 JSON 结构必须是：
{{
  "主题角色":"机制 / 表现 / 进展 / 检测 / 干预 / 其他",
  "业务用途": [
    "内容选题",
    "用户教育",
    "产品逻辑支撑",
    "专业背书",
    "功能启发",
    "知识储备"
  ],
  "适用场景": [
    "老龄化",
    "认知下降",
    "脑神经风险",
    "康复监测",
    "卒中恢复",
    "面神经问题",
    "日常监测"
  ],
  "内容优先级":"高 / 中 / 低 / 跳过",
  "置信度":0.0,
  "标签理由":"一句简短中文说明"
}}

要求：
1) 只能返回一个 JSON 对象；
2) 业务用途和适用场景可多选，但必须来自给定列表；
3) 置信度为 0 到 1 的小数；
4) 标签理由必须是简短中文一句话。

论文内容如下：
{article_text}
"""


def normalize_label_list(raw_value: Any, whitelist: set) -> List[str]:
    if isinstance(raw_value, str):
        candidates = [raw_value]
    elif isinstance(raw_value, list):
        candidates = raw_value
    else:
        candidates = []

    cleaned: List[str] = []
    seen = set()
    for item in candidates:
        value = str(item).strip()
        if value and value in whitelist and value not in seen:
            cleaned.append(value)
            seen.add(value)
    return cleaned


def normalize_paper_label_output(parsed: Dict[str, Any]) -> Dict[str, Any]:
    theme = str(parsed.get("主题角色", "其他")).strip()
    if theme not in PAPER_LABEL_THEME_ROLES:
        theme = "其他"

    business_uses = normalize_label_list(
        parsed.get("业务用途"),
        PAPER_LABEL_BUSINESS_USES,
    )
    scenarios = normalize_label_list(
        parsed.get("适用场景"),
        PAPER_LABEL_SCENARIOS,
    )

    priority = str(parsed.get("内容优先级", "低")).strip()
    if priority not in PAPER_LABEL_PRIORITIES:
        priority = "低"

    confidence_raw = parsed.get("置信度", 0.0)
    try:
        confidence = float(confidence_raw)
    except (TypeError, ValueError):
        confidence = 0.0
    confidence = max(0.0, min(1.0, confidence))

    reason = str(parsed.get("标签理由", "")).strip() or "模型未提供标签理由"

    return {
        "主题角色": theme,
        "业务用途": business_uses,
        "适用场景": scenarios,
        "内容优先级": priority,
        "置信度": confidence,
        "标签理由": reason,
    }


def llm_label_fulltext_json(
    fulltext_json: Any,
    model: str,
    config: Dict[str, str],
    timeout: int,
    max_chars: int,
) -> Dict[str, Any]:
    article_text = extract_fulltext_for_labeling(fulltext_json, max_chars=max_chars)
    prompt = build_paper_label_prompt(article_text)
    payload = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": "你是严格的JSON生成器，只输出JSON对象，不要输出其他内容。",
            },
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.2,
        "max_tokens": 600,
        "extra_body": {"enable_thinking": False},
        "response_format": {"type": "json_object"},
    }
    data = call_llm_chat_completion(payload=payload, config=config, timeout=timeout)
    content = llm_content_from_response(data)
    parsed = json.loads(strip_code_fence(content))
    normalized = normalize_paper_label_output(parsed)
    return {
        "labels": normalized,
        "raw": content[:1000],
        "usage": llm_usage_from_response(data),
        "input_chars": len(article_text),
    }


def simplify_work(work: Dict[str, Any], query_used: str) -> Dict[str, Any]:
    primary_topic = work.get("primary_topic") or {}
    open_access = work.get("open_access") or {}
    ids = work.get("ids") or {}
    primary_location = work.get("primary_location") or {}
    source = primary_location.get("source") or {}

    authors = []
    for authorship in work.get("authorships", []):
        author = authorship.get("author", {}) or {}
        name = author.get("display_name")
        if name:
            authors.append(name)

    return {
        "openalex_id": work.get("id"),
        "title": work.get("display_name"),
        "abstract": reconstruct_abstract(work.get("abstract_inverted_index")),
        "publication_year": work.get("publication_year"),
        "publication_date": work.get("publication_date"),
        "cited_by_count": work.get("cited_by_count"),
        "type": work.get("type"),
        "type_crossref": work.get("type_crossref"),
        "doi": work.get("doi"),
        "doi_value": normalize_doi(work.get("doi")),
        "ids": ids,
        "authors": authors,
        "is_oa": open_access.get("is_oa"),
        "oa_status": open_access.get("oa_status"),
        "source_name": source.get("display_name"),
        "source_type": source.get("type"),
        "publisher": source.get("host_organization_name"),
        "primary_topic": primary_topic.get("display_name"),
        "query_used": query_used,
        "fetched_at": utc_now_iso(),
    }


def fetch_openalex_works(
    query: str,
    per_page: int,
    max_records: int,
    year_from: int,
    year_to: int,
    sort: str,
    min_citations: Optional[int],
) -> List[Dict[str, Any]]:
    url = f"{OPENALEX_BASE_URL}/works"
    select_fields = ",".join(
        [
            "id",
            "display_name",
            "publication_year",
            "publication_date",
            "type",
            "type_crossref",
            "cited_by_count",
            "doi",
            "ids",
            "open_access",
            "primary_location",
            "authorships",
            "abstract_inverted_index",
            "primary_topic",
        ]
    )
    max_per_page = min(per_page, 200)
    session = create_retry_session()
    unique: Dict[str, Dict[str, Any]] = {}
    page = 1

    try:
        while len(unique) < max_records:
            params = {
                "search": query,
                "filter": build_filter(
                    year_from=year_from,
                    year_to=year_to,
                    journal_only=True,
                    journal_article_only=False,
                    min_citations=min_citations,
                ),
                "sort": sort,
                "per_page": max_per_page,
                "page": page,
                "select": select_fields,
            }
            resp = session.get(url, params=params, timeout=60)
            resp.raise_for_status()
            payload = resp.json()

            results = payload.get("results", [])
            if not results:
                break

            for item in results:
                simplified = simplify_work(item, query)
                openalex_id = simplified.get("openalex_id")
                if openalex_id and openalex_id not in unique:
                    unique[openalex_id] = simplified
                    if len(unique) >= max_records:
                        break

            page += 1
    finally:
        session.close()

    return list(unique.values())


def get_mongo_collection(
    mongo_uri: str,
    db_name: str,
    collection_name: str,
) -> Tuple[MongoClient, Collection]:
    client = MongoClient(mongo_uri)
    collection = client[db_name][collection_name]
    collection.create_index("openalex_id", unique=True, name="uniq_openalex_id")
    collection.create_index("doi_value", name="idx_doi_value")
    return client, collection


def record_pipeline_run(
    mongo_uri: str,
    db_name: str,
    runs_collection: str,
    payload: Dict[str, Any],
) -> None:
    client = MongoClient(mongo_uri)
    try:
        client[db_name][runs_collection].insert_one(payload)
    finally:
        client.close()


def upsert_works(collection: Collection, works: List[Dict[str, Any]]) -> Dict[str, int]:
    inserted = 0
    updated = 0
    skipped = 0

    for work in works:
        openalex_id = work.get("openalex_id")
        if not openalex_id:
            skipped += 1
            continue

        now_iso = utc_now_iso()
        result = collection.update_one(
            {"openalex_id": openalex_id},
            {
                "$set": {**work, "last_seen_at": now_iso},
                "$setOnInsert": {"created_at": now_iso},
            },
            upsert=True,
        )
        if result.upserted_id is not None:
            inserted += 1
        else:
            updated += 1

    return {
        "inserted": inserted,
        "updated_existing": updated,
        "skipped_without_openalex_id": skipped,
    }


def load_works_from_mongo(collection: Collection, openalex_ids: List[str]) -> List[Dict[str, Any]]:
    docs = list(collection.find({"openalex_id": {"$in": openalex_ids}}))
    by_id = {doc["openalex_id"]: doc for doc in docs if doc.get("openalex_id")}
    ordered = [by_id[item_id] for item_id in openalex_ids if item_id in by_id]
    return ordered


def apply_target_filter(
    collection: Collection,
    works: List[Dict[str, Any]],
    high_level_journals: set,
    llm_enabled: bool,
    llm_max_calls: int,
    llm_model: str,
    llm_config_csv: str,
    llm_timeout: int,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    passed: List[Dict[str, Any]] = []
    checked = 0
    pass_by_journal = 0
    pass_by_llm = 0
    rejected = 0
    llm_calls = 0
    llm_errors = 0
    llm_prompt_tokens = 0
    llm_completion_tokens = 0
    llm_total_tokens = 0

    llm_config = None
    if llm_enabled and llm_max_calls > 0:
        llm_config = load_qwen_config(llm_config_csv)

    for doc in works:
        openalex_id = doc.get("openalex_id")
        if not openalex_id:
            continue

        checked += 1
        source_name = doc.get("source_name") or ""
        normalized_source = normalize_journal_name(source_name)
        journal_hit = normalized_source in high_level_journals

        llm_result = {"used": False, "decision": "no", "reason": ""}
        final_pass = journal_hit
        pass_reason = "high_level_journal" if journal_hit else "not_high_level"

        if journal_hit:
            pass_by_journal += 1
        elif llm_config is not None and llm_calls < llm_max_calls:
            llm_calls += 1
            try:
                llm_result_raw = llm_judge_relevance(
                    title=doc.get("title") or "",
                    abstract=doc.get("abstract") or "",
                    source_name=source_name,
                    model=llm_model,
                    config=llm_config,
                    timeout=llm_timeout,
                )
                llm_result = {
                    "used": True,
                    "decision": llm_result_raw["decision"],
                    "reason": llm_result_raw["reason"],
                    "raw": llm_result_raw.get("raw", ""),
                    "usage": llm_result_raw.get("usage", {}),
                }
                usage = llm_result_raw.get("usage", {}) or {}
                llm_prompt_tokens += int(usage.get("prompt_tokens") or 0)
                llm_completion_tokens += int(usage.get("completion_tokens") or 0)
                llm_total_tokens += int(usage.get("total_tokens") or 0)
                if llm_result["decision"] == "yes":
                    final_pass = True
                    pass_reason = "llm_pass"
                    pass_by_llm += 1
                else:
                    pass_reason = "llm_reject"
            except Exception as exc:
                llm_errors += 1
                llm_result = {
                    "used": True,
                    "decision": "no",
                    "reason": f"llm_error:{type(exc).__name__}",
                }
                pass_reason = "llm_error_reject"
        else:
            pass_reason = "rule_reject"

        if final_pass:
            passed.append(doc)
        else:
            rejected += 1

        collection.update_one(
            {"openalex_id": openalex_id},
            {
                "$set": {
                    "target_filter": {
                        "final_pass": final_pass,
                        "pass_reason": pass_reason,
                        "source_name": source_name,
                        "journal_in_high_level_list": journal_hit,
                        "llm": llm_result,
                        "checked_at": utc_now_iso(),
                    }
                }
            },
        )

    return passed, {
        "target_checked": checked,
        "target_pass_by_journal": pass_by_journal,
        "target_pass_by_llm": pass_by_llm,
        "target_rejected": rejected,
        "target_llm_calls": llm_calls,
        "target_llm_errors": llm_errors,
        "target_passed_total": len(passed),
        "target_llm_prompt_tokens": llm_prompt_tokens,
        "target_llm_completion_tokens": llm_completion_tokens,
        "target_llm_total_tokens": llm_total_tokens,
    }


def doi_to_pmcid(doi: str) -> Optional[str]:
    params = {
        "ids": doi,
        "idtype": "doi",
        "format": "json",
    }
    headers = {"User-Agent": "openalex-pmc-mvp/1.0"}
    resp = requests.get(PMC_IDCONV_URL, params=params, headers=headers, timeout=30)
    resp.raise_for_status()
    payload = resp.json()
    records = payload.get("records", [])
    if not records:
        return None
    record = records[0]
    return record.get("pmcid") or record.get("pmid")


def fetch_bioc_json(article_id: str) -> Any:
    url = PMC_BIOC_URL_TEMPLATE.format(article_id=article_id)
    headers = {"User-Agent": "openalex-pmc-mvp/1.0"}
    resp = requests.get(url, headers=headers, timeout=60)
    resp.raise_for_status()
    return resp.json()


def openalex_work_id(openalex_id: str) -> str:
    return openalex_id.rstrip("/").split("/")[-1]


def save_fulltext_json(
    bioc_json: Any,
    output_dir: pathlib.Path,
    openalex_id: str,
    article_id: str,
    doi: Optional[str] = None,
) -> pathlib.Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    if doi:
        safe_doi = re.sub(r"[^A-Za-z0-9._-]+", "_", doi).strip("_")
        if safe_doi:
            out_path = output_dir / f"doi_{safe_doi}.json"
        else:
            work_id = openalex_work_id(openalex_id)
            out_path = output_dir / f"{work_id}__{article_id}.json"
    else:
        work_id = openalex_work_id(openalex_id)
        out_path = output_dir / f"{work_id}__{article_id}.json"

    with out_path.open("w", encoding="utf-8") as fp:
        json.dump(bioc_json, fp, ensure_ascii=False, indent=2)
    return out_path


def enrich_fulltext_from_pmc(
    collection: Collection,
    works: List[Dict[str, Any]],
    output_dir: pathlib.Path,
    wait_seconds: float = 0.5,
    force_refresh: bool = False,
) -> Dict[str, int]:
    processed = 0
    saved = 0
    skipped_no_doi = 0
    skipped_already_done = 0
    no_pmc_mapping = 0
    fetch_failed = 0

    for doc in works:
        openalex_id = doc.get("openalex_id")
        if not openalex_id:
            continue
        processed += 1

        pmc_info = doc.get("pmc") or {}
        if not force_refresh and pmc_info.get("status") == "ok":
            saved_path = pmc_info.get("fulltext_json_path")
            if saved_path and pathlib.Path(saved_path).exists():
                skipped_already_done += 1
                continue

        doi = normalize_doi(doc.get("doi_value") or doc.get("doi"))
        if not doi:
            skipped_no_doi += 1
            collection.update_one(
                {"openalex_id": openalex_id},
                {
                    "$set": {
                        "pmc": {
                            "status": "missing_doi",
                            "last_checked_at": utc_now_iso(),
                        }
                    }
                },
            )
            continue

        try:
            article_id = doi_to_pmcid(doi)
        except Exception as exc:
            no_pmc_mapping += 1
            collection.update_one(
                {"openalex_id": openalex_id},
                {
                    "$set": {
                        "pmc": {
                            "status": "idconv_failed",
                            "doi": doi,
                            "error": str(exc),
                            "last_checked_at": utc_now_iso(),
                        }
                    }
                },
            )
            if wait_seconds > 0:
                time.sleep(wait_seconds)
            continue

        if not article_id:
            no_pmc_mapping += 1
            collection.update_one(
                {"openalex_id": openalex_id},
                {
                    "$set": {
                        "pmc": {
                            "status": "no_pmc_mapping",
                            "doi": doi,
                            "last_checked_at": utc_now_iso(),
                        }
                    }
                },
            )
            if wait_seconds > 0:
                time.sleep(wait_seconds)
            continue

        try:
            bioc_json = fetch_bioc_json(article_id)
            out_path = save_fulltext_json(
                bioc_json=bioc_json,
                output_dir=output_dir,
                openalex_id=openalex_id,
                article_id=article_id,
                doi=doi,
            )
        except Exception as exc:
            fetch_failed += 1
            collection.update_one(
                {"openalex_id": openalex_id},
                {
                    "$set": {
                        "pmc": {
                            "status": "bioc_failed",
                            "doi": doi,
                            "article_id": article_id,
                            "error": str(exc),
                            "last_checked_at": utc_now_iso(),
                        }
                    }
                },
            )
            if wait_seconds > 0:
                time.sleep(wait_seconds)
            continue

        saved += 1
        collection.update_one(
            {"openalex_id": openalex_id},
            {
                "$set": {
                    "pmc": {
                        "status": "ok",
                        "doi": doi,
                        "article_id": article_id,
                        "fulltext_json_path": str(out_path.resolve()),
                        "last_checked_at": utc_now_iso(),
                    }
                }
            },
        )

        if wait_seconds > 0:
            time.sleep(wait_seconds)

    return {
        "processed_from_mongo": processed,
        "fulltext_json_saved": saved,
        "skipped_no_doi": skipped_no_doi,
        "skipped_already_done": skipped_already_done,
        "no_pmc_mapping_or_idconv_failed": no_pmc_mapping,
        "bioc_fetch_failed": fetch_failed,
    }


def evaluate_paper_labels(
    collection: Collection,
    works: List[Dict[str, Any]],
    enabled: bool,
    llm_model: str,
    llm_config_csv: str,
    llm_timeout: int,
    max_items: int,
    max_chars: int,
    force_refresh: bool,
    wait_seconds: float = 0.0,
) -> Dict[str, int]:
    summary = {
        "paper_label_candidates": 0,
        "paper_label_called": 0,
        "paper_label_success": 0,
        "paper_label_failed": 0,
        "paper_label_skipped_not_enabled": 0,
        "paper_label_skipped_no_fulltext": 0,
        "paper_label_skipped_missing_file": 0,
        "paper_label_skipped_already_done": 0,
        "paper_label_skipped_over_limit": 0,
        "paper_label_prompt_tokens": 0,
        "paper_label_completion_tokens": 0,
        "paper_label_total_tokens": 0,
    }

    if not enabled:
        summary["paper_label_skipped_not_enabled"] = len(works)
        return summary

    openalex_ids = [doc.get("openalex_id") for doc in works if doc.get("openalex_id")]
    if not openalex_ids:
        return summary

    docs = list(
        collection.find(
            {"openalex_id": {"$in": openalex_ids}},
            {
                "openalex_id": 1,
                "pmc": 1,
                "paper_label": 1,
            },
        )
    )
    if not docs:
        return summary

    max_calls = max(0, max_items)
    call_count = 0
    llm_config: Optional[Dict[str, str]] = None

    for doc in docs:
        openalex_id = doc.get("openalex_id")
        if not openalex_id:
            continue

        pmc_info = doc.get("pmc") or {}
        if pmc_info.get("status") != "ok":
            summary["paper_label_skipped_no_fulltext"] += 1
            continue

        file_path = pmc_info.get("fulltext_json_path")
        if not file_path or not pathlib.Path(file_path).exists():
            summary["paper_label_skipped_missing_file"] += 1
            collection.update_one(
                {"openalex_id": openalex_id},
                {
                    "$set": {
                        "paper_label": {
                            "status": "missing_fulltext_file",
                            "source_json_path": file_path,
                            "labeled_at": utc_now_iso(),
                        }
                    }
                },
            )
            continue

        summary["paper_label_candidates"] += 1

        existing = doc.get("paper_label") or {}
        if not force_refresh and existing.get("status") == "ok":
            summary["paper_label_skipped_already_done"] += 1
            continue

        if call_count >= max_calls:
            summary["paper_label_skipped_over_limit"] += 1
            continue

        call_count += 1
        summary["paper_label_called"] += 1

        try:
            if llm_config is None:
                llm_config = load_qwen_config(llm_config_csv)

            with pathlib.Path(file_path).open("r", encoding="utf-8") as fp:
                fulltext_json = json.load(fp)

            llm_result = llm_label_fulltext_json(
                fulltext_json=fulltext_json,
                model=llm_model,
                config=llm_config,
                timeout=llm_timeout,
                max_chars=max_chars,
            )
            usage = llm_result.get("usage") or {}
            summary["paper_label_prompt_tokens"] += int(usage.get("prompt_tokens") or 0)
            summary["paper_label_completion_tokens"] += int(
                usage.get("completion_tokens") or 0
            )
            summary["paper_label_total_tokens"] += int(usage.get("total_tokens") or 0)
            summary["paper_label_success"] += 1

            collection.update_one(
                {"openalex_id": openalex_id},
                {
                    "$set": {
                        "paper_label": {
                            "status": "ok",
                            "model": llm_model,
                            "source_json_path": file_path,
                            "labels": llm_result["labels"],
                            "input_chars": llm_result["input_chars"],
                            "raw": llm_result["raw"],
                            "usage": usage,
                            "labeled_at": utc_now_iso(),
                        }
                    }
                },
            )
        except Exception as exc:
            summary["paper_label_failed"] += 1
            collection.update_one(
                {"openalex_id": openalex_id},
                {
                    "$set": {
                        "paper_label": {
                            "status": "failed",
                            "source_json_path": file_path,
                            "error": f"{type(exc).__name__}: {exc}",
                            "labeled_at": utc_now_iso(),
                        }
                    }
                },
            )
        finally:
            if wait_seconds > 0:
                time.sleep(wait_seconds)

    return summary


def run_pipeline(args: argparse.Namespace) -> Dict[str, int]:
    works = fetch_openalex_works(
        query=args.query,
        per_page=args.per_page,
        max_records=args.max_records,
        year_from=args.year_from,
        year_to=args.year_to,
        sort=args.sort,
        min_citations=args.min_citations,
    )
    print(f"[STEP1] OpenAlex fetched unique works: {len(works)}")

    openalex_ids = [w["openalex_id"] for w in works if w.get("openalex_id")]

    client, collection = get_mongo_collection(
        mongo_uri=args.mongo_uri,
        db_name=args.db_name,
        collection_name=args.collection_name,
    )
    try:
        upsert_summary = upsert_works(collection=collection, works=works)
        print(f"[STEP2] Mongo upsert summary: {upsert_summary}")

        mongo_works = load_works_from_mongo(collection=collection, openalex_ids=openalex_ids)
        print(f"[STEP3] Loaded from Mongo: {len(mongo_works)}")

        rank_list = [item.strip() for item in args.xr_rank_whitelist.split(",") if item.strip()]
        high_level_journal_set, xr_summary = load_high_level_journal_set(
            mongo_uri=args.mongo_uri,
            db_name=args.xr_db_name,
            collection_name=args.xr_collection_name,
            rank_whitelist=rank_list,
        )
        print(f"[STEP4] XR journal list summary: {xr_summary}")

        filtered_works, filter_summary = apply_target_filter(
            collection=collection,
            works=mongo_works,
            high_level_journals=high_level_journal_set,
            llm_enabled=args.enable_llm_judge,
            llm_max_calls=args.llm_max_calls,
            llm_model=args.llm_model,
            llm_config_csv=args.llm_config_csv,
            llm_timeout=args.llm_timeout,
        )
        print(f"[STEP5] Target filter summary: {filter_summary}")

        enrich_summary = enrich_fulltext_from_pmc(
            collection=collection,
            works=filtered_works,
            output_dir=pathlib.Path(args.output_dir),
            wait_seconds=args.wait_seconds,
            force_refresh=args.force_refresh,
        )
        print(f"[STEP6] PMC fulltext summary: {enrich_summary}")

        label_summary = evaluate_paper_labels(
            collection=collection,
            works=filtered_works,
            enabled=args.enable_paper_label,
            llm_model=args.llm_model,
            llm_config_csv=args.llm_config_csv,
            llm_timeout=args.llm_timeout,
            max_items=args.paper_label_max_items,
            max_chars=args.paper_label_max_chars,
            force_refresh=args.paper_label_force_refresh,
            wait_seconds=args.paper_label_wait_seconds,
        )
        print(f"[STEP7] Paper label summary: {label_summary}")
    finally:
        client.close()

    final_summary = {
        "fetched_unique": len(works),
        **upsert_summary,
        **xr_summary,
        **filter_summary,
        **enrich_summary,
        **label_summary,
    }
    return final_summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="OpenAlex -> MongoDB -> PMC fulltext JSON MVP pipeline"
    )
    parser.add_argument("--query", default=DEFAULT_QUERY)
    parser.add_argument("--per-page", type=int, default=DEFAULT_PER_PAGE)
    parser.add_argument("--max-records", type=int, default=DEFAULT_PER_PAGE)
    parser.add_argument("--year-from", type=int, default=DEFAULT_YEAR_FROM)
    parser.add_argument("--year-to", type=int, default=DEFAULT_YEAR_TO)
    parser.add_argument("--sort", default=DEFAULT_SORT)
    parser.add_argument("--min-citations", type=int, default=DEFAULT_MIN_CITATIONS)

    parser.add_argument("--mongo-uri", default=DEFAULT_MONGO_URI)
    parser.add_argument("--db-name", default=DEFAULT_DB_NAME)
    parser.add_argument("--collection-name", default=DEFAULT_COLLECTION_NAME)
    parser.add_argument("--runs-collection", default=DEFAULT_RUNS_COLLECTION)
    parser.add_argument("--xr-db-name", default="xr_scholar")
    parser.add_argument("--xr-collection-name", default="journals")
    parser.add_argument("--xr-rank-whitelist", default="1 \u533a,2 \u533a")

    parser.add_argument("--enable-llm-judge", action="store_true")
    parser.add_argument("--llm-max-calls", type=int, default=0)
    parser.add_argument("--llm-model", default="qwen3.6-plus")
    parser.add_argument("--llm-config-csv", default=str(DEFAULT_LLM_CONFIG_CSV))
    parser.add_argument("--llm-timeout", type=int, default=30)
    parser.add_argument("--enable-paper-label", action="store_true")
    parser.add_argument(
        "--paper-label-max-items",
        type=int,
        default=DEFAULT_PAPER_LABEL_MAX_ITEMS,
    )
    parser.add_argument(
        "--paper-label-max-chars",
        type=int,
        default=DEFAULT_PAPER_LABEL_MAX_CHARS,
    )
    parser.add_argument("--paper-label-force-refresh", action="store_true")
    parser.add_argument("--paper-label-wait-seconds", type=float, default=0.3)

    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--wait-seconds", type=float, default=0.5)
    parser.add_argument("--force-refresh", action="store_true")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    run_id = uuid.uuid4().hex[:12]
    started_at = utc_now_iso()
    status = "success"
    summary: Dict[str, Any] = {}
    error_message = ""

    try:
        summary = run_pipeline(args)
        print("\n=== FINAL SUMMARY ===")
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    except Exception as exc:
        status = "failed"
        error_message = str(exc)
        summary = {"error": error_message}
        raise
    finally:
        record_payload = {
            "run_id": run_id,
            "started_at": started_at,
            "ended_at": utc_now_iso(),
            "status": status,
            "params": vars(args),
            "summary": summary,
            "error": error_message,
        }
        try:
            record_pipeline_run(
                mongo_uri=args.mongo_uri,
                db_name=args.db_name,
                runs_collection=args.runs_collection,
                payload=record_payload,
            )
        except Exception as exc:
            print(f"[WARN] failed to write run log: {exc}")


if __name__ == "__main__":
    main()
