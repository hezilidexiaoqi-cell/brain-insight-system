# OpenAlex + PMC MVP

This folder provides a complete MVP pipeline:

1. Query papers from OpenAlex (default around 30).
2. Store papers into MongoDB (deduplicated by `openalex_id`).
3. Read papers back from MongoDB.
4. Target-fit filtering node (between metadata and fulltext):
   - journal dimension: check whether the source journal is in high-level list from local `xr_scholar` MongoDB.
   - optional LLM dimension: for journal-unmatched papers, use Qwen to judge relevance.
5. For each passed paper:
   - get DOI,
   - convert DOI to PMCID/PMID via PMC ID Converter,
   - fetch full-text JSON via PMC BioC API.
6. Save full-text JSON files locally.
7. Optional LLM paper-label node:
   - read full-text JSON,
   - extract article content/text,
   - write structured labels back to MongoDB.

## Files

- `pipeline.py`: end-to-end runnable script.
- `requirements.txt`: Python dependencies.
- `outputs/pmc_fulltext/`: generated full-text JSON files.

## Fulltext JSON naming

- Preferred: `doi_<safe-doi>.json`
- Fallback (if DOI missing/invalid): `<OpenAlexWorkId>__<PMCID_or_PMID>.json`

## Install

```powershell
pip install -r requirements.txt
```

## Run

```powershell
python pipeline.py
```

## Visual dashboard

```powershell
streamlit run dashboard.py
```

Dashboard default data source:

- MongoDB: `literature.openalex_works`
- Run logs: `literature.openalex_pipeline_runs`
- Fulltext folder: `outputs/pmc_fulltext`

## Deploy (GitHub + Railway)

This project can be deployed as a dashboard demo on Railway.

1. Push this folder to GitHub.
2. In Railway, set Start Command:

```bash
streamlit run dashboard.py --server.address 0.0.0.0 --server.port $PORT --server.headless true
```

3. Configure environment variables:

- `MONGO_URI`
- `MONGO_DB` (optional, default `literature`)
- `MONGO_WORKS_COLLECTION` (optional, default `openalex_works`)
- `MONGO_RUNS_COLLECTION` (optional, default `openalex_pipeline_runs`)

See `DEPLOY.md` and `.env.example` for details.

## Optional arguments

```powershell
python pipeline.py `
  --per-page 30 `
  --year-from 2021 `
  --year-to 2026 `
  --db-name literature `
  --collection-name openalex_works `
  --xr-db-name xr_scholar `
  --xr-collection-name journals `
  --xr-rank-whitelist "1 区,2 区" `
  --output-dir .\outputs\pmc_fulltext `
  --wait-seconds 0.5 `
  --force-refresh
```

### Optional LLM judge (save tokens by default)

- Default is disabled (`--llm-max-calls 0`).
- To enable low-cost fallback only:

```powershell
python pipeline.py `
  --enable-llm-judge `
  --llm-max-calls 3 `
  --llm-config-csv "..\默认业务空间-apiKey-4507158.csv"
```

### Optional LLM label (from fulltext JSON)

- Default is disabled (`--enable-paper-label` not set).
- For small-batch validation:

```powershell
python pipeline.py `
  --enable-paper-label `
  --paper-label-max-items 30 `
  --paper-label-max-chars 12000 `
  --paper-label-wait-seconds 0.3 `
  --llm-config-csv "..\默认业务空间-apiKey-4507158.csv"
```

## Default query strategy

```text
"cognitive neuroscience" neuroimaging "functional brain connectivity" "brain network" fMRI
```

## MongoDB fields

Each paper document includes OpenAlex metadata and a `pmc` field:

- `target_filter.final_pass`: whether the paper passes the target-fit node.
- `target_filter.journal_in_high_level_list`: journal-list match result.
- `target_filter.llm`: optional LLM decision metadata (`used/decision/reason`).

- `pmc.status`: `ok`, `missing_doi`, `no_pmc_mapping`, `idconv_failed`, or `bioc_failed`
- `pmc.article_id`: PMCID/PMID when available
- `pmc.fulltext_json_path`: local saved JSON path when status is `ok`
- `paper_label.status`: `ok`, `failed`, or `missing_fulltext_file`
- `paper_label.labels`: LLM labels (`主题角色/业务用途/适用场景/内容优先级/置信度/标签理由`)
- `paper_label.usage`: prompt/completion/total token usage
