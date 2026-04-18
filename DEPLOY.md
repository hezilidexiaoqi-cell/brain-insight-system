# Railway Demo Deploy (Dashboard)

This folder is prepared for a simple demo deployment of the Streamlit dashboard.

## 1) Push to GitHub

Use this folder as your repo root:

`C:\7work\api_data_yzwl\openalex_pmc_mvp_railway_demo`

Before first push:

- check `.gitignore`
- do not commit local key files or generated `outputs/`

## 2) Create service on Railway

1. New Project -> Deploy from GitHub Repo
2. Choose this repository
3. In service settings, set **Start Command**:

```bash
streamlit run dashboard.py --server.address 0.0.0.0 --server.port $PORT --server.headless true
```

## 3) Set environment variables in Railway

At least set:

- `MONGO_URI`
- `MONGO_DB` (default `literature`)
- `MONGO_WORKS_COLLECTION` (default `openalex_works`)
- `MONGO_RUNS_COLLECTION` (default `openalex_pipeline_runs`)

Use `.env.example` as reference.

## 4) Verify after deploy

- Open Railway public URL
- Check metrics and table load
- Click one row in "LLM评估明细" and verify:
  - details panel updates
  - JSON download button works

## 5) Local run command (same behavior)

```bash
streamlit run dashboard.py --server.address 0.0.0.0 --server.port 8501 --server.headless true
```
