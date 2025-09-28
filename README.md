# NexDose Drug Discovery Toolkit

This repository contains a Streamlit-based application for drug discovery workflows. The recommended app entry point is `DGT/neuthera_fixed.py`, which uses MongoDB for data storage and does not require Google Gemini.

## Quick Start (Local)

- Create a Python venv and install dependencies:

```
python -m venv venv
venv\Scripts\activate
pip install -r DGT/requirements.txt
```

- Set environment variables (or create `DGT/.env`):

```
MONGO_URI=mongodb://localhost:27017/
MONGO_DB=drug_discovery
```

- Seed sample data (optional):

```
python DGT/seed_mongo.py
```

- Run the app locally:

```
venv\Scripts\python -m streamlit run DGT\neuthera_fixed.py
```

Open the URL printed in the terminal (e.g., `http://localhost:8506/` if you set a custom port).

## Deploy via GitHub + Streamlit Cloud

1. Push this repo to GitHub (see commands below).
2. In Streamlit Cloud, create a new app and select your GitHub repo.
3. Set the app file path to `DGT/neuthera_fixed.py`.
4. Configure Secrets (Manage App → Secrets) with at least:

```
MONGO_URI="your-mongodb-uri"
MONGO_DB="drug_discovery"
```

5. Deploy. Streamlit Cloud will install from `DGT/requirements.txt` automatically.

Notes:
- Ports are managed by Streamlit Cloud; you do not need to set `--server.port`.
- If you use MongoDB Atlas, ensure network access allows connections from Streamlit Cloud.

## Repository Structure

- `DGT/neuthera_fixed.py`: Main UI entry (stable version).
- `DGT/seed_mongo.py`: Minimal seeding script for local testing.
- `DGT/requirements.txt`: Dependencies used by the app.
- `DGT/.streamlit/config.toml`: Optional Streamlit config.
- `DGT/db.py`, `DGT/tools.py`, `DGT/utils.py`: Backend utilities and DB access.

## GitHub Push Commands

Run these from the repo root after initializing git:

```
git remote add origin https://github.com/<your-username>/<your-repo>.git
git branch -M main
git push -u origin main
```

Replace `<your-username>` and `<your-repo>` with your GitHub details.