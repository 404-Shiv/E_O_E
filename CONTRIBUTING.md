# Contributing to Eye on Economy (EOE)

Thank you for contributing to **EOE** — an AI-powered financial intelligence, stock/mutual fund analysis, and fake-news detection platform.

## Project Layout

- `api.py` — Flask REST API serving news verification, live news, stocks, mutual funds, and ticker data.
- `src/` — News fetching, ML training, stock, and mutual fund engines.
- `frontend/` — React frontend.
- `models/` & `data/` — Local model artifacts and datasets.

## Guidelines

1. Branch from `main` (`feat/...`, `fix/...`, `docs/...`).
2. Never commit real API keys (`FINNHUB_API_KEY`, `NEWS_API_KEY`) or `.env` files.
3. Add timeouts and error handling for all external market/news HTTP calls.
4. Open a pull request describing what changed and how you tested it.
