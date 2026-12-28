import os
import requests
from datetime import datetime, timedelta
from dotenv import load_dotenv

load_dotenv()

FINN_KEY = os.getenv("FINNHUB_API_KEY")
NEWS_KEY = os.getenv("NEWS_API_KEY")
REQUEST_TIMEOUT_SECONDS = 10


def get_company_news_finnhub(symbol):
    if not FINN_KEY or not symbol:
        return []

    today = datetime.today()
    from_date = (today - timedelta(days=7)).strftime("%Y-%m-%d")
    to_date = today.strftime("%Y-%m-%d")

    url = "https://finnhub.io/api/v1/company-news"
    params = {
        "symbol": symbol,
        "from": from_date,
        "to": to_date,
        "token": FINN_KEY,
    }

    try:
        resp = requests.get(url, params=params, timeout=REQUEST_TIMEOUT_SECONDS)
        resp.raise_for_status()
        res = resp.json()
    except (requests.RequestException, ValueError):
        return []

    news_list = []
    if isinstance(res, list):
        for article in res[:10]:
            if not isinstance(article, dict):
                continue
            news_list.append({
                "title": article.get("headline"),
                "source": article.get("source"),
                "url": article.get("url"),
                "date": article.get("datetime"),
            })

    return news_list


def get_company_news_newsapi(company_name):
    if not NEWS_KEY or not company_name:
        return []

    url = "https://newsapi.org/v2/everything"
    params = {
        "q": company_name,
        "language": "en",
        "pageSize": 10,
        "apiKey": NEWS_KEY,
    }

    try:
        resp = requests.get(url, params=params, timeout=REQUEST_TIMEOUT_SECONDS)
        resp.raise_for_status()
        res = resp.json()
    except (requests.RequestException, ValueError):
        return []

    news_list = []
    for article in res.get("articles") or []:
        if not isinstance(article, dict):
            continue
        source_obj = article.get("source")
        source_name = source_obj.get("name") if isinstance(source_obj, dict) else "Unknown"
        news_list.append({
            "title": article.get("title"),
            "source": source_name or "Unknown",
            "url": article.get("url"),
            "date": article.get("publishedAt"),
        })

    return news_list


def get_live_company_news(company_input):
    """
    Main function called by frontend
    """
    cleaned = (company_input or "").strip()
    if not cleaned:
        return []

    # Try Finnhub first if input looks like stock symbol
    if cleaned.isupper() or "." in cleaned:
        news = get_company_news_finnhub(cleaned)
        if news:
            return news

    # Fallback to NewsAPI
    return get_company_news_newsapi(cleaned)
