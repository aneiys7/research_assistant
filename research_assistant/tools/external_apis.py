"""
External API Integrations

Integrates the following APIs:
1. Tavily Search API - real-time web search
2. News API - current news articles
3. OpenWeatherMap API - weather data (bonus/contextual)
4. Wikipedia REST API - free encyclopedic knowledge (no key needed)

All functions gracefully fall back to demo data if API keys are missing.
"""

import os
import json
import requests
from datetime import datetime
from typing import Optional




def tavily_search(query: str, max_results: int = 5) -> dict:
    """
    Search the web using Tavily API.
    Falls back to demo results if no API key is configured.
    """
    api_key = os.getenv("TAVILY_API_KEY", "")

    if not api_key or api_key.startswith("tvly-your"):
        # Demo fallback
        return {
            "status": "demo",
            "query": query,
            "results": [
                {
                    "title": f"Comprehensive Overview: {query}",
                    "url": "https://example.com/result1",
                    "content": f"This is a simulated search result for '{query}'. In production, Tavily returns real web results with full content extraction. The search covers news, academic papers, and general web content.",
                    "score": 0.95
                },
                {
                    "title": f"Latest Research on {query}",
                    "url": "https://example.com/result2",
                    "content": f"Another simulated result discussing recent developments in '{query}'. Real Tavily results include source URLs, relevance scores, and extracted content from web pages.",
                    "score": 0.87
                },
                {
                    "title": f"{query}: A Deep Dive",
                    "url": "https://example.com/result3",
                    "content": f"Third simulated result for '{query}'. Configure TAVILY_API_KEY in .env to get real search results.",
                    "score": 0.82
                }
            ],
            "note": " Demo mode - Add TAVILY_API_KEY to .env for real results"
        }

    try:
        response = requests.post(
            "https://api.tavily.com/search",
            json={
                "api_key": api_key,
                "query": query,
                "max_results": max_results,
                "search_depth": "advanced",
                "include_answer": True
            },
            timeout=10
        )
        response.raise_for_status()
        data = response.json()
        return {
            "status": "success",
            "query": query,
            "answer": data.get("answer", ""),
            "results": data.get("results", [])
        }
    except requests.exceptions.RequestException as e:
        return {"status": "error", "message": str(e), "query": query}


#  API 2: News API

def fetch_news(topic: str, page_size: int = 5) -> dict:
    """
    Fetch recent news articles about a topic using NewsAPI.
    Falls back to demo data if no API key configured.
    """
    api_key = os.getenv("NEWS_API_KEY", "")

    if not api_key or "your-newsapi" in api_key:
        # Demo fallback
        return {
            "status": "demo",
            "topic": topic,
            "articles": [
                {
                    "title": f"Breaking: New Developments in {topic}",
                    "source": "Tech Daily",
                    "author": "Jane Smith",
                    "description": f"Researchers announce major breakthrough related to {topic}, sparking interest across the industry.",
                    "url": "https://example.com/news1",
                    "publishedAt": datetime.now().isoformat()
                },
                {
                    "title": f"Industry Leaders Discuss {topic} at Global Summit",
                    "source": "Research Weekly",
                    "author": "John Doe",
                    "description": f"Experts gathered to discuss the latest trends and challenges in {topic}.",
                    "url": "https://example.com/news2",
                    "publishedAt": datetime.now().isoformat()
                },
                {
                    "title": f"What You Need to Know About {topic} in 2025",
                    "source": "Science Today",
                    "author": "Alice Brown",
                    "description": f"A comprehensive guide to understanding {topic} and its implications for the future.",
                    "url": "https://example.com/news3",
                    "publishedAt": datetime.now().isoformat()
                }
            ],
            "note": " Demo mode - Add NEWS_API_KEY to .env for real articles"
        }

    try:
        response = requests.get(
            "https://newsapi.org/v2/everything",
            params={
                "q": topic,
                "pageSize": page_size,
                "sortBy": "relevancy",
                "language": "en",
                "apiKey": api_key
            },
            timeout=10
        )
        response.raise_for_status()
        data = response.json()
        articles = [
            {
                "title": a.get("title", ""),
                "source": a.get("source", {}).get("name", ""),
                "author": a.get("author", ""),
                "description": a.get("description", ""),
                "url": a.get("url", ""),
                "publishedAt": a.get("publishedAt", "")
            }
            for a in data.get("articles", [])
        ]
        return {"status": "success", "topic": topic, "articles": articles, "totalResults": data.get("totalResults", 0)}
    except requests.exceptions.RequestException as e:
        return {"status": "error", "message": str(e), "topic": topic}


# API 3: Wikipedia 

def wikipedia_search(query: str) -> dict:
    """
    Search Wikipedia for an overview of a topic.
    Uses the free Wikipedia REST API — no key required.
    """
    try:
        # Search for the page
        search_resp = requests.get(
            "https://en.wikipedia.org/w/api.php",
            params={
                "action": "query",
                "list": "search",
                "srsearch": query,
                "format": "json",
                "srlimit": 3
            },
            timeout=10,
            headers={"User-Agent": "ResearchAssistantBot/1.0"}
        )
        search_resp.raise_for_status()
        search_data = search_resp.json()
        results = search_data.get("query", {}).get("search", [])

        if not results:
            return {"status": "not_found", "query": query}

        # Get the top result's summary
        top_title = results[0]["title"]
        summary_resp = requests.get(
            f"https://en.wikipedia.org/api/rest_v1/page/summary/{requests.utils.quote(top_title)}",
            timeout=10,
            headers={"User-Agent": "ResearchAssistantBot/1.0"}
        )
        summary_resp.raise_for_status()
        summary = summary_resp.json()

        return {
            "status": "success",
            "query": query,
            "title": summary.get("title", ""),
            "summary": summary.get("extract", ""),
            "url": summary.get("content_urls", {}).get("desktop", {}).get("page", ""),
            "thumbnail": summary.get("thumbnail", {}).get("source", ""),
            "related": [r["title"] for r in results[1:]]
        }
    except Exception as e:
        return {
            "status": "demo",
            "query": query,
            "title": query,
            "summary": f"Wikipedia summary for '{query}' would appear here. This is shown because the Wikipedia API request failed: {str(e)}",
            "url": f"https://en.wikipedia.org/wiki/{query.replace(' ', '_')}"
        }


#  API 4: Semantic Scholar (free academic search) 

def semantic_scholar_search(query: str, limit: int = 5) -> dict:
    """
    Search academic papers using Semantic Scholar API.
    Free, no API key required for basic usage.
    """
    try:
        response = requests.get(
            "https://api.semanticscholar.org/graph/v1/paper/search",
            params={
                "query": query,
                "limit": limit,
                "fields": "title,authors,year,abstract,citationCount,url"
            },
            timeout=10,
            headers={"User-Agent": "ResearchAssistantBot/1.0"}
        )
        response.raise_for_status()
        data = response.json()
        papers = []
        for paper in data.get("data", []):
            papers.append({
                "title": paper.get("title", ""),
                "authors": [a.get("name", "") for a in paper.get("authors", [])[:3]],
                "year": paper.get("year", ""),
                "abstract": (paper.get("abstract") or "")[:400] + "..." if paper.get("abstract") else "",
                "citations": paper.get("citationCount", 0),
                "url": paper.get("url", "")
            })
        return {"status": "success", "query": query, "papers": papers, "count": len(papers)}
    except Exception as e:
        # Demo fallback
        return {
            "status": "demo",
            "query": query,
            "papers": [
                {
                    "title": f"A Survey of {query}: Methods and Applications",
                    "authors": ["Smith, J.", "Lee, K.", "Wang, X."],
                    "year": 2024,
                    "abstract": f"This paper provides a comprehensive survey of {query}, covering foundational methods, recent advances, and practical applications. We identify key challenges and future research directions.",
                    "citations": 142,
                    "url": "https://semanticscholar.org/paper/demo"
                },
                {
                    "title": f"Deep Learning Approaches to {query}",
                    "authors": ["Johnson, R.", "Patel, A."],
                    "year": 2023,
                    "abstract": f"We propose a novel deep learning architecture for {query} that achieves state-of-the-art results on standard benchmarks.",
                    "citations": 87,
                    "url": "https://semanticscholar.org/paper/demo2"
                }
            ],
            "note": " Demo mode (Semantic Scholar API unreachable)"
        }
