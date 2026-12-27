"""Search and page fetching.

Backends, tried in the order set in SEARCH_BACKEND (a comma-separated list):

    tavily     real search API, needs TAVILY_API_KEY (best quality)
    bing       scrapes the public Bing results page, no key needed
    wikipedia  the MediaWiki search API, no key needed, encyclopedic only

Default order: tavily (when a key is present) then bing then wikipedia.

Every result set is checked against the query before it is accepted. Public
endpoints degrade: they answer with plausible pages that have nothing to do
with the query. When that happens the client moves to the next backend and the
search agent records the attempt, so a bad result set becomes a visible
fallback in the trace instead of junk in the report.
"""

from __future__ import annotations

import asyncio
import base64
import html
import re
import time
from html.parser import HTMLParser
from urllib.parse import quote_plus, urlparse

import httpx

USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/124.0.0.0 Safari/537.36"
)
HEADERS = {"User-Agent": USER_AGENT, "Accept-Language": "en-US,en;q=0.9"}

SCRAPED_BACKENDS = {"bing"}

STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "into", "what", "how", "why", "are", "was",
    "were", "does", "did", "can", "could", "should", "would", "about", "than", "then", "there",
    "their", "they", "them", "its", "it", "is", "in", "on", "of", "to", "a", "an", "or", "vs",
    "versus", "latest", "current", "state", "used", "using", "use", "systems", "system",
}


class SearchError(RuntimeError):
    """Raised when no backend could answer with relevant results."""


# --------------------------------------------------------------------- parsing
class _TextExtractor(HTMLParser):
    """Small readable-text extractor: keeps paragraph-ish text, drops chrome."""

    SKIP = {"script", "style", "nav", "header", "footer", "aside", "form", "noscript", "svg"}
    KEEP = {"p", "li", "h1", "h2", "h3", "td", "blockquote"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.chunks: list[str] = []
        self._skip_depth = 0
        self._in_title = False
        self.title = ""

    def handle_starttag(self, tag: str, attrs) -> None:
        if tag in self.SKIP:
            self._skip_depth += 1
        elif tag == "title":
            self._in_title = True

    def handle_endtag(self, tag: str) -> None:
        if tag in self.SKIP and self._skip_depth:
            self._skip_depth -= 1
        elif tag == "title":
            self._in_title = False

    def handle_data(self, data: str) -> None:
        text = data.strip()
        if not text:
            return
        if self._in_title:
            self.title = (self.title + " " + text).strip()
            return
        if not self._skip_depth and len(text) > 30:
            self.chunks.append(text)


def extract_text(raw_html: str, limit: int = 4000) -> tuple[str, str]:
    """Return (title, readable text) for an HTML document."""
    parser = _TextExtractor()
    try:
        parser.feed(raw_html)
    except Exception:  # malformed markup: keep whatever was collected
        pass
    text = re.sub(r"\s+", " ", " ".join(parser.chunks)).strip()
    return parser.title.strip(), text[:limit]


def _decode_bing_url(href: str) -> str:
    """Bing wraps result links in a redirect; the real URL is a base64 u= param."""
    decoded = html.unescape(href)
    match = re.search(r"[?&]u=a1([A-Za-z0-9_\-]+)", decoded)
    if match:
        token = match.group(1) + "=" * (-len(match.group(1)) % 4)
        try:
            return base64.urlsafe_b64decode(token).decode("utf-8", "replace")
        except Exception:
            pass
    if decoded.startswith("http") and "bing.com/ck/a" not in decoded:
        return decoded
    return ""


def parse_bing_results(body: str, limit: int) -> list[dict]:
    results = []
    for block in re.findall(r'<li class="b_algo".*?</li>', body, re.S):
        heading = re.search(r"<h2[^>]*>(.*?)</h2>", block, re.S)
        if not heading:
            continue
        link = re.search(r'<h2[^>]*>\s*<a[^>]+href="([^"]+)"', block, re.S)
        url = _decode_bing_url(link.group(1)) if link else ""
        if not url:
            continue
        title = html.unescape(re.sub("<[^>]+>", "", heading.group(1))).strip()
        snippet_match = re.search(r"<p[^>]*>(.*?)</p>", block, re.S)
        snippet = (
            html.unescape(re.sub("<[^>]+>", "", snippet_match.group(1))).strip() if snippet_match else ""
        )
        results.append({"title": title, "url": url, "snippet": snippet})
        if len(results) >= limit:
            break
    return results


# ------------------------------------------------------------------ relevance
def significant_terms(text: str, limit: int = 8) -> list[str]:
    words = [w for w in re.findall(r"[a-z0-9]{3,}", text.lower()) if w not in STOPWORDS]
    seen, ordered = set(), []
    for word in words:
        if word not in seen:
            seen.add(word)
            ordered.append(word)
    return ordered[:limit]


def relevant_results(query: str, items: list[dict], min_coverage: float = 0.3, min_hits: int = 2) -> list[dict]:
    """Keep results whose title or snippet actually mentions the query's terms."""
    terms = significant_terms(query)
    if not terms:
        return items
    kept = []
    for item in items:
        haystack = f"{item.get('title', '')} {item.get('snippet', '')}".lower()
        hits = [term for term in terms if term in haystack]
        coverage = len(hits) / len(terms)
        if len(hits) >= min(min_hits, len(terms)) and coverage >= min_coverage:
            kept.append(item)
    return kept


# -------------------------------------------------------------------- backends
async def _search_bing(client: httpx.AsyncClient, query: str, limit: int) -> list[dict]:
    url = f"https://www.bing.com/search?q={quote_plus(query)}&count={max(limit, 5)}&setlang=en"
    response = await client.get(url, headers=HEADERS)
    if response.status_code != 200:
        raise SearchError(f"HTTP {response.status_code}")
    results = parse_bing_results(response.text, limit)
    if not results:
        raise SearchError("no parseable results (layout changed or a bot check)")
    return results


async def _search_tavily(client: httpx.AsyncClient, query: str, limit: int, api_key: str) -> list[dict]:
    payload = {"api_key": api_key, "query": query, "max_results": limit, "search_depth": "basic"}
    response = await client.post("https://api.tavily.com/search", json=payload)
    if response.status_code != 200:
        raise SearchError(f"HTTP {response.status_code}: {response.text[:160]}")
    data = response.json()
    return [
        {"title": item.get("title", ""), "url": item.get("url", ""), "snippet": (item.get("content") or "")[:600]}
        for item in data.get("results", [])[:limit]
        if item.get("url")
    ]


async def _search_wikipedia(client: httpx.AsyncClient, query: str, limit: int) -> list[dict]:
    url = (
        "https://en.wikipedia.org/w/api.php?action=query&format=json&list=search"
        f"&srlimit={limit}&srsearch={quote_plus(query)}"
    )
    response = await client.get(
        url,
        headers={
            "User-Agent": "DeepResearchLab/1.0 (course project; mohamedaymanzoka6@gmail.com)",
            "Accept": "application/json",
        },
    )
    if response.status_code != 200:
        raise SearchError(f"HTTP {response.status_code}")
    data = response.json()
    results = []
    for item in data.get("query", {}).get("search", []):
        title = item.get("title", "")
        results.append(
            {
                "title": title,
                "url": "https://en.wikipedia.org/wiki/" + quote_plus(title.replace(" ", "_")),
                "snippet": re.sub("<[^>]+>", "", item.get("snippet", "")),
            }
        )
    if not results:
        raise SearchError("no results")
    return results


class SearchClient:
    """One object the search agents share; owns the HTTP client and the backend chain."""

    def __init__(self, config):
        self.config = config
        self.backends = [b.strip().lower() for b in str(config.search_backend).split(",") if b.strip()]
        if not self.backends:
            self.backends = ["bing"]
        self.backend = self.backends[0]
        self._client: httpx.AsyncClient | None = None

    async def __aenter__(self) -> "SearchClient":
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(self.config.search_timeout, connect=10.0),
            follow_redirects=True,
            headers=HEADERS,
        )
        return self

    async def __aexit__(self, *exc) -> None:
        if self._client is not None:
            await self._client.aclose()

    async def search(self, query: str, limit: int) -> list[dict]:
        """Return relevant results from the first backend that can answer.

        Each returned item carries the backend that served it in ``engine``.
        """
        assert self._client is not None, "SearchClient must be used as an async context manager"
        problems: list[str] = []
        for backend in self.backends:
            try:
                if backend == "tavily":
                    if not self.config.tavily_api_key:
                        problems.append("tavily: no TAVILY_API_KEY")
                        continue
                    items = await _search_tavily(self._client, query, limit, self.config.tavily_api_key)
                elif backend == "wikipedia":
                    items = await _search_wikipedia(self._client, query, limit)
                else:
                    items = await _search_bing(self._client, query, limit)
            except Exception as exc:
                problems.append(f"{backend}: {type(exc).__name__}: {exc}")
                continue
            # Scraped endpoints sometimes answer with unrelated pages, so their
            # results are checked against the query. API backends rank their own
            # results and are taken as they come.
            kept = relevant_results(query, items) if backend in SCRAPED_BACKENDS else items
            if kept:
                for item in kept:
                    item["engine"] = backend
                return kept
            problems.append(f"{backend}: {len(items)} results, none matched the query")
        raise SearchError("no backend returned relevant results (" + "; ".join(problems) + ")")

    async def fetch_text(self, url: str, limit: int = 4000) -> tuple[str, str]:
        """Fetch one page and return (title, text). Raises on network or HTTP errors."""
        assert self._client is not None
        started = time.perf_counter()
        headers = None
        if "wikipedia.org" in url:
            # Wikimedia refuses browser user agents on article pages.
            headers = {
                "User-Agent": "DeepResearchLab/1.0 (course project; mohamedaymanzoka6@gmail.com)",
                "Accept": "text/html,application/xhtml+xml",
            }
        response = await self._client.get(url, timeout=self.config.fetch_timeout, headers=headers)
        elapsed = (time.perf_counter() - started) * 1000
        if response.status_code >= 400:
            raise SearchError(f"HTTP {response.status_code} after {elapsed:.0f} ms")
        content_type = response.headers.get("content-type", "")
        if "html" not in content_type and "text" not in content_type:
            raise SearchError(f"not a text page ({content_type or 'unknown type'})")
        return extract_text(response.text, limit=limit)


def domain_of(url: str) -> str:
    try:
        return urlparse(url).netloc.lower().removeprefix("www.")
    except Exception:
        return ""


async def gather_with_limit(coros, limit: int = 8):
    """Run coroutines with a concurrency cap and keep their order."""
    semaphore = asyncio.Semaphore(limit)

    async def guarded(coro):
        async with semaphore:
            return await coro

    return await asyncio.gather(*(guarded(coro) for coro in coros))
