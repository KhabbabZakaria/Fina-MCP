"""Market news from NewsAPI and Reddit, fetched so that one source failing is survivable.

Same policy as FinanceAiAgent's sources.py:
  * timeout     every outbound call is bounded, connect and read separately
  * retry       once, and only on transient failures; a 401 fails the same way twice
  * parallel    both sources at once, so the wait is the slower one, not the sum
  * provenance  the result names the sources that contributed, because a
                degraded answer that looks complete is worse than an error

Reported news (NewsAPI) and retail chatter (Reddit) are kept in separate,
labelled sections: a popular post is an opinion, not a fact.
"""
import html
import logging
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable

import praw
import prawcore
import requests
import yfinance as yf
from dotenv import load_dotenv

from helpers import Analysis

logger = logging.getLogger("fina.news")

# (connect, read). A source that will not answer the handshake is down; reads
# get longer because these APIs are genuinely slow sometimes.
DEFAULT_TIMEOUT = (3.05, 8.0)
RETRYABLE_STATUS = {408, 425, 429, 500, 502, 503, 504}
MAX_ATTEMPTS = 2
BACKOFF_SECONDS = 0.5

NEWSAPI_URL = "https://newsapi.org/v2/everything"
NEWS_DAYS = 7
# The free plan indexes few articles per company, so one company gets a wider
# window. Every headline shows its age, so older items are easy to weigh.
COMPANY_NEWS_DAYS = 14
# NewsAPI's free plan serves articles about a day late; flag headlines older than this.
STALE_AFTER = timedelta(hours=12)
# Restricting to financial outlets is what makes a broad query return market
# news rather than politics and lifestyle pieces that mention "stocks".
FINANCE_DOMAINS = (
    "reuters.com", "bloomberg.com", "cnbc.com", "wsj.com", "ft.com", "marketwatch.com",
    "finance.yahoo.com", "barrons.com", "investors.com", "businessinsider.com",
    "apnews.com", "forbes.com", "axios.com", "fool.com",
)
# Shopping and product-review sections of those outlets (Business Insider's
# /guides/, CNBC Select, Forbes Vetted). Matched on the URL, because their
# headlines ("Apple TV Black Friday deal") look like company news to a search.
SHOPPING_PATH = re.compile(r"/(?:guides|select|vetted|shopping|coupons|deals)/")
MARKET_QUERY = ('stocks OR "stock market" OR "Wall Street" OR "Federal Reserve" '
                'OR "Treasury yields" OR inflation OR earnings')
DEFAULT_SUBREDDITS = ("stocks", "investing", "StockMarket", "wallstreetbets", "Economics")

# A topic shaped like a symbol: AAPL, BRK-B, BTC-USD, RELIANCE.NS.
TICKER_RE = re.compile(r"[A-Z]{1,5}(?:-[A-Z]{1,4})?|[A-Z0-9]{1,12}\.[A-Z]{1,3}")
# Upper-case market themes that are also real symbols (AI is C3.ai, IPO an ETF).
# They are searched as themes, never resolved to a company.
MACRO_TERMS = {"AI", "IPO", "CPI", "PPI", "PCE", "GDP", "FED", "FOMC", "ECB", "BOJ", "OPEC",
               "ETF", "EV", "SEC", "NFP", "USD", "EUR", "GBP", "JPY"}


def _load_env() -> None:
    """Load the nearest .env at or above this file, wherever the process was started.

    MCP clients launch servers from arbitrary working directories, so a
    cwd-based lookup would miss it. Variables already set in the environment win.
    """
    here = Path(__file__).resolve().parent
    for directory in (here, *here.parents):
        if (directory / ".env").is_file():
            load_dotenv(directory / ".env")
            return


_load_env()


class SourceError(Exception):
    """A source refused. `status` lets the retry policy tell a 429 from a 401."""

    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status

    @property
    def retryable(self) -> bool:
        return self.status in RETRYABLE_STATUS


@dataclass
class NewsItem:
    title: str
    source: str                   # outlet name, or r/<subreddit>
    url: str
    published: datetime | None    # UTC
    summary: str = ""
    score: int | None = None      # Reddit upvotes
    comments: int | None = None   # Reddit comment count

    def to_dict(self) -> dict:
        d = asdict(self)
        d["published"] = self.published.isoformat() if self.published else None
        return d


@dataclass
class SourceResult:
    name: str
    items: list[NewsItem] = field(default_factory=list)
    ok: bool = True
    error: str | None = None
    latency_ms: int = 0
    attempts: int = 1

    @property
    def usable(self) -> bool:
        return self.ok and bool(self.items)

    def to_dict(self) -> dict:
        return {"name": self.name, "ok": self.ok, "count": len(self.items), "error": self.error,
                "latency_ms": self.latency_ms, "attempts": self.attempts}


class MarketNews:
    """Market-wide news from financial outlets, plus what retail investors are discussing.

    Credentials default to NEWSAPI_KEY, REDDIT_CLIENT_ID, REDDIT_CLIENT_SECRET
    and REDDIT_USER_AGENT from the environment (.env). A missing credential
    disables that source only; the other still answers.

        news = MarketNews()
        print(news.digest())                 # general market
        print(news.digest("oil"))            # a theme: oil, inflation, AI chips...
        print(news.digest("NVDA"))           # a stock: searched by symbol and company name
        news.digest().facts                  # the same, as JSON-safe data
    """

    def __init__(self, newsapi_key: str | None = None, reddit_client_id: str | None = None,
                 reddit_client_secret: str | None = None, reddit_user_agent: str | None = None,
                 subreddits=DEFAULT_SUBREDDITS, domains=FINANCE_DOMAINS, timeout=DEFAULT_TIMEOUT):
        # None means "use the environment"; an explicit "" disables that source.
        self.newsapi_key = _or_env(newsapi_key, "NEWSAPI_KEY")
        self.reddit_client_id = _or_env(reddit_client_id, "REDDIT_CLIENT_ID")
        self.reddit_client_secret = _or_env(reddit_client_secret, "REDDIT_CLIENT_SECRET")
        self.reddit_user_agent = _or_env(reddit_user_agent, "REDDIT_USER_AGENT") or "fina-mcp/0.1"
        self.subreddits = tuple(subreddits)
        self.domains = tuple(domains)
        self.timeout = timeout

    def headlines(self, topic: str | None = None, limit: int = 8,
                  days: int | None = None) -> list[NewsItem]:
        """Newest reported news from financial outlets. Raises SourceError on failure."""
        return self._headlines(search_terms(topic), limit, days)

    def discussions(self, topic: str | None = None, limit: int = 8) -> list[NewsItem]:
        """Hot posts from market subreddits, or this week's posts matching `topic`."""
        return self._discussions(search_terms(topic), limit)

    def digest(self, topic: str | None = None, limit: int = 8) -> Analysis:
        """Headlines and Reddit discussion together, formatted, with provenance.

        Never raises for a source failure: each source is guarded, and the
        result says which ones contributed.
        """
        topic = topic.strip() if topic and topic.strip() else None
        terms = search_terms(topic)   # once, so both sources share one symbol lookup
        news, chatter = _gather([
            ("NewsAPI", lambda: self._headlines(terms, limit)),
            ("Reddit", lambda: self._discussions(terms, limit)),
        ])
        now = datetime.now(timezone.utc)
        facts = {
            "kind": "market_news",
            "topic": topic,
            "company": terms.company,
            "search": {"newsapi": terms.newsapi, "reddit": terms.reddit},
            "fetched_at": now.isoformat(),
            "headlines": [i.to_dict() for i in news.items],
            "discussions": [i.to_dict() for i in chatter.items],
            "sources": [r.to_dict() for r in (news, chatter)],
            "provenance": _provenance([news, chatter]),
        }
        return Analysis(_render(topic, terms, news, chatter, self.subreddits, now), facts)

    def _headlines(self, terms: "SearchTerms", limit: int, days: int | None = None) -> list[NewsItem]:
        if not self.newsapi_key:
            raise SourceError("NEWSAPI_KEY is not set")
        if days is None:
            days = COMPANY_NEWS_DAYS if terms.company else NEWS_DAYS
        since = datetime.now(timezone.utc) - timedelta(days=days)
        params = {
            "q": terms.newsapi or MARKET_QUERY,
            "searchIn": "title,description",
            "language": "en",
            "sortBy": "publishedAt",
            "from": since.strftime("%Y-%m-%dT%H:%M:%S"),
            "pageSize": min(100, limit * 3),   # headroom for removed and duplicate articles
        }
        items = self._newsapi(params | {"domains": ",".join(self.domains)}) if self.domains else []
        if not items:
            # A niche topic the financial outlets have not covered: widen to all outlets, once.
            items = self._newsapi(params)
        return _dedupe(items)[:limit]

    def _discussions(self, terms: "SearchTerms", limit: int) -> list[NewsItem]:
        if not (self.reddit_client_id and self.reddit_client_secret):
            raise SourceError("REDDIT_CLIENT_ID / REDDIT_CLIENT_SECRET are not set")
        # A fresh client per call: PRAW is not thread-safe, and digest() runs
        # this on a worker thread.
        reddit = praw.Reddit(client_id=self.reddit_client_id,
                             client_secret=self.reddit_client_secret,
                             user_agent=self.reddit_user_agent,
                             timeout=self.timeout[1], check_for_updates=False)
        reddit.read_only = True
        subs = reddit.subreddit("+".join(self.subreddits))
        posts = (subs.search(terms.reddit, sort="relevance", time_filter="week", limit=limit * 2)
                 if terms.reddit else subs.hot(limit=limit * 2))

        items = []
        for post in posts:
            if post.stickied:   # pinned rules and daily threads, not discussion of the day
                continue
            items.append(NewsItem(
                title=post.title.strip(),
                source=f"r/{post.subreddit.display_name}",
                url=f"https://www.reddit.com{post.permalink}",
                published=datetime.fromtimestamp(post.created_utc, tz=timezone.utc),
                summary=_clean(post.selftext, 280),
                score=int(post.score),
                comments=int(post.num_comments),
            ))
        # The same story is often cross-posted to several of these subreddits.
        return _dedupe(items)[:limit]

    def _newsapi(self, params: dict) -> list[NewsItem]:
        # The key goes in a header, not the query string, so it never appears
        # in an exception message or log line that quotes the URL.
        r = requests.get(NEWSAPI_URL, params=params, headers={"X-Api-Key": self.newsapi_key},
                         timeout=self.timeout)
        if r.status_code != 200:
            try:
                message = r.json().get("message", "")
            except ValueError:
                message = r.text[:200]
            raise SourceError(f"NewsAPI {r.status_code}: {message}", status=r.status_code)

        items = []
        for a in r.json().get("articles", []):
            title = (a.get("title") or "").strip()
            url = a.get("url") or ""
            if (not title or title == "[Removed]" or not _is_latin_script(title)
                    or SHOPPING_PATH.search(url)):
                continue
            source = (a.get("source") or {}).get("name") or "Unknown"
            if title.endswith(f" - {source}"):
                title = title[: -len(source) - 3]
            items.append(NewsItem(title=title, source=source, url=url,
                                  published=_parse_time(a.get("publishedAt")),
                                  summary=_clean(a.get("description"), 280)))
        return items


# --- search terms ------------------------------------------------------------

@dataclass(frozen=True)
class SearchTerms:
    newsapi: str | None = None    # None: the general market query
    reddit: str | None = None     # None: hot posts instead of a search
    company: str | None = None    # set when the topic was resolved as a stock symbol


def search_terms(topic: str | None) -> SearchTerms:
    """What to search each source for.

    Outlets write "Apple", not "AAPL", so a stock symbol on its own misses
    most coverage and pulls in pages that merely list tickers. A symbol is
    searched together with its company name -- on Reddit in titles only,
    because full-text matches there are mostly posts mentioning the company
    in passing. Anything that is not a listed stock or crypto symbol is
    searched as given.
    """
    topic = (topic or "").strip()
    if not topic:
        return SearchTerms()
    resolved = _company_for(topic.lstrip("$"))
    if not resolved:
        return SearchTerms(newsapi=topic, reddit=topic)
    symbol, name = resolved
    # Short tickers are ordinary words (T, F, ON, IT): search those by name only.
    with_symbol = re.fullmatch(r"[A-Z]{3,5}", symbol) is not None
    return SearchTerms(
        newsapi=f'{symbol} OR "{name}"' if with_symbol else f'"{name}"',
        reddit=f'title:{symbol} OR title:"{name}"' if with_symbol else f'title:"{name}"',
        company=name,
    )


_COMPANY_CACHE: dict[str, tuple[str, str] | None] = {}


def _company_for(symbol: str) -> tuple[str, str] | None:
    """(symbol to search, company name) when `symbol` is a listed stock or crypto."""
    if symbol in MACRO_TERMS or not TICKER_RE.fullmatch(symbol):
        return None
    if symbol not in _COMPANY_CACHE:
        try:
            _COMPANY_CACHE[symbol] = _lookup_company(symbol)
        except Exception as e:  # noqa: BLE001 - a failed lookup only means "search as given"
            logger.warning("Could not look up %s: %s", symbol, e)
            return None         # not cached, so the next call tries again
    return _COMPANY_CACHE[symbol]


def _lookup_company(symbol: str) -> tuple[str, str] | None:
    ticker = yf.Ticker(symbol)
    if ticker.history(period="5d").empty:
        return None
    meta = ticker.history_metadata or {}
    name = meta.get("longName") or meta.get("shortName")
    if not name:
        return None
    kind = meta.get("instrumentType")
    if kind == "EQUITY":
        return symbol.split(".")[0].split("-")[0], _short_company_name(name)
    if kind == "CRYPTOCURRENCY":   # "BTC-USD", "Bitcoin USD" -> "BTC", "Bitcoin"
        return symbol.split("-")[0], re.sub(r"\s+[A-Z]{3}$", "", name)
    # ETFs and indices: their fund names are not how anyone writes about them.
    return None


_LEGAL_SUFFIX = re.compile(
    r"(?:,?\s+(?:Inc|Incorporated|Corp|Corporation|Company|Co|Ltd|Limited|plc|N\.?V|S\.?A|SE|AG"
    r"|Holdings?|Group)\.?|\s*&\s*Co\.?|\s+\(The\)|\.com)$",
    re.IGNORECASE,
)


def _short_company_name(name: str) -> str:
    """'The Goldman Sachs Group, Inc.' -> 'Goldman Sachs': the form outlets write."""
    name = re.sub(r"^The\s+", "", name.strip())
    while (shorter := _LEGAL_SUFFIX.sub("", name).strip()) and shorter != name:
        name = shorter
    return name.replace('"', "")


def _is_latin_script(text: str) -> bool:
    """True when the letters are mostly Latin script.

    NewsAPI's language filter goes by source, so a source tagged English can
    still publish a Chinese or Japanese headline.
    """
    letters = [c for c in text if c.isalpha()]
    return not letters or sum(c < "ɐ" for c in letters) / len(letters) >= 0.8


# --- fetching policy -------------------------------------------------------

def _is_transient(exc: Exception) -> bool:
    if isinstance(exc, SourceError):
        return exc.retryable
    # A socket that timed out or never connected is worth one more go.
    if isinstance(exc, (requests.Timeout, requests.ConnectionError,
                        prawcore.exceptions.RequestException)):
        return True
    status = getattr(getattr(exc, "response", None), "status_code", None)
    return status in RETRYABLE_STATUS


def _fetch_one(name: str, fn: Callable[[], list[NewsItem]]) -> SourceResult:
    """Call one source, absorbing every failure into the result."""
    started = time.monotonic()
    last: Exception | None = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            items = fn() or []
            return SourceResult(name, list(items), True, None,
                                int((time.monotonic() - started) * 1000), attempt)
        except Exception as e:  # noqa: BLE001 - one source must not take the digest down
            last = e
            if attempt < MAX_ATTEMPTS and _is_transient(e):
                logger.warning("%s failed (%s), retrying", name, e)
                time.sleep(BACKOFF_SECONDS)
                continue
            break
    logger.warning("%s unavailable: %s: %s", name, type(last).__name__, last)
    return SourceResult(name, [], False, f"{type(last).__name__}: {last}",
                        int((time.monotonic() - started) * 1000), attempt)


def _gather(tasks: list[tuple[str, Callable]]) -> list[SourceResult]:
    """Run `[(name, callable), ...]` concurrently; results keep the input order."""
    with ThreadPoolExecutor(max_workers=len(tasks)) as pool:
        return list(pool.map(lambda t: _fetch_one(*t), tasks))


def _provenance(results: list[SourceResult]) -> str:
    """One line saying what the digest is actually based on."""
    used = [r.name for r in results if r.usable]
    empty = [r.name for r in results if r.ok and not r.items]
    failed = [f"{r.name} ({r.error})" for r in results if not r.ok]
    parts = [f"Sources used: {', '.join(used) if used else 'none'}"]
    if empty:
        parts.append(f"returned nothing: {', '.join(empty)}")
    if failed:
        parts.append(f"unavailable: {', '.join(failed)}")
    return " | ".join(parts)


# --- formatting --------------------------------------------------------------

def _render(topic, terms: "SearchTerms", news: SourceResult, chatter: SourceResult,
            subreddits, now: datetime) -> str:
    label = topic or "general market"
    if terms.company:
        label += f" ({terms.company})"
    out = [f"=== Market news: {label} · {now:%Y-%m-%d %H:%M} UTC ===", ""]
    if not news.usable and not chatter.usable:
        # The floor: say nothing came back rather than present an empty digest as news.
        return "\n".join(out + ["No news could be retrieved right now.", "",
                                _provenance([news, chatter])])

    out.append("Headlines from financial outlets (NewsAPI)")
    out += _section(news, now, "No matching headlines.")
    newest = max((i.published for i in news.items if i.published), default=None)
    if newest and now - newest > STALE_AFTER:
        out.append(f"  Note: the newest headline is {_ago(newest, now)}. NewsAPI's free plan "
                   "delays articles by about a day, so very recent news may be missing.")

    out += ["", f"Retail discussion on Reddit ({', '.join('r/' + s for s in subreddits)})",
            "  Opinions and speculation, not verified news."]
    out += _section(chatter, now, "No matching posts.")
    out += ["", _provenance([news, chatter])]
    return "\n".join(out)


def _section(result: SourceResult, now: datetime, empty: str) -> list[str]:
    if not result.ok:
        return [f"  Unavailable: {result.error}"]
    if not result.items:
        return [f"  {empty}"]
    lines = []
    for n, item in enumerate(result.items, 1):
        meta = [item.source]
        if item.score is not None:
            meta += [f"{_compact(item.score)} upvotes", f"{_compact(item.comments)} comments"]
        if item.published:
            meta.append(_ago(item.published, now))
        lines += [f"  {n}. {item.title}", f"     {' · '.join(meta)}"]
        if item.summary:
            lines.append(f"     {item.summary}")
        lines.append(f"     {item.url}")
    return lines


def _ago(when: datetime, now: datetime) -> str:
    minutes = int((now - when).total_seconds() // 60)
    if minutes < 1:
        return "just now"
    if minutes < 60:
        return f"{minutes}m ago"
    if minutes < 48 * 60:
        return f"{minutes // 60}h ago"
    return f"{minutes // 1440}d ago"


def _compact(n: int) -> str:
    return f"{n / 1000:.1f}K" if n >= 1000 else str(n)


def _or_env(value: str | None, name: str) -> str | None:
    return os.getenv(name) if value is None else value


def _clean(text: str | None, limit: int) -> str:
    """Plain single-line text: no HTML or Markdown links, collapsed whitespace,
    truncated at a word."""
    text = html.unescape(re.sub(r"<[^>]+>", " ", text or ""))
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)
    text = " ".join(text.split())
    if len(text) <= limit:
        return text
    return text[:limit].rsplit(" ", 1)[0] + "…"


def _parse_time(value: str | None) -> datetime | None:
    try:
        return datetime.fromisoformat(value).astimezone(timezone.utc) if value else None
    except ValueError:
        return None


def _dedupe(items: list[NewsItem]) -> list[NewsItem]:
    """Drop repeats of the same story, keeping the first seen.

    Titles are compared ignoring case and punctuation, and one that extends
    another ("X" and "X, report says") counts as the same story.
    """
    seen: list[str] = []
    unique = []
    for item in items:
        key = re.sub(r"[^a-z0-9]", "", item.title.lower())
        if key in seen or any(key.startswith(k) or k.startswith(key)
                              for k in seen if min(len(k), len(key)) >= 20):
            continue
        seen.append(key)
        unique.append(item)
    return unique
