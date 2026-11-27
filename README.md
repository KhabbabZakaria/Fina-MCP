# Fina

An MCP server that gives Claude two finance tools: a short-term analysis of any ticker, and market-wide news.

Every figure is computed from market data in code, not estimated by the model. Fina describes what happened. It is not a forecast or financial advice.

## Tools

| Tool | What it does |
|---|---|
| `analyze_stock(ticker, days=5)` | How a stock, ETF, index, crypto or FX pair behaved over its last few trading days: the move compared with its normal volatility, trend, RSI, volume and notable days. Data from Yahoo Finance. |
| `market_news(topic=None, limit=8)` | Headlines from financial outlets (NewsAPI) plus retail discussion from market subreddits (Reddit). The topic is optional, e.g. `oil`, `inflation` or `NVDA`. |

## Setup

Requires [uv](https://docs.astral.sh/uv/) and Python 3.14.

```bash
git clone <repo-url>
cd Fina
uv sync
```

Create a `.env` file in the project folder:

```
NEWSAPI_KEY=your-newsapi-key
REDDIT_CLIENT_ID=your-reddit-client-id
REDDIT_CLIENT_SECRET=your-reddit-client-secret
REDDIT_USER_AGENT=fina/0.1 by u/your-username
```

Get a key at [newsapi.org](https://newsapi.org). The free plan works, but its articles arrive about a day late. For Reddit, create a "script" app at [reddit.com/prefs/apps](https://www.reddit.com/prefs/apps). `analyze_stock` needs no keys, and if one news source has no key, the other still works.

## Use with Claude

**Claude Desktop:** add this to `claude_desktop_config.json` (on macOS: `~/Library/Application Support/Claude/`), then restart Claude Desktop.

```json
{
  "mcpServers": {
    "fina": {
      "command": "/full/path/to/uv",
      "args": ["--directory", "/full/path/to/Fina", "run", "fina.py"]
    }
  }
}
```

Use full paths. `which uv` shows where uv is installed.

**Claude Code:**

```bash
claude mcp add fina -- uv --directory /full/path/to/Fina run fina.py
```

Then ask things like "How has AAPL done this week?" or "What's the market news on oil?"
