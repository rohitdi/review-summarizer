# review-summarizer

Turn a CSV of customer product reviews into top praises, top complaints, sentiment split, and representative quotes — offline by default, with optional LLM enrichment.

## Features

- **Zero-dependency offline mode:** Lexicon + negation-aware sentiment classification and bigram/keyword extraction.
- Extracts top praises, top complaints, positive/neutral/negative counts & percentages, and sample quotes.
- Flexible CSV support (`review`/`text`/`comment` plus optional `rating`/`stars`).
- Outputs plain text, JSON, Markdown, or standalone HTML (`--format text|json|markdown|html`).
- Optional `--llm` mode (Gemini or OpenAI-compatible via `.env`) with automatic offline fallback.

![review-summarizer demo](docs/demo.svg)

## Install

```bash
cd projects/review-summarizer
python -m venv .venv
# On Windows: .venv\Scripts\activate
# On macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"
```

## Usage

Run on the included sample reviews:

```bash
review-summarizer examples/product_reviews.csv --top 5
```

Sample output:

```text
Review Summary (12 reviews)
========================================
Sentiment: Positive 6 (50.0%) | Neutral 1 (8.3%) | Negative 5 (41.7%)

Top Praises:
  - battery (3)
  - battery life (3)
...
```

Export as Markdown, HTML, or JSON:

```bash
review-summarizer examples/product_reviews.csv --format markdown --output summary.md
review-summarizer examples/product_reviews.csv --format html --output summary.html
review-summarizer examples/product_reviews.csv --format json
```

Leave words such as a brand name out of the top praises and complaints:

```bash
review-summarizer examples/product_reviews.csv --ignore-words battery lid
```

Open `summary.html` directly in a browser. The report includes its styles and
needs no scripts or internet connection. It contains sample review quotes;
check them before sharing the file.

## Running tests

```bash
pytest -q
```

## Contributing

Contributions are welcome! See [CONTRIBUTING.md](CONTRIBUTING.md) for setup and commit guidelines.

### Good first issues

1. Add a `--min-rating` / `--max-rating` filter flag to inspect specific rating bands.

## Roadmap

- [ ] Aspect-based grouping (e.g. Shipping, Price, Quality)
- [ ] Time-series sentiment trend when a `date` column is present
- [ ] Compare two product CSVs side-by-side
