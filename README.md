# review-summarizer

Turn a CSV of customer product reviews into top praises, top complaints, sentiment split, and representative quotes — offline by default, with optional LLM enrichment.

## Features

- **Zero-dependency offline mode:** Lexicon + negation-aware sentiment classification and bigram/keyword extraction.
- Extracts top praises, top complaints, positive/neutral/negative counts & percentages, and sample quotes.
- Flexible CSV support (`review`/`text`/`comment` plus optional `rating`/`stars`).
- Outputs plain text, JSON, or Markdown (`--format text|json|markdown`).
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

Export as Markdown or JSON:

```bash
review-summarizer examples/product_reviews.csv --format markdown --output summary.md
review-summarizer examples/product_reviews.csv --format json
```

Use `--min-rating` and/or `--max-rating` to summarize an inclusive rating band, for example `review-summarizer examples/product_reviews.csv --min-rating 1 --max-rating 2`. With a bound set, missing, invalid and non-finite ratings are excluded. Both the offline summary and optional model receive only matching reviews; an empty band produces a zero-review summary without a model call. Omitting both flags preserves the unfiltered behavior.

## Running tests

```bash
pytest -q
```

## Contributing

Contributions are welcome! See [CONTRIBUTING.md](CONTRIBUTING.md) for setup and commit guidelines.

### Good first issues

1. Add a `--min-rating` / `--max-rating` filter flag to inspect specific rating bands.
2. Add an `--ignore-words` flag or custom stopwords file option.
3. Add a self-contained HTML report formatter alongside `markdown` and `json`.

## Roadmap

- [ ] Aspect-based grouping (e.g. Shipping, Price, Quality)
- [ ] Time-series sentiment trend when a `date` column is present
- [ ] Compare two product CSVs side-by-side
