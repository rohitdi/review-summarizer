"""CLI entry point for review-summarizer."""

import argparse
from dataclasses import asdict
from html import escape
import json
from pathlib import Path
import sys

from .analyzer import ReviewSummary, load_reviews_csv, summarize_reviews
from .llm import summarize_with_llm


def format_text(summary: ReviewSummary) -> str:
    sp = summary.sentiment_split
    lines = [
        f"Review Summary ({summary.total} reviews)",
        "=" * 40,
        f"Sentiment: Positive {sp['positive']['count']} ({sp['positive']['pct']}%) | "
        f"Neutral {sp['neutral']['count']} ({sp['neutral']['pct']}%) | "
        f"Negative {sp['negative']['count']} ({sp['negative']['pct']}%)",
        "",
        "Top Praises:",
        *[f"  - {phrase} ({cnt})" for phrase, cnt in summary.top_praises],
        "",
        "Top Complaints:",
        *[f"  - {phrase} ({cnt})" for phrase, cnt in summary.top_complaints],
        "",
        "Sample Praise Quotes:",
        *[f'  > "{q}"' for q in summary.praise_quotes],
        "",
        "Sample Complaint Quotes:",
        *[f'  > "{q}"' for q in summary.complaint_quotes],
    ]
    if summary.llm_summary:
        lines += ["", "LLM Executive Summary:", summary.llm_summary]
    return "\n".join(lines)


def format_markdown(summary: ReviewSummary) -> str:
    sp = summary.sentiment_split
    lines = [
        f"# Review Summary ({summary.total} reviews)",
        "",
        f"- **Positive:** {sp['positive']['count']} ({sp['positive']['pct']}%)",
        f"- **Neutral:** {sp['neutral']['count']} ({sp['neutral']['pct']}%)",
        f"- **Negative:** {sp['negative']['count']} ({sp['negative']['pct']}%)",
        "",
        "## Top Praises",
        *[f"- `{phrase}` ({cnt})" for phrase, cnt in summary.top_praises],
        "",
        "## Top Complaints",
        *[f"- `{phrase}` ({cnt})" for phrase, cnt in summary.top_complaints],
        "",
        "## Sample Quotes",
        "### Praises",
        *[f"> {q}\n" for q in summary.praise_quotes],
        "### Complaints",
        *[f"> {q}\n" for q in summary.complaint_quotes],
    ]
    if summary.llm_summary:
        lines += ["## LLM Summary", summary.llm_summary]
    return "\n".join(lines)


def format_html(summary: ReviewSummary) -> str:
    """Render a standalone report, treating reviews and model output as plain text."""
    lines = [
        '<!doctype html>',
        '<html lang="en"><head><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        '<title>Review Summary</title>',
        """<style>
body { max-width: 48rem; margin: auto; padding: 1.25rem; color: #193046;
       font: 1rem/1.55 system-ui, sans-serif; overflow-wrap: anywhere; }
h1, h2, h3 { line-height: 1.2; }
h2 { margin-top: 1.75rem; border-bottom: 2px solid #cbdde2; padding-bottom: .4rem; }
table { width: 100%; border-collapse: collapse; font-variant-numeric: tabular-nums; }
th, td { padding: .4rem; text-align: right; border-bottom: 1px solid #dce6e9; }
th:first-child { text-align: left; }
blockquote { margin: 1rem 0; padding-left: 1rem; border-left: .2rem solid #13736b; }
blockquote, p { white-space: pre-wrap; }
</style></head><body><main>""",
        f"<h1>Review Summary ({summary.total} reviews)</h1>",
        "<h2>Sentiment</h2>",
        "<table><thead><tr><th>Sentiment</th><th>Count</th><th>Share</th></tr></thead><tbody>",
    ]
    for label in ("positive", "neutral", "negative"):
        stats = summary.sentiment_split[label]
        lines.append(
            f'<tr><th scope="row">{label.title()}</th><td>{stats["count"]}</td><td>{stats["pct"]}%</td></tr>'
        )
    lines.append("</tbody></table>")
    for title, terms, quotes in (
        ("Praises", summary.top_praises, summary.praise_quotes),
        ("Complaints", summary.top_complaints, summary.complaint_quotes),
    ):
        lines.append(f"<h2>Top {title}</h2>")
        if terms:
            lines.append("<ol>")
            lines.extend(f"<li>{escape(term)} ({count})</li>" for term, count in terms)
            lines.append("</ol>")
        else:
            lines.append("<p>No matching terms.</p>")
        if quotes:
            lines.append("<h3>Sample Quotes</h3>")
            lines.extend(f"<blockquote>{escape(q)}</blockquote>" for q in quotes)
    if summary.llm_summary:
        lines.extend(["<h2>LLM Summary</h2>", f"<p>{escape(summary.llm_summary)}</p>"])
    lines.append("</main></body></html>")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="review-summarizer",
        description="Summarize product review CSVs using offline heuristics or optional LLM mode.",
    )
    parser.add_argument("csv_file", help="Path to CSV containing product reviews.")
    parser.add_argument("--top", type=int, default=5, help="Number of top praise/complaint terms (default: 5).")
    parser.add_argument(
        "--ignore-words",
        nargs="+",
        action="extend",
        default=[],
        metavar="WORD",
        help="Extra words to leave out of the top praise/complaint terms.",
    )
    parser.add_argument("--format", choices=["text", "json", "markdown", "html"], default="text")
    parser.add_argument("--output", "-o", help="Optional output file path.")
    parser.add_argument("--llm", action="store_true", help="Enable optional LLM executive summary via .env.")
    return parser


def main(argv: list[str] | None = None, llm_fn=summarize_with_llm) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        reviews = load_reviews_csv(Path(args.csv_file))
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    summary = summarize_reviews(reviews, top_n=max(1, args.top), ignore_words=args.ignore_words)
    if args.llm:
        try:
            summary.llm_summary = llm_fn(reviews, Path.cwd())
        except RuntimeError as exc:
            print(f"Warning: {exc} Continuing with offline summary.", file=sys.stderr)

    if args.format == "json":
        rendered = json.dumps(asdict(summary), indent=2)
    elif args.format == "html":
        rendered = format_html(summary)
    elif args.format == "markdown":
        rendered = format_markdown(summary)
    else:
        rendered = format_text(summary)

    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(rendered + "\n", encoding="utf-8")
        print(f"Wrote summary -> {out}")
    else:
        print(rendered)
    return 0


if __name__ == "__main__":
    sys.exit(main())
