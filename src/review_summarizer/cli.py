"""CLI entry point for review-summarizer."""

import argparse
from dataclasses import asdict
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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="review-summarizer",
        description="Summarize product review CSVs using offline heuristics or optional LLM mode.",
    )
    parser.add_argument("csv_file", help="Path to CSV containing product reviews.")
    parser.add_argument("--top", type=int, default=5, help="Number of top praise/complaint terms (default: 5).")
    parser.add_argument("--format", choices=["text", "json", "markdown"], default="text")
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

    summary = summarize_reviews(reviews, top_n=max(1, args.top))
    if args.llm:
        try:
            summary.llm_summary = llm_fn(reviews, Path.cwd())
        except RuntimeError as exc:
            print(f"Warning: {exc} Continuing with offline summary.", file=sys.stderr)

    if args.format == "json":
        rendered = json.dumps(asdict(summary), indent=2)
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
