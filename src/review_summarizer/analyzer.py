"""Non-LLM sentiment classification and review phrase extraction."""

from collections import Counter
from collections.abc import Collection
import csv
from dataclasses import dataclass
from pathlib import Path
import re

_WORD_RE = re.compile(r"[a-z]{2,}")
_NEGATORS = {"not", "never", "no", "hardly", "barely", "doesnt", "didnt", "isnt", "wasnt", "cant", "wont"}
_POS_WORDS = {
    "great", "good", "excellent", "amazing", "love", "loved", "fast", "smooth",
    "reliable", "clean", "awesome", "helpful", "sturdy", "comfortable", "quiet",
    "value", "bright", "sharp", "durable", "easy", "recommend", "perfect",
}
_NEG_WORDS = {
    "bad", "poor", "terrible", "awful", "hate", "hated", "slow", "broken", "leak",
    "leaking", "noisy", "loud", "cheap", "fragile", "late", "missing", "buggy",
    "uncomfortable", "overpriced", "useless", "cracked", "damaged", "worst", "fail",
}
_STOPWORDS = {
    "the", "and", "for", "that", "this", "with", "from", "are", "was", "were",
    "have", "has", "had", "but", "not", "very", "really", "just", "its", "it",
    "is", "in", "on", "at", "to", "of", "my", "our", "you", "they", "them",
    "product", "item", "bought", "after", "one", "two", "also", "get", "got",
}


@dataclass
class Review:
    text: str
    rating: float | None = None
    sentiment: str = "neutral"


@dataclass
class ReviewSummary:
    total: int
    sentiment_split: dict[str, dict[str, float | int]]
    top_praises: list[tuple[str, int]]
    top_complaints: list[tuple[str, int]]
    praise_quotes: list[str]
    complaint_quotes: list[str]
    llm_summary: str | None = None


def load_reviews_csv(csv_path: Path) -> list[Review]:
    """Load reviews from CSV (`review`/`text`/`comment` and optional `rating`/`stars`)."""
    if not csv_path.is_file():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    reviews: list[Review] = []
    with csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames:
            raise ValueError("CSV file is empty or missing headers.")
        cols = {c.strip().lower(): c for c in reader.fieldnames}
        text_col = cols.get("review") or cols.get("text") or cols.get("comment") or cols.get("body")
        if not text_col:
            raise ValueError("CSV must contain a 'review', 'text', or 'comment' column.")
        rating_col = cols.get("rating") or cols.get("stars")

        for row in reader:
            text = (row.get(text_col) or "").strip()
            if not text:
                continue
            rating: float | None = None
            if rating_col and (row.get(rating_col) or "").strip():
                try:
                    rating = float(row[rating_col].strip())
                except ValueError:
                    rating = None
            sentiment = classify_sentiment(text, rating)
            reviews.append(Review(text=text, rating=rating, sentiment=sentiment))

    if not reviews:
        raise ValueError("No non-empty reviews found in CSV.")
    return reviews


def classify_sentiment(text: str, rating: float | None = None) -> str:
    """Classify review as positive, neutral, or negative with negation handling."""
    tokens = _WORD_RE.findall(text.lower().replace("'", ""))
    score = 0
    for idx, tok in enumerate(tokens):
        negated = any(t in _NEGATORS for t in tokens[max(0, idx - 2) : idx])
        if tok in _POS_WORDS:
            score += -1 if negated else 1
        elif tok in _NEG_WORDS:
            score += 1 if negated else -1

    if rating is not None:
        if rating >= 4.0:
            score += 2
        elif rating <= 2.0:
            score -= 2

    if score > 0:
        return "positive"
    if score < 0:
        return "negative"
    return "neutral"


def _extract_phrases(texts: list[str], top_n: int, ignore_words: Collection[str] = ()) -> list[tuple[str, int]]:
    stopwords = _STOPWORDS.union(word.lower() for word in ignore_words)
    counts: Counter[str] = Counter()
    for t in texts:
        tokens = [w for w in _WORD_RE.findall(t.lower()) if w not in stopwords]
        seen_in_review: set[str] = set()
        for i in range(len(tokens) - 1):
            bigram = f"{tokens[i]} {tokens[i + 1]}"
            seen_in_review.add(bigram)
        for tok in tokens:
            if tok not in _POS_WORDS and tok not in _NEG_WORDS:
                seen_in_review.add(tok)
        counts.update(seen_in_review)
    return counts.most_common(top_n)


def summarize_reviews(reviews: list[Review], top_n: int = 5, ignore_words: Collection[str] = ()) -> ReviewSummary:
    """Aggregate sentiment split, top praises/complaints, and sample quotes.

    `ignore_words` are left out of the top terms; they do not affect sentiment.
    """
    total = len(reviews)
    pos = [r for r in reviews if r.sentiment == "positive"]
    neg = [r for r in reviews if r.sentiment == "negative"]
    neu = [r for r in reviews if r.sentiment == "neutral"]

    def pct(n: int) -> float:
        return round((n / total) * 100, 1) if total else 0.0

    split = {
        "positive": {"count": len(pos), "pct": pct(len(pos))},
        "neutral": {"count": len(neu), "pct": pct(len(neu))},
        "negative": {"count": len(neg), "pct": pct(len(neg))},
    }

    return ReviewSummary(
        total=total,
        sentiment_split=split,
        top_praises=_extract_phrases([r.text for r in pos], top_n, ignore_words),
        top_complaints=_extract_phrases([r.text for r in neg], top_n, ignore_words),
        praise_quotes=[r.text for r in pos[:3]],
        complaint_quotes=[r.text for r in neg[:3]],
    )
