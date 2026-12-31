"""Tests for review-summarizer."""

import io
import json
from pathlib import Path

from review_summarizer.analyzer import classify_sentiment, load_reviews_csv, summarize_reviews
from review_summarizer.cli import main
from review_summarizer.llm import summarize_with_llm


def test_sentiment_classification_handles_negation_and_ratings():
    assert classify_sentiment("Great battery life and fast delivery") == "positive"
    assert classify_sentiment("Not good at all, very slow and broken") == "negative"
    assert classify_sentiment("Okay product", rating=5.0) == "positive"
    assert classify_sentiment("Arrived today", rating=1.0) == "negative"


def test_load_and_summarize_sample_csv():
    sample = Path(__file__).resolve().parent.parent / "examples" / "product_reviews.csv"
    reviews = load_reviews_csv(sample)
    assert len(reviews) == 12
    summary = summarize_reviews(reviews, top_n=5)

    assert summary.sentiment_split["positive"]["count"] == 6
    assert summary.sentiment_split["negative"]["count"] == 5
    assert summary.sentiment_split["neutral"]["count"] == 1
    praise_terms = [t for t, _ in summary.top_praises]
    complaint_terms = [t for t, _ in summary.top_complaints]
    assert any("battery" in t for t in praise_terms)
    assert any("lid" in t for t in complaint_terms)
    assert len(summary.praise_quotes) == 3
    assert len(summary.complaint_quotes) == 3


def test_cli_json_and_markdown_output(tmp_path: Path, capsys):
    sample = Path(__file__).resolve().parent.parent / "examples" / "product_reviews.csv"
    assert main([str(sample), "--format", "json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["total"] == 12

    md_path = tmp_path / "summary.md"
    assert main([str(sample), "--format", "markdown", "--output", str(md_path)]) == 0
    assert "# Review Summary (12 reviews)" in md_path.read_text(encoding="utf-8")


def test_ignore_words_are_left_out_of_top_terms_only(capsys):
    sample = Path(__file__).resolve().parent.parent / "examples" / "product_reviews.csv"
    assert main([str(sample), "--format", "json", "--top", "100"]) == 0
    before = json.loads(capsys.readouterr().out)
    assert "battery" in dict(before["top_praises"])
    assert "lid" in dict(before["top_complaints"])

    args = [str(sample), "--format", "json", "--top", "100", "--ignore-words", "Battery", "lid"]
    assert main(args) == 0
    after = json.loads(capsys.readouterr().out)
    words = {w for term, _ in after["top_praises"] + after["top_complaints"] for w in term.split()}
    assert words
    assert words.isdisjoint({"battery", "lid"})
    assert after["sentiment_split"] == before["sentiment_split"]
    assert after["praise_quotes"] == before["praise_quotes"]


def test_llm_mode_mocked_and_fallback(tmp_path: Path, monkeypatch, capsys):
    monkeypatch.setenv("GEMINI_API_KEY", "secret-key")
    reviews = load_reviews_csv(Path(__file__).resolve().parent.parent / "examples" / "product_reviews.csv")

    class FakeResp(io.BytesIO):
        def __enter__(self):
            return self
        def __exit__(self, *a):
            return False

    def fake_open(req, timeout=20):
        assert req.headers.get("X-goog-api-key") == "secret-key"
        return FakeResp(json.dumps({
            "candidates": [{"content": {"parts": [{"text": "- Praises: battery\n- Complaints: lid\n- Action: fix seal"}]}}]
        }).encode("utf-8"))

    summary_text = summarize_with_llm(reviews, cwd=tmp_path, opener=fake_open)
    assert "fix seal" in summary_text

    # Failure in LLM mode falls back gracefully to non-LLM summary
    def broken_llm(revs, cwd):
        raise RuntimeError("GEMINI_API_KEY is not set.")

    sample = Path(__file__).resolve().parent.parent / "examples" / "product_reviews.csv"
    assert main([str(sample), "--llm"], llm_fn=broken_llm) == 0
    captured = capsys.readouterr()
    assert "Continuing with offline summary" in captured.err
    assert "Top Praises:" in captured.out


def test_html_report_from_sample(tmp_path: Path):
    sample = Path(__file__).resolve().parent.parent / "examples" / "product_reviews.csv"
    output = tmp_path / "summary.html"
    assert main([str(sample), "--format", "html", "-o", str(output)]) == 0
    report = output.read_text(encoding="utf-8")
    assert report.startswith("<!doctype html>")
    assert "Review Summary (12 reviews)" in report
    assert "Positive</th><td>6</td><td>50.0%" in report
    assert "battery" in report and "lid" in report
    assert report.count("<blockquote>") == 6
    assert "LLM Summary" not in report
    assert "<script" not in report and "<link" not in report


def test_html_escapes_reviews_and_optional_summary(tmp_path: Path, capsys):
    source = tmp_path / "reviews.csv"
    source.write_text("rating,review\n5,Great café & tea <b>好</b>\n", encoding="utf-8")
    assert main(
        [str(source), "--format", "html", "--llm"],
        llm_fn=lambda reviews, cwd: "</p><script>example</script>",
    ) == 0
    report = capsys.readouterr().out
    assert "Great café &amp; tea &lt;b&gt;好&lt;/b&gt;" in report
    assert "LLM Summary" in report
    assert "&lt;/p&gt;&lt;script&gt;example&lt;/script&gt;" in report
    assert "<script>" not in report
    assert "No matching terms." in report
