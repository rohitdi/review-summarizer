"""Rating bounds affect both summaries and optional model input."""

import csv
import json
import pytest
from review_summarizer.cli import main


@pytest.fixture
def reviews_csv(tmp_path):
    p = tmp_path / "reviews.csv"
    with p.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["review", "stars"])
        writer.writerows([(text, rating) for text, rating in [
            ("five excellent", "5"), ("four good", "4"), ("three okay", "3"),
            ("two bad", "2"), ("one awful", "1"), ("missing nice", ""),
            ("invalid okay", "garbage"), ("nan okay", "nan"), ("infinite okay", "inf"),
        ]])
    return p


@pytest.mark.parametrize("flags,total", [
    (["--min-rating", "4"], 2), (["--max-rating", "2"], 2),
    (["--min-rating", "2", "--max-rating", "4"], 3),
    (["--min-rating", "3", "--max-rating", "3"], 1),
    (["--min-rating", "6"], 0), (["--max-rating", "0"], 0),
])
def test_inclusive_finite_rating_bands(reviews_csv, capsys, flags, total):
    assert main([str(reviews_csv), "--format", "json", *flags]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["total"] == total
    assert sum(group["count"] for group in result["sentiment_split"].values()) == total


def test_filtered_records_only_reach_llm(reviews_csv, capsys):
    calls = []
    def fake_llm(reviews, cwd):
        calls.append([review.text for review in reviews])
        return "Offline fixture"
    assert main([str(reviews_csv), "--min-rating", "4", "--llm", "--format", "json"], llm_fn=fake_llm) == 0
    assert calls == [["five excellent", "four good"]]
    assert json.loads(capsys.readouterr().out)["total"] == 2


def test_empty_band_does_not_call_llm(reviews_csv, capsys):
    def unexpected(*args):
        raise AssertionError("No model call for an empty band")
    assert main([str(reviews_csv), "--min-rating", "6", "--llm", "--format", "json"], llm_fn=unexpected) == 0
    assert json.loads(capsys.readouterr().out)["total"] == 0


@pytest.mark.parametrize("flags", [["--min-rating", "nan"], ["--max-rating", "inf"],
                                    ["--min-rating", "5", "--max-rating", "1"]])
def test_invalid_bounds_fail_before_output_write(tmp_path, capsys, flags):
    output = tmp_path / "not-created" / "report.json"
    with pytest.raises(SystemExit) as error:
        main([str(tmp_path / "unused.csv"), "--output", str(output), *flags])
    assert error.value.code == 2
    assert "error" in capsys.readouterr().err
    assert not output.parent.exists()
