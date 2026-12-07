"""Optional LLM enrichment for review-summarizer."""

import json
import os
from pathlib import Path
import urllib.error
import urllib.request

from .analyzer import Review


def load_dotenv(path: Path) -> None:
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        k, v = s.split("=", 1)
        if k.strip() and k.strip() not in os.environ:
            os.environ[k.strip()] = v.strip().strip('"').strip("'")


def summarize_with_llm(
    reviews: list[Review],
    cwd: Path | None = None,
    opener=urllib.request.urlopen,
) -> str:
    """Generate a concise executive summary via Gemini or OpenAI-compatible REST API."""
    load_dotenv((cwd or Path.cwd()) / ".env")
    provider = os.environ.get("LLM_PROVIDER", "gemini").strip().lower()
    sample_block = "\n".join(f"- [{r.sentiment}] {r.text}" for r in reviews[:40])
    prompt = (
        "Summarize these product reviews into 3 short bullets: "
        "(1) main praises, (2) main complaints, (3) top action item.\n\n" + sample_block
    )

    try:
        if provider == "openai":
            key = os.environ.get("OPENAI_API_KEY", "").strip()
            if not key:
                raise RuntimeError("OPENAI_API_KEY is not set.")
            base = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
            model = os.environ.get("OPENAI_MODEL", "gpt-4o-mini").strip() or "gpt-4o-mini"
            req = urllib.request.Request(
                f"{base}/chat/completions",
                data=json.dumps({"model": model, "messages": [{"role": "user", "content": prompt}]}).encode("utf-8"),
                method="POST",
                headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
            )
            with opener(req, timeout=20) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            return data["choices"][0]["message"]["content"].strip()

        key = os.environ.get("GEMINI_API_KEY", "").strip()
        if not key:
            raise RuntimeError("GEMINI_API_KEY is not set.")
        model = os.environ.get("GEMINI_MODEL", "gemini-2.0-flash").strip() or "gemini-2.0-flash"
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        req = urllib.request.Request(
            url,
            data=json.dumps({"contents": [{"parts": [{"text": prompt}]}]}).encode("utf-8"),
            method="POST",
            headers={"Content-Type": "application/json", "x-goog-api-key": key},
        )
        with opener(req, timeout=20) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return data["candidates"][0]["content"]["parts"][0]["text"].strip()
    except (urllib.error.URLError, TimeoutError, KeyError, IndexError, ValueError) as exc:
        raise RuntimeError(f"LLM request failed: {type(exc).__name__}") from exc
