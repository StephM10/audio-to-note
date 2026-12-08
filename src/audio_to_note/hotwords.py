"""Editable hotword & domain glossary parser, diff-based learner, and AI term extractor."""

from __future__ import annotations

import difflib
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .models import Segment


@dataclass(frozen=True)
class HotwordEntry:
    term: str
    aliases: list[str] = field(default_factory=list)
    note: str = ""


@dataclass(frozen=True)
class HotwordSuggestion:
    term: str
    aliases: list[str] = field(default_factory=list)
    note: str = ""
    source: str = "edit"  # "edit" | "llm"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_ARROW_RE = re.compile(r"\s*(?:->|=>)\s*")
_TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_\-\(\)\.\+]*|[\u4e00-\u9fff]+")
_STOP_WORDS = {
    "a", "an", "the", "and", "or", "but", "is", "are", "was", "were", "be", "to", "of", "in",
    "on", "at", "for", "with", "that", "this", "it", "we", "you", "they", "i", "so", "if",
    "uh", "um", "yeah", "yes", "no", "ok", "okay", "like", "just", "very", "not", "do", "does",
}


def parse_hotwords(text: str) -> list[HotwordEntry]:
    """Parse hotword/glossary lines, ignoring blanks and ``#`` comments."""
    entries: list[HotwordEntry] = []
    seen: set[str] = set()
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        note = ""
        if ":" in line:
            left, right = line.split(":", 1)
            if left.strip() and right.strip():
                line = left.strip()
                note = right.strip()

        aliases: list[str] = []
        if _ARROW_RE.search(line):
            parts = _ARROW_RE.split(line, maxsplit=1)
            alias_part = parts[0].strip()
            term = parts[1].strip()
            aliases = [item.strip() for item in alias_part.split(",") if item.strip()]
        else:
            term = line

        if not term:
            continue
        key = term.casefold()
        if key in seen:
            continue
        seen.add(key)
        entries.append(HotwordEntry(term=term, aliases=aliases, note=note))
    return entries


def load_hotwords(path: str | Path | None) -> list[HotwordEntry]:
    if not path:
        return []
    file_path = Path(path).expanduser()
    if not file_path.exists() or not file_path.is_file():
        return []
    return parse_hotwords(file_path.read_text(encoding="utf-8"))


def format_for_asr(entries: list[HotwordEntry]) -> str:
    """Format hotwords as a clean comma-separated prompt/context string for ASR."""
    if not entries:
        return ""
    return ", ".join(entry.term for entry in entries)


def format_for_llm(entries: list[HotwordEntry]) -> str:
    """Format hotwords & correction rules for LLM polish/summarization prompts."""
    if not entries:
        return "(none)"
    lines: list[str] = []
    for entry in entries:
        line = f"- {entry.term}"
        if entry.aliases:
            line += f" (fix common ASR variants: {', '.join(entry.aliases)})"
        if entry.note:
            line += f" — {entry.note}"
        lines.append(line)
    return "\n".join(lines)


def format_hotword_line(term: str, aliases: list[str] | None = None, note: str = "") -> str:
    clean_term = term.strip()
    clean_aliases = [a.strip() for a in (aliases or []) if a.strip() and a.strip().casefold() != clean_term.casefold()]
    clean_note = note.strip()
    line = f"{', '.join(clean_aliases)} -> {clean_term}" if clean_aliases else clean_term
    if clean_note:
        line += f": {clean_note}"
    return line


def append_hotwords(path: Path, items: list[HotwordEntry | HotwordSuggestion | dict[str, Any]]) -> tuple[int, str]:
    """Append deduplicated hotword entries to ``path`` and return ``(added_count, full_text)``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    existing_text = path.read_text(encoding="utf-8") if path.exists() else ""
    existing_entries = parse_hotwords(existing_text)
    known = {entry.term.casefold() for entry in existing_entries}

    new_lines: list[str] = []
    for item in items:
        if isinstance(item, dict):
            term = str(item.get("term", "")).strip()
            aliases = [str(a).strip() for a in (item.get("aliases") or []) if str(a).strip()]
            note = str(item.get("note", "")).strip()
        else:
            term = item.term.strip()
            aliases = list(item.aliases)
            note = item.note.strip()
        if not term or term.casefold() in known:
            continue
        known.add(term.casefold())
        new_lines.append(format_hotword_line(term, aliases, note))

    if not new_lines:
        return 0, existing_text

    prefix = existing_text.rstrip("\n")
    sep = "\n\n" if prefix else ""
    if "# Learned terms" not in existing_text:
        block = "# Learned terms\n" + "\n".join(new_lines)
    else:
        block = "\n".join(new_lines)
        sep = "\n" if prefix else ""
    updated = f"{prefix}{sep}{block}\n"
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(updated, encoding="utf-8")
    tmp.replace(path)
    return len(new_lines), updated


def extract_edit_suggestions(
    before_segments: list[Segment],
    after_segments: list[Segment],
    existing_entries: list[HotwordEntry] | None = None,
) -> list[HotwordSuggestion]:
    """Learn candidate ``wrong -> right`` hotword rules from user edits to transcript text."""
    known = {entry.term.casefold() for entry in (existing_entries or [])}
    suggestions: list[HotwordSuggestion] = []
    seen_terms: set[str] = set()

    pair_count = min(len(before_segments), len(after_segments))
    for idx in range(pair_count):
        old_text = before_segments[idx].text
        new_text = after_segments[idx].text
        if old_text == new_text:
            continue
        old_tokens = _TOKEN_RE.findall(old_text)
        new_tokens = _TOKEN_RE.findall(new_text)
        matcher = difflib.SequenceMatcher(
            None,
            [t.casefold() for t in old_tokens],
            [t.casefold() for t in new_tokens],
        )
        for tag, i1, i2, j1, j2 in matcher.get_opcodes():
            if tag != "replace":
                continue
            if not (1 <= i2 - i1 <= 3 and 1 <= j2 - j1 <= 3):
                continue
            old_phrase = " ".join(old_tokens[i1:i2]).strip()
            new_phrase = " ".join(new_tokens[j1:j2]).strip()
            if not new_phrase or old_phrase.casefold() == new_phrase.casefold():
                continue
            if len(new_phrase) < 3 or new_phrase.casefold() in _STOP_WORDS:
                continue
            key = new_phrase.casefold()
            if key in known or key in seen_terms:
                continue
            seen_terms.add(key)
            suggestions.append(
                HotwordSuggestion(
                    term=new_phrase,
                    aliases=[old_phrase],
                    note="Learned from your edit",
                    source="edit",
                )
            )
    return suggestions


def _extract_json_array(text: str) -> list[dict[str, Any]]:
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE).strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    start = cleaned.find("[")
    end = cleaned.rfind("]")
    if start == -1 or end == -1 or end <= start:
        return []
    try:
        payload = json.loads(cleaned[start : end + 1])
    except json.JSONDecodeError:
        return []
    return [item for item in payload if isinstance(item, dict)] if isinstance(payload, list) else []


def extract_llm_suggestions(
    transcript_text: str,
    llm: Any,
    existing_entries: list[HotwordEntry] | None = None,
    *,
    model: str | None = None,
    max_tokens: int = 4096,
    max_chars: int = 18000,
) -> list[HotwordSuggestion]:
    """Ask an LLM to propose new domain terms / ASR correction rules not yet in the glossary."""
    known_entries = existing_entries or []
    known = {entry.term.casefold() for entry in known_entries}
    existing_list = format_for_asr(known_entries) or "(none)"

    sample = transcript_text[:max_chars]
    system_prompt = (
        "You extract domain-specific terminology, acronyms, proper nouns, and likely ASR "
        "misrecognitions from a meeting/lecture transcript to improve future speech recognition.\n"
        "Return ONLY a JSON array (max 12 items). Each item must have:\n"
        '  {"term": "canonical term", "aliases": ["optional misheard variant"], "note": "brief 3-8 word gloss"}\n'
        "Rules:\n"
        "- Exclude common everyday words.\n"
        "- Exclude terms already in the existing hotwords list.\n"
        "- Only include terms that clearly appear (or were misheard) in the transcript."
    )
    user_prompt = (
        f"# Existing Hotwords (skip these):\n{existing_list}\n\n"
        f"# Transcript:\n{sample}\n\n"
        "Return ONLY the JSON array."
    )
    resp = llm.complete(system_prompt, user_prompt, model=model, temperature=0.1, max_tokens=max_tokens)
    if not resp.text.strip():
        raise RuntimeError(
            "LLM returned empty content (if using a reasoning/thinking model, it may have exhausted max_tokens during thinking)."
        )
    raw_items = _extract_json_array(resp.text)

    suggestions: list[HotwordSuggestion] = []
    seen: set[str] = set()
    for item in raw_items:
        term = str(item.get("term", "")).strip()
        if not term:
            continue
        key = term.casefold()
        if key in known or key in seen:
            continue
        seen.add(key)
        raw_aliases = item.get("aliases") or []
        aliases = [
            str(a).strip()
            for a in (raw_aliases if isinstance(raw_aliases, list) else [raw_aliases])
            if str(a).strip() and str(a).strip().casefold() != key
        ]
        note = str(item.get("note", "")).strip()
        suggestions.append(HotwordSuggestion(term=term, aliases=aliases, note=note, source="llm"))
    return suggestions
