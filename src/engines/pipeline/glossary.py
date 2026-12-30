"""Case-sensitive game terms. Never scan the result of a replacement again."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable, Mapping

from src.engines.pipeline.mt import MtBackend

# Allow a Latin abbreviation next to CJK text, but not inside another identifier.
_WORD = r"[a-zA-Z0-9_\u00c0-\u02af\u0370-\u052f]"
_MARKER = re.compile(r"[_＿]\s*[_＿]\s*[GgＧｇ]\s*([0-9０-９]+)\s*[_＿]\s*[_＿]")


# NLLB can discard underscores in chat messages. Alphanumeric placeholders
# avoid a second MT request and still require every slot exactly once.
_CHAT_MARKER = re.compile(r"ZXQ([0-9]+)", re.IGNORECASE)


def _literal(key: str) -> str:
    left = rf"(?<!{_WORD})" if re.match(_WORD, key[0]) else ""
    right = rf"(?!{_WORD})" if re.match(_WORD, key[-1]) else ""
    return left + re.escape(key) + right


class DamagedTermsError(ValueError):
    """The MT result cannot be safely paired with the original callouts."""


class Glossary:
    def __init__(self, terms: Mapping[str, str]) -> None:
        self._terms = {k: v for k, v in terms.items() if k and v}
        keys = sorted(self._terms, key=len, reverse=True)
        self._pattern = re.compile("|".join(map(_literal, keys))) if keys else None

    def contains_term(self, text: str) -> bool:
        return self._pattern is not None and self._pattern.search(text) is not None

    def whole_translation(self, text: str) -> str | None:
        """A complete callout needs neither a model nor a placeholder."""
        match = self._pattern.match(text) if self._pattern else None
        if match and not text[match.end() :].strip("。！？.!?,，;； "):
            return self._terms[match[0]] + text[match.end() :]
        return None

    def translate(
        self,
        mt: MtBackend,
        text: str,
        *,
        source_lang: str,
        target_lang: str,
        prepare_chat: Callable[[str], str] | None = None,
    ) -> str | None:
        pattern = self._pattern
        if pattern is None:
            if prepare_chat is not None:
                text = prepare_chat(text)
            return (
                mt.translate(text, source_lang=source_lang, target_lang=target_lang) or ""
            ).strip() or None

        if direct := self.whole_translation(text):
            return direct

        # Allocate one slot per occurrence, skipping marker-like literals in the input.
        marker_pattern = _CHAT_MARKER if prepare_chat is not None else _MARKER
        originals = {unicodedata.normalize("NFKC", m[1]) for m in marker_pattern.finditer(text)}
        slots: dict[str, str] = {}
        next_id = 0

        def protect(m: re.Match[str]) -> str:
            nonlocal next_id
            while str(next_id) in originals:
                next_id += 1
            key = str(next_id)
            next_id += 1
            slots[key] = self._terms[m[0]]
            return f"ZXQ{key}" if prepare_chat is not None else f"__G{key}__"

        protected = pattern.sub(protect, text)
        if prepare_chat is not None:
            protected = prepare_chat(protected)
        result = (
            mt.translate(protected, source_lang=source_lang, target_lang=target_lang) or ""
        ).strip()
        if not result:
            return None

        def remaining(part: str) -> str:
            # Retain target-side corrections, but never touch a restored value.
            return pattern.sub(lambda m: self._terms[m[0]], part)

        if not slots:
            return remaining(result)
        parts: list[str] = []
        end = 0
        for marker in marker_pattern.finditer(result):
            key = unicodedata.normalize("NFKC", marker[1])
            parts.append(remaining(result[end : marker.start()]))
            if key in originals:
                parts.append(marker[0])
            elif key in slots:
                parts.append(slots.pop(key))
            else:
                raise DamagedTermsError("unexpected or repeated term marker")
            end = marker.end()
        if slots:
            raise DamagedTermsError("missing term marker")
        parts.append(remaining(result[end:]))
        return "".join(parts).strip() or None
