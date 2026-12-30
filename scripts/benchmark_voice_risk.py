"""Screen English or Mandarin TTS with one or two fixed offline recognizers. Not a listening or MT score."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Sequence
from contextlib import redirect_stdout
from dataclasses import dataclass
from typing import NotRequired, TypedDict

from scripts import benchmark_callout_pairs as pairs
from scripts import benchmark_local as bench
from scripts import benchmark_local_tts as tts
from src.models.config import AppConfigModel
from src.utils import offline
from src.utils.logger import logger

# Identical context within each pair. Score the full normalized phrase strictly:
# even a misspelling by the recognizer is a flag for review, not a proven TTS error.
_NAMES = {
    "place_1": ("Watch CT Spawn.", "Watch Mid Doors."),
    "place_2": ("Go to A Long.", "Go to B Tunnel."),
    "objective": ("Find Roshan.", "Find Aegis."),
}
_ZH_NAMES = {
    "place_1": ("守住中门。", "守住小道。"),
    "place_2": ("去龙坑。", "去河道。"),
    "objective": ("找到肉山。", "找到不朽盾。"),
}
_MIXED = {
    "site": ("回防 A 点。", "回防 B 点。"),
    "lane": ("注意 A Long。", "注意 B Tunnel。"),
    "boss": ("找到 Roshan。", "找到 Aegis。"),
}
_ASR = {"en": "zip-en", "zh": "zip-zh-en"}
_SECOND_ASR = "sensevoice"


@dataclass(frozen=True)
class Case:
    name: str
    variant: int
    text: str
    pair: pairs.Pair | None = None
    lang: pairs.Language = "en"
    alternate: str = ""

    @property
    def kind(self) -> str:
        if self.pair:
            return self.pair.kind
        return "mixed" if self.name in _MIXED else "name"

    def score(self, output: str | None) -> str:
        tokens = bench.units(output or "", self.lang)
        if not tokens:
            return "empty"
        if self.pair:
            result = pairs.check(self.pair, self.variant, self.lang, output)
            if (
                result != "ok"
                and pairs.check(self.pair, 1 - self.variant, self.lang, output) == "ok"
            ):
                return "other_variant"
            return result
        if tokens == bench.units(self.alternate, self.lang):
            return "other_variant"
        return "ok" if tokens == bench.units(self.text, self.lang) else "phrase"


def cases(lang: pairs.Language = "en") -> list[Case]:
    commands = [
        Case(p.name, i, text, p, lang)
        for p in pairs.PAIRS
        for i, text in enumerate(p.en if lang == "en" else p.zh)
    ]
    names = _NAMES if lang == "en" else _ZH_NAMES | _MIXED
    return commands + [
        Case(name, i, text, lang=lang, alternate=variants[1 - i])
        for name, variants in names.items()
        for i, text in enumerate(variants)
    ]


class Screen(TypedDict):
    asr: str
    pairs: int
    passed: dict[str, int]
    cases: dict[str, dict[str, str]]
    empty: int
    reference_words: NotRequired[int]
    word_edits: NotRequired[int]
    reference_chars: NotRequired[int]
    char_edits: NotRequired[int]


def _screen(recognizer: str, batch: list[Case], audio: list[bytes]) -> Screen:
    flags: dict[str, dict[str, str]] = {}
    asr = bench.backend(recognizer)
    # The recognizer receives neither the expected text nor the variant identifier.
    lang = batch[0].lang
    blank = bench.Line(id="probe", lang=lang, text="_")
    units = edits = 0
    with bench.ready_backend(asr):
        for case, pcm in zip(batch, audio, strict=True):
            output = asr.infer(bench.Sample(blank, pcm))
            result = case.score(output)
            reference = bench.units(case.text, lang)
            units += len(reference)
            edits += bench.edits(reference, bench.units(output or "", lang))
            flags.setdefault(case.name, {})[str(case.variant)] = result
    passed = dict.fromkeys((case.kind for case in batch), 0)
    for case in batch:
        if case.variant == 0 and flags[case.name] == {"0": "ok", "1": "ok"}:
            passed[case.kind] += 1
    result_screen: Screen = {
        "asr": bench.ASR[recognizer],
        "pairs": len(flags),
        "passed": passed,
        "cases": flags,
        "empty": sum(v == "empty" for pair in flags.values() for v in pair.values()),
    }
    if lang == "en":
        result_screen["reference_words"] = units
        result_screen["word_edits"] = edits
    else:
        result_screen["reference_chars"] = units
        result_screen["char_edits"] = edits
    return result_screen


def _compare(first: Screen, second: Screen) -> dict[str, int]:
    # A shared failure is not evidence that the two hypotheses were the same.
    counts = dict.fromkeys(("both_pass", "primary_only", "secondary_only", "neither_pass"), 0)
    for name, variants in first["cases"].items():
        for variant, flag in variants.items():
            other = second["cases"][name][variant]
            if flag == "ok":
                counts["both_pass" if other == "ok" else "primary_only"] += 1
            else:
                counts["secondary_only" if other == "ok" else "neither_pass"] += 1
    return counts


def run(
    model: tts.Model,
    speed: float,
    *,
    lang: pairs.Language = "en",
    reverse: bool = False,
    cross_check: bool = False,
) -> dict[str, object]:
    if not offline.enabled():
        raise ValueError("语音回识只允许离线模式")
    if lang not in _ASR:
        raise ValueError("仅支持英文或中文语音回识")
    config = AppConfigModel(
        economy_tts_backend=model, economy_kokoro_speed=speed, device_preference="cpu"
    )
    signature = tts.verify_files(model)
    batch = cases(lang)
    digest = hashlib.sha256(
        json.dumps([(c.name, c.variant, c.text) for c in batch]).encode()
    ).hexdigest()
    if reverse:
        batch.reverse()
    # Keep PCM in memory only, and stop the synthesizer before loading ASR.
    audio = []
    voice = tts.backend(config)
    with bench.ready_backend(voice):
        for case in batch:
            line = bench.Line(id=f"{case.name}_{case.variant}", lang=lang, text=case.text)
            pcm = voice.infer(bench.Sample(line))
            if not pcm or len(pcm) % 2 or not any(pcm):
                raise RuntimeError("合成未返回有效 PCM，不能评分")
            audio.append(pcm)

    primary = _screen(_ASR[lang], batch, audio)
    report: dict[str, object] = {
        "model": model,
        "lang": lang,
        "files_sha256": signature,
        "speed": config.economy_kokoro_speed,
        "reverse": reverse,
        "corpus_sha256": digest,
        **primary,
    }
    if cross_check:
        # Never resynthesize: a second Melo pass can produce different PCM lengths.
        secondary = _screen(_SECOND_ASR, batch, audio)
        report["secondary"] = secondary
        report["comparison"] = _compare(primary, secondary)
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("melo", "kokoro"))
    parser.add_argument("--lang", choices=("en", "zh"), default="en")
    parser.add_argument("--speed", type=float, required=True, choices=(0.92, 1.10, 1.30))
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument(
        "--cross-check", action="store_true", help="将同一批音频再交给 SenseVoice 回识"
    )
    args = parser.parse_args(argv)
    offline.enable()
    logger.remove()
    with redirect_stdout(sys.stderr):
        report = run(
            args.model,
            args.speed,
            lang=args.lang,
            reverse=args.reverse,
            cross_check=args.cross_check,
        )
    print(json.dumps(report, indent=2))
    secondary = report.get("secondary")
    return int(bool(report["empty"] or (isinstance(secondary, dict) and secondary["empty"])))


if __name__ == "__main__":
    raise SystemExit(main())
