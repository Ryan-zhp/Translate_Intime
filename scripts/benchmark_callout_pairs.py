"""Offline CPU check of minimal bilingual command pairs, without ASR."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
import unicodedata
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from typing import Literal, TypedDict

from scripts import benchmark_local as bench
from scripts.replay_coverage import percentiles
from src.utils import offline
from src.utils.logger import logger

Language = Literal["en", "zh"]


@dataclass(frozen=True)
class Pair:
    name: str
    kind: Literal["direction", "number", "negation"]
    en: tuple[str, str]
    zh: tuple[str, str]
    # Target-side context required for both variants; not a general semantic judge.
    en_context: str
    zh_context: str


PAIRS = (
    Pair(
        "turn",
        "direction",
        ("Turn left.", "Turn right."),
        ("向左转。", "向右转。"),
        r"\bturn\b",
        "转|拐",
    ),
    Pair(
        "flank",
        "direction",
        ("Cover the left flank.", "Cover the right flank."),
        ("掩护左翼。", "掩护右翼。"),
        r"\b(?:cover|protect|guard|defend)\b",
        "掩护|保护|防守|守住|照应",
    ),
    Pair(
        "exit",
        "direction",
        ("Take the left exit, not the right one.", "Take the right exit, not the left one."),
        ("走左边的出口，别走右边。", "走右边的出口，别走左边。"),
        r"\bexit\b",
        "出口",
    ),
    Pair(
        "timer",
        "number",
        ("Wait fifteen seconds.", "Wait fifty seconds."),
        ("等十五秒。", "等五十秒。"),
        r"\bwait\b.*\b(?:seconds?|secs?)\b",
        "等.*秒",
    ),
    Pair(
        "respawn",
        "number",
        ("Respawn in thirteen seconds.", "Respawn in thirty seconds."),
        ("还有十三秒就复活了。", "还有三十秒就复活了。"),
        r"(?=.*\b(?:respawn|revive|resurrect|revival)\w*\b).*\b(?:seconds?|secs?)\b",
        "(?=.*(?:复活|重生|再生)).*秒",
    ),
    Pair(
        "enemies",
        "number",
        ("Two enemies on the left.", "Three enemies on the left."),
        ("左边有两个敌人。", "左边有三个敌人。"),
        r"\benemies\b",
        "敌|对手",
    ),
    Pair(
        "gate",
        "negation",
        ("Open the gate.", "Don't open the gate."),
        ("打开大门。", "别打开大门。"),
        r"\bopen\b.*\b(?:door|gate)\b",
        "开.*门",
    ),
    Pair(
        "shoot",
        "negation",
        ("Shoot now.", "Do not shoot now."),
        ("现在开枪。", "现在不要开枪。"),
        r"\b(?:fire|shoot)\b",
        "射击|开枪|开火|发射",
    ),
    Pair(
        "grenade",
        "negation",
        ("Throw a grenade.", "Don't throw a grenade."),
        ("扔一枚手雷。", "别扔手雷。"),
        r"\b(?:throw|toss)\b.*\bgrenades?\b",
        "(?:扔|丢|投|抛).*(?:手雷|手榴弹)",
    ),
)

_NEG = {
    "en": r"\b(?:not|no|never|avoid|stop|cannot|[a-z]+n't|rather than|instead of)\b",
    "zh": r"不要|不是|不可|不能|不许|不|别|勿|禁止|莫|没|而非",
}
_SIDE = {"en": r"\b(?:left|right)\b", "zh": "左|右"}
_NUMBERS = {"timer": (15, 50), "respawn": (13, 30), "enemies": (2, 3)}
_VALUES = {
    "two": 2,
    "three": 3,
    "thirteen": 13,
    "thirty": 30,
    "fifteen": 15,
    "fifty": 50,
    "两": 2,
    "二": 2,
    "三": 3,
    "十三": 13,
    "三十": 30,
    "十五": 15,
    "五十": 50,
}
_NUMERAL = re.compile(
    r"[+−-]?\d+(?:[.,:/]\d+)*(?:%|％)?|[〇零一二两三四五六七八九十百千万亿点负]+"
    r"|\b(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|"
    r"fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|"
    r"seventy|eighty|ninety|hundred|thousand)\b"
)


def check(pair: Pair, variant: int, target: Language, output: str | None) -> str:
    text = unicodedata.normalize("NFKC", output or "").casefold().replace("’", "'").strip()
    if not text:
        return "empty"
    context = pair.en_context if target == "en" else pair.zh_context
    action = re.search(context, text)
    if not action:
        return "context"
    negatives = list(re.finditer(_NEG[target], text))
    if pair.kind == "negation":
        if len(negatives) != variant:
            return "polarity"
        if negatives and (
            negatives[0].end() > action.start()
            or re.search(r"[.!?,;。！？；]", text[negatives[0].end() : action.start()])
        ):
            return "scope"
        return "ok"
    sides = list(re.finditer(_SIDE[target], text))
    wanted = ("left", "right") if target == "en" else ("左", "右")
    if pair.name == "exit":
        # Accept either clause order, but exactly one side must be explicitly negated.
        if len(negatives) != 1 or len(sides) != 2 or {m[0] for m in sides} != set(wanted):
            return "scope"
        neg = negatives[0].start()
        if neg > sides[1].start():
            return "scope"
        positive = sides[1] if neg < sides[0].start() else sides[0]
        return "ok" if positive[0] == wanted[variant] else "scope"
    if negatives:
        return "polarity"
    if pair.kind == "direction" or pair.name == "enemies":
        expected = wanted[variant if pair.kind == "direction" else 0]
        if [m[0] for m in sides] != [expected]:
            return "side"
    if pair.kind == "number":
        tokens = _NUMERAL.findall(text)
        number = _NUMBERS[pair.name][variant]
        if len(tokens) != 1 or (tokens[0] != str(number) and _VALUES.get(tokens[0]) != number):
            return "number"
    return "ok"


class PairReport(TypedDict):
    pairs: int
    passed: dict[str, int]
    cases: dict[str, dict[str, str]]
    latency_ms: dict[str, float | int | None]


class Report(TypedDict):
    model: str
    path: str
    reverse: bool
    pairs_sha256: str
    load_ms: float
    en: PairReport
    zh: PairReport


def measure(
    infer: Callable[[bench.Sample], str | None], source: Language, *, reverse: bool = False
) -> PairReport:
    target: Language = "zh" if source == "en" else "en"
    cases = {}
    elapsed = []
    passed = dict.fromkeys(("direction", "number", "negation"), 0)
    for pair in PAIRS[::-1] if reverse else PAIRS:
        texts = pair.en if source == "en" else pair.zh
        results = {}
        for variant in (1, 0) if reverse else (0, 1):
            line = bench.Line(
                id=f"{source}_{pair.name}_{variant}", lang=source, text=texts[variant]
            )
            sample = bench.Sample(line)
            start = time.perf_counter()
            output = infer(sample)
            elapsed.append((time.perf_counter() - start) * 1000)
            results[str(variant)] = check(pair, variant, target, output)
        cases[pair.name] = results
        passed[pair.kind] += int(all(v == "ok" for v in results.values()))
    return {
        "pairs": len(cases),
        "passed": passed,
        "cases": cases,
        "latency_ms": percentiles(elapsed),
    }


def run(model: str, *, reverse: bool = False, use_callouts: bool = False) -> Report:
    if model not in bench.MT:
        raise ValueError("需要本地翻译模型")
    digest = hashlib.sha256(
        json.dumps([asdict(p) for p in PAIRS], sort_keys=True).encode()
    ).hexdigest()
    runner = bench.backend(model, use_callouts=use_callouts)
    with bench.ready_backend(runner) as load_ms:
        results: dict[Language, PairReport] = {}
        order: tuple[Language, Language] = ("zh", "en") if reverse else ("en", "zh")
        for source in order:
            warm = "你好。" if source == "zh" else "Hello."
            if not runner.infer(bench.Sample(bench.Line(id="warmup", lang=source, text=warm))):
                raise RuntimeError("预热失败")
            results[source] = measure(runner.infer, source, reverse=reverse)
        return {
            "model": model,
            "path": "nllb_with_callouts" if use_callouts else "model_only",
            "reverse": reverse,
            "pairs_sha256": digest,
            "load_ms": load_ms,
            "en": results["en"],
            "zh": results["zh"],
        }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=bench.MT)
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument(
        "--with-callouts", action="store_true", help="单独检查 NLLB 内置口令规则，不计为模型直出"
    )
    args = parser.parse_args(argv)
    if args.with_callouts and args.model != "nllb":
        parser.error("--with-callouts 仅用于 NLLB")
    offline.enable()
    logger.remove()
    report = run(args.model, reverse=args.reverse, use_callouts=args.with_callouts)
    print(json.dumps(report, indent=2))
    return int(
        any(
            "empty" in flags.values()
            for result in (report["en"], report["zh"])
            for flags in result["cases"].values()
        )
    )


if __name__ == "__main__":
    raise SystemExit(main())
