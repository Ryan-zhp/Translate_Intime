"""Offline game-callout regression. Run from the repository root with python -m."""

from __future__ import annotations

import argparse
import json
import math
import re
import time
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Literal
from unittest.mock import Mock

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

from src.engines.pipeline.engine import EconomyPipelineEngine, _Job
from src.engines.pipeline.mt import MtBackend
from src.engines.pipeline.nllb_mt import DEFAULT_NLLB_MODEL, NllbCt2Mt
from src.models.config import AppConfigModel
from src.models.enums import Direction
from src.utils import offline
from src.utils.hotword_files import hotwords_dir, parse_hotword_file
from src.utils.logger import logger

CORPUS = Path(__file__).resolve().parents[1] / "tests/fixtures/game_callouts.jsonl"
Results = dict[str, list[str]]


class Case(BaseModel):
    model_config = ConfigDict(
        extra="forbid", strict=True, str_strip_whitespace=True, str_min_length=1
    )
    id: str
    game: Literal["CS2", "DOTA2"]
    lang: Literal["zh", "en"]
    text: str
    terms: list[str] = Field(min_length=1)
    forbid: list[str] = Field(default_factory=list)
    digits: list[str] | None = None
    negative: str | None = None
    repeat: int = Field(default=1, ge=1, le=10)
    overlap: str | None = None
    mixed: bool = False

    @property
    def direction(self) -> Direction:
        return Direction.INBOUND if self.lang == "en" else Direction.OUTBOUND


def load_cases(path: Path) -> list[Case]:
    cases = [
        Case.model_validate_json(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not cases or len({c.id for c in cases}) != len(cases):
        raise ValueError("语料不能为空，且 id 必须唯一")
    for group in {c.overlap for c in cases if c.overlap}:
        pair = [c for c in cases if c.overlap == group]
        if len(pair) != 2 or len({c.lang for c in pair}) != 2 or pair[0].game != pair[1].game:
            raise ValueError("每组重叠事件必须包含同一游戏的两个不同方向")
    return cases


def replay(cases: list[Case], mt: MtBackend) -> Results:
    """Replay scripted ASR finals, not live microphones or an ASR benchmark."""
    results: Results = {case.id: [] for case in cases}
    groups: dict[tuple[str | None, str], list[Case]] = defaultdict(list)
    for case in cases:
        groups[case.overlap, case.overlap or case.id].append(case)
    for group in groups.values():
        by_direction = {c.direction: c for c in group}
        terms: dict[str, str] = {}
        for case in group:
            suffix = "英中" if case.lang == "en" else "中英"
            _, pack = parse_hotword_file(hotwords_dir() / f"{case.game}_{suffix}.txt")
            terms.update(pack)

        def collect(
            direction: Direction,
            text: str,
            final: bool,
            targets: dict[Direction, Case] = by_direction,
        ) -> None:
            if final:
                results[targets[direction].id].append(text)

        callbacks = Mock(on_translated_text=collect, write_metrics=None)
        asr = Mock(configured=True, warming_up=False)
        engine = EconomyPipelineEngine(
            config=AppConfigModel(
                translation_mode="economy", economy_asr_backend="local", glossary=terms
            ),
            callbacks=callbacks,
            mt=mt,
            asr=asr,
        )
        # Both directions enter the same pending window before either is flushed.
        try:
            for case in group:
                asr.recognize.return_value = case.text
                target = "zh" if case.lang == "en" else "en"
                for _ in range(case.repeat):
                    engine._process_job(_Job(case.direction, bytes(3200), case.lang, target, False))
            engine._flush_stable_text(force=True)
        finally:
            engine.close()
    return results


def normalize(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().replace("’", "'").split())


def contains(text: str, term: str) -> bool:
    key = normalize(term)
    left = r"(?<![a-z0-9_])" if key[0].isascii() and key[0].isalnum() else ""
    right = r"(?![a-z0-9_])" if key[-1].isascii() and key[-1].isalnum() else ""
    return re.search(left + re.escape(key) + right, text) is not None


def score(cases: list[Case], outputs: Results) -> dict[str, object]:
    unknown = outputs.keys() - {case.id for case in cases}
    if unknown:
        raise ValueError("结果中包含未知语料 id")
    expected = missing = extra = hits = total = 0
    failed: dict[str, list[str]] = {}
    categories: dict[str, list[int]] = {
        key: [0, 0] for key in ("digits", "negation", "repeat", "duplex", "mixed")
    }
    for case in cases:
        events = outputs.get(case.id, [])
        problems: set[str] = set()
        expected += case.repeat
        if len(events) > case.repeat:
            extra += len(events) - case.repeat
            problems.add("extra")
        for i in range(case.repeat):
            text = normalize(events[i]) if i < len(events) else ""
            if not any(ch.isalnum() for ch in text):
                missing += 1
                problems.add("missing")
            matches = sum(contains(text, term) for term in case.terms)
            total += len(case.terms)
            hits += matches
            if matches < len(case.terms):
                problems.add("term")
            if any(contains(text, t) for t in case.forbid):
                problems.add("forbidden")
            if case.digits is not None and re.findall(r"[+-]?\d+(?:\.\d+)?", text) != case.digits:
                problems.add("digits")
            if case.negative and not contains(text, case.negative):
                problems.add("negation")
        for key, applies in (
            ("digits", case.digits is not None),
            ("negation", bool(case.negative)),
            ("repeat", case.repeat > 1),
            ("duplex", bool(case.overlap)),
            ("mixed", case.mixed),
        ):
            if applies:
                categories[key][0] += int(not problems)
                categories[key][1] += 1
        if problems:
            failed[case.id] = sorted(problems)
    return {
        "cases": len(cases),
        "passed": len(cases) - len(failed),
        "expected": expected,
        "missing": missing,
        "missing_rate": round(missing / expected, 4),
        "extra": extra,
        "terms_hit": hits,
        "terms_total": total,
        "term_rate": round(hits / total, 4),
        "category_pass_total": categories,
        "failed": failed,
    }


def frame_stats(path: Path) -> dict[str, float]:
    values = sorted(
        float(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    )
    if not values or not all(math.isfinite(v) and v > 0 for v in values):
        raise ValueError("帧时间须为有限正数，每行一个毫秒值")
    return {
        "frames": len(values),
        **{f"p{q}_ms": values[math.ceil(q * len(values) / 100) - 1] for q in (50, 95, 99)},
    }


def nllb_replay(cases: list[Case]) -> tuple[Results, int]:
    from src.engines.pipeline.model_manifests import NLLB

    mt = NllbCt2Mt(auto_download=False, device_preference="cpu")
    if not NLLB[DEFAULT_NLLB_MODEL].ready(mt.cache_dir):
        raise ValueError("本地 NLLB 600M 文件不完整或校验失败，未下载、未回退")
    mt.start()
    try:
        deadline = time.monotonic() + 120
        while mt.warming_up and time.monotonic() < deadline:
            time.sleep(0.1)
        if not mt.configured:
            raise ValueError("NLLB 未就绪，未回退")
        counted = Mock(wraps=mt, warming_up=False)
        return replay(cases, counted), counted.translate.call_count
    finally:
        mt.stop()


def load_outputs(path: Path) -> Results:
    def unique(pairs: list[tuple[str, object]]) -> dict[str, object]:
        data = dict(pairs)
        if len(data) != len(pairs):
            raise ValueError("定稿结果 id 重复；连续报点请放在同一个数组中")
        return data

    data = json.loads(path.read_bytes(), object_pairs_hook=unique)
    return TypeAdapter(Results).validate_python(data, strict=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=CORPUS)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--results", type=Path, help="外部定稿结果，JSON 对象：id → 译文数组")
    inputs.add_argument("--nllb", action="store_true", help="只用已校验的本地 NLLB 600M")
    parser.add_argument("--baseline", type=Path, help="另计一份同语料的基线结果")
    parser.add_argument("--frames", type=Path, nargs=2, metavar=("BEFORE", "AFTER"))
    args = parser.parse_args()
    offline.enable()
    logger.remove()  # No ASR text in a benchmark report or its stderr.
    try:
        cases = load_cases(args.corpus)
        calls: int | None = None
        if args.results:
            mode, results = "external", load_outputs(args.results)
        elif args.nllb:
            mode = "scripted-asr/local-nllb"
            results, calls = nllb_replay(cases)
        else:
            mt = Mock(configured=True, warming_up=False)
            mt.translate.side_effect = lambda text, **_: text
            mode, results = "scripted-asr/echo-mt", replay(cases, mt)
            calls = mt.translate.call_count
        summary = score(cases, results)
        report: dict[str, object] = {
            "mode": mode,
            "mt_calls": calls,
            "quality": summary,
            "frame_time": None,
        }
        if args.baseline:
            report["baseline"] = score(cases, load_outputs(args.baseline))
        if args.frames:
            before, after = map(frame_stats, args.frames)
            report["frame_time"] = {
                "before": before,
                "after": after,
                "p95_delta_ms": round(after["p95_ms"] - before["p95_ms"], 4),
            }
    except ValidationError:
        parser.error("语料或定稿结果格式错误，请检查字段名及类型")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return int(bool(summary["failed"]))


if __name__ == "__main__":
    raise SystemExit(main())
