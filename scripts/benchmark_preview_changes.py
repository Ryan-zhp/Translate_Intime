"""Scripted ASR corrections through the replay policy and a local MT, without audio."""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from unittest.mock import Mock

from scripts.benchmark_local import verified_mt
from scripts.preview_probe import FirstTranslationEngine
from scripts.replay_coverage import percentiles
from src.core.latency import CaptionTrace
from src.engines.base import EngineCallbacks
from src.engines.pipeline.engine import _PreviewState
from src.engines.pipeline.mt import MtBackend
from src.models.config import AppConfigModel
from src.models.enums import Direction
from src.utils import offline
from src.utils.logger import logger


@dataclass(frozen=True)
class Change:
    name: str
    initial: str
    correction: str
    old_marker: str
    new_marker: str
    context: str = ""

    def matches(self, translation: str, *, corrected: bool) -> bool:
        text = translation.casefold().replace("’", "'")
        required, forbidden = self.old_marker, self.new_marker
        if corrected:
            required, forbidden = forbidden, required
        # An empty pattern is the affirmative side of a polarity switch.
        return bool(
            re.search(self.context, text)
            and re.search(required, text)
            and not (forbidden and re.search(forbidden, text))
        )


_NEG_ZH = "不|别|勿|禁止|莫|没"
_NEG_EN = r"\b(?:no|not|never|avoid|stop|cannot|[a-z]+n't)\b"
CHANGES = (
    Change("en_direction", "Turn left.", "Turn right.", "左", "右"),
    Change("en_add_not", "Open the gate.", "Don't open the gate.", "", _NEG_ZH, "开"),
    Change("en_remove_not", "Do not shoot.", "Shoot now.", _NEG_ZH, "", "射|开火|开枪"),
    Change("en_number", "Wait fifteen seconds.", "Wait fifty seconds.", "十五|15", "五十|50"),
    Change("zh_direction", "向左转。", "向右转。", r"\bleft\b", r"\bright\b"),
    Change("zh_add_not", "打开大门。", "别打开大门。", "", _NEG_EN, r"\bopen\b"),
    Change("zh_remove_not", "不要开枪。", "现在开枪。", _NEG_EN, "", r"\b(?:fire|shoot)\b"),
    Change("zh_number", "等十五秒。", "等五十秒。", r"\b(?:fifteen|15)\b", r"\b(?:fifty|50)\b"),
)


def measure(mt: MtBackend) -> dict[str, object]:
    outputs: list[str] = []
    callbacks = EngineCallbacks(*(Mock() for _ in range(8)))
    callbacks.on_translated_text = lambda _d, text, _final: outputs.append(text)
    engine = FirstTranslationEngine(
        config=AppConfigModel(
            translation_mode="economy",
            source_language="zh",
            target_language="en",
            economy_asr_backend="local",
            economy_mt_backend="hymt",
            economy_hymt_model="hy-mt3-1.8b",
            economy_mt_cache_size=0,
            hotwords=[],
        ),
        callbacks=callbacks,
        one_key_revision=True,
        mt=mt,
    )
    engine._active.update(Direction)
    cases = {}
    elapsed = []
    try:
        for case in CHANGES:
            d = Direction.INBOUND if case.name.startswith("en_") else Direction.OUTBOUND
            engine._preview_gen[d] += 1
            state = _PreviewState(generation=engine._preview_gen[d], chunk_seq=engine._chunk_seq[d])
            caption = CaptionTrace(time.monotonic())
            outputs.clear()
            for text in (case.initial, case.correction):
                started = time.perf_counter()
                engine._present_preview(d, state, engine._session(d), caption, text, b"", started)
            revised = len(outputs) == 2 and state.translated_for == case.correction
            if revised:
                elapsed.append(round((time.perf_counter() - started) * 1000))
            cases[case.name] = {
                "revised": revised,
                "marker_match": revised
                and case.matches(outputs[0], corrected=False)
                and case.matches(outputs[1], corrected=True),
            }
        return {"cases": cases, "revision_ms": percentiles(elapsed)}
    finally:
        engine.close()


def main() -> None:
    offline.enable()
    logger.remove()
    mt = verified_mt("hy-mt3-1.8b")
    mt.start()
    try:
        deadline = time.monotonic() + 90
        while mt.warming_up and time.monotonic() < deadline:
            time.sleep(0.05)
        if not mt.configured:
            raise RuntimeError("本地翻译模型未就绪")
        print(json.dumps(measure(mt), indent=2))
    finally:
        mt.stop()


if __name__ == "__main__":
    main()
