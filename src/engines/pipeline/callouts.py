"""Closed, compositional translations for short bilingual tactical reports.

Never reconstruct missing information from an ASR hypothesis. Only an entire,
unambiguous statement may bypass the small NLLB model. Glossary placeholders,
questions, conditions, quotes and additional clauses fall through unchanged.
"""

from __future__ import annotations

import re

_SIDE = {"左": "left", "右": "right"}
_SUBJECT = {
    "我": "I am",
    "我们": "We are",
    "他": "He is",
    "她": "She is",
    "他们": "They are",
    "她们": "They are",
    "对方": "The enemy is",
    "敌人": "The enemy is",
}
_THROWABLE = {
    "手雷": "grenade",
    "烟雾弹": "smoke grenade",
    "闪光弹": "flashbang",
    "燃烧瓶": "Molotov cocktail",
    "诱饵弹": "decoy grenade",
}
_EN_COUNTS = [
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
]
_ZH_DIGITS = "零一二三四五六七八九"


def _number(token: str) -> str | None:
    if re.fullmatch(r"[1-9][0-9]{0,2}(?:\.[0-9]{1,2})?", token):
        return token
    if token in _EN_COUNTS[1:]:
        return str(_EN_COUNTS.index(token))
    if token == "两":
        return "2"
    if re.fullmatch("[一二三四五六七八九]", token):
        return str(_ZH_DIGITS.index(token))
    if re.fullmatch("[一二三四五六七八九]?十[一二三四五六七八九]?", token):
        tens, units = token.split("十")
        return str(
            10 * (_ZH_DIGITS.index(tens) if tens else 1) + (_ZH_DIGITS.index(units) if units else 0)
        )
    return None


def _zh_to_en(text: str) -> str | None:
    if match := re.fullmatch(r"(我|我们|他|她|他们|她们|对方|敌人)(?:正在|在)拆(?:炸弹|弹)", text):
        return f"{_SUBJECT[match[1]]} defusing the bomb"
    if (
        match := re.fullmatch(
            r"还有 *([0-9.一二两三四五六七八九十]+) *秒就(爆炸|开始|结束|复活)了?", text
        )
    ) and (amount := _number(match[1])):
        verb = {"爆炸": "explode", "开始": "start", "结束": "end", "复活": "respawn"}[match[2]]
        action = "Respawn" if verb == "respawn" else f"It will {verb}"
        return f"{action} in {amount} second" + ("" if amount == "1" else "s")
    if (match := re.fullmatch(r"(.{1,2})从([左右])[边侧]绕过去", text)) and (
        subject := _SUBJECT.get(match[1])
    ):
        return f"{subject} going around on the {_SIDE[match[2]]}"
    if match := re.fullmatch(r"(别|不要|禁止)?(?:扔|丢|投掷)(一[枚颗个])?(.{2,3})", text):
        negative, classifier, name = match.groups()
        if name == "燃烧瓶" and classifier in ("一枚", "一颗"):
            return None
        if item := _THROWABLE.get(name):
            action = "Don't throw" if negative else "Throw"
            return f"{action} a {item}"
    if match := re.fullmatch(r"([左右])[边侧]有 *(.{1,3}) *[个名]敌人", text):
        count = _number(match[2])
        if count and count.isdigit():
            noun = "is 1 enemy" if count == "1" else f"are {count} enemies"
            return f"There {noun} on the {_SIDE[match[1]]}"
    return None


def _en_to_zh(text: str) -> str | None:
    if match := re.fullmatch(r"cover (me while i|us while we) reload", text):
        who = "我" if match[1].startswith("me") else "我们"
        return f"{who}换弹时掩护{who}"
    if match := re.fullmatch(r"(don't |do not )?(?:throw|toss) (a |the )?(.+)", text):
        negative, article, name = match.groups()
        if not negative and article != "a ":
            return None
        for zh, en in _THROWABLE.items():
            if en.lower() == name:
                classifier = "个" if zh == "燃烧瓶" else "枚"
                return f"别扔{zh}" if negative else f"扔一{classifier}{zh}"
    if match := re.fullmatch(r"([a-z0-9]+) (enemy|enemies) on (?:the )?(left|right)", text):
        count = _number(match[1])
        if count and (count == "1") == (match[2] == "enemy"):
            return ("左" if match[3] == "left" else "右") + f"边有{count}个敌人"
    return None


def translate_callout(text: str, source: str, target: str) -> str | None:
    if not text or len(text) > 80 or "\n" in text or "\r" in text:
        return None
    text = text.strip()
    emphatic = text.endswith(("!", "！"))
    body = text[:-1] if text.endswith(("。", ".", "!", "！")) else text
    if (source, target) == ("zh", "en"):
        result = _zh_to_en(body.strip())
        punctuation = "!" if emphatic else "."
    elif (source, target) == ("en", "zh"):
        result = _en_to_zh(" ".join(body.lower().replace("’", "'").split()))
        punctuation = "！" if emphatic else "。"
    else:
        return None
    return result + punctuation if result else None
