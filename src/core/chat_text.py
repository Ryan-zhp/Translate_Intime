"""Local language routing and short chat forms for typed messages only."""

from __future__ import annotations

import re

from src.core.zh_chat import translate_zh_chat

# A whole message can be translated without loading a model. In a sentence,
# expand to ordinary English instead: the model still needs the surrounding syntax.
_FORMS = {
    "thk": ("thanks", "谢谢"),
    "thks": ("thanks", "谢谢"),
    "thx": ("thanks", "谢谢"),
    "thku": ("thank you", "谢谢你"),
    "w8": ("wait", "等等"),
    "ty": ("thank you", "谢谢你"),
    "tysm": ("thank you so much", "非常感谢"),
    "tyvm": ("thank you very much", "非常感谢"),
    "u": ("you", "你"),
    "pls": ("please", "请"),
    "plz": ("please", "请"),
    "sry": ("sorry", "抱歉"),
    "np": ("no problem", "没事"),
    "nvm": ("never mind", "算了"),
    "idk": ("I don't know", "我不知道"),
    "idc": ("I don't care", "我无所谓"),
    "ikr": ("I know, right", "就是啊"),
    "omw": ("on my way", "马上到"),
    "brb": ("be right back", "马上回来"),
    "afk": ("away from keyboard", "暂时离开"),
    "asap": ("as soon as possible", "尽快"),
    "rn": ("right now", "现在"),
    "btw": ("by the way", "顺便说一下"),
    "wya": ("where are you", "你在哪"),
    "wyd": ("what are you doing", "你在干什么"),
    "g2g": ("got to go", "我得走了"),
    "gtg": ("got to go", "我得走了"),
    "gg": ("good game", "打得好"),
    "wp": ("well played", "打得漂亮"),
    "ggwp": ("good game, well played", "这局打得漂亮"),
    "glhf": ("good luck and have fun", "祝好运，玩得开心"),
    "nt": ("nice try", "尽力了"),
    "gj": ("good job", "干得好"),
    "b4": ("before", "之前"),
    "gr8": ("great", "太棒了"),
    "cya": ("see you", "回头见"),
}
_SHORT = {
    "gg wp": "这局打得漂亮",
    "gl hf": "祝好运，玩得开心",
    "my bad": "我的锅",
    "mb": "我的锅",
    "ur": "你的",
    "r u ok": "你还好吗",
    "u ok": "你还好吗",
    "u2": "你也是",
    "u too": "你也是",
    "yw": "不客气",
    "wb": "欢迎回来",
    "lol": "哈哈",
    "lmao": "笑死了",
    "omg": "天啊",
    "ez": "轻松拿下",
    "gl": "祝好运",
    "hf": "玩得开心",
    "ff": "投降",
    "1hp": "只剩一滴血",
    "where r u": "你在哪",
    "sec": "等一下",
    "one sec": "等一下",
}
# Skip chat handles, links, filenames and identifiers. Avoid expanding ambiguous
# single letters (r, b, c) except in phrases with a clear reading.
_TOKEN = re.compile(
    r"(?P<skip>(?<!\S)\S*(?:https?://|www\.|@|#)\S*|`[^`]*`|(?<![\w.-])[\w.-]+\.[a-z]{2,}\b)"
    r"|(?<![\w/'-])(?:(?:thks?|thx|thank|ty)[ ,，]+(?:u|you)|r +u|u +r|[a-z0-9]+)(?![\w/'-])",
    re.IGNORECASE,
)
_THANKS = re.compile(r"(?:thks?|thx|thank|ty)[ ,，]+(?:u|you)")
_COVER = re.compile(
    r"(?:please )?(?:(can|could|would) you )?(?:please )?cover (me|us)(?:,? please)?"
)


def detect_language(text: str) -> str | None:
    """Script-based detection for supported languages; don't guess for emotes/numbers."""
    text = re.sub(r"(?:https?://|www\.|[@#])\S+", "", text, flags=re.I)
    if re.search(r"[ぁ-ゖァ-ヺｦ-ﾝ]", text):
        return "ja"
    if re.search(r"[가-힣ㄱ-ㅣᄀ-ᇿ]", text):
        return "ko"
    if re.search(r"[\u3400-\u9fff]", text):
        return "zh"
    if re.search(r"[А-Яа-яЁё]", text):
        return "ru"
    if re.search(r"[A-Za-z]", text):
        return "en"
    return None


def resolve_languages(
    text: str, source: str, target: str, *, home: str, game: str
) -> tuple[str, str]:
    if source == "auto":
        detected = detect_language(text)
        if not detected:
            raise ValueError("无法识别语言，请手动选择原文语言。")
        source = detected
    if target == "auto":
        target = game if source == home else home
    return source, target


def direct_chat_translation(text: str, source: str, target: str) -> str | None:
    """Only bypass the model for an entire short message in a known direction."""
    if len(text) > 80 or "\n" in text:
        return None
    body = text.rstrip("。！？.!?,，;；… ")
    tail = text[len(body) :]
    if source == "zh" and target == "en":
        return translate_zh_chat(body, tail)
    if source != "en" or target != "zh":
        return None
    key = " ".join(body.lower().split())
    direct = _SHORT.get(key) or (_FORMS[key][1] if key in _FORMS else None)
    if _THANKS.fullmatch(key):
        direct = "谢谢你"
    elif "cover" in key and (cover := _COVER.fullmatch(expand_chat(key))):
        # In game chat cover is tactical, not covering a surface or paying a bill.
        who = "我" if cover[2] == "me" else "我们"
        request = bool(cover[1]) or "?" in tail or "？" in tail
        direct = f"能掩护一下{who}吗" if request else f"掩护{who}"
    return direct + tail.translate(str.maketrans(".!?,;", "。！？，；")) if direct else None


def expand_chat(text: str) -> str:
    def expand(match: re.Match[str]) -> str:
        word = match[0]
        if match["skip"]:
            return word
        key = word.lower()
        if key.startswith("r "):
            return "are you"
        if key.startswith("u "):
            return "you are"
        if _THANKS.fullmatch(key):
            return "thank you"
        if key == "ur":
            # "ur team" and "ur right" are different; leave uncertain uses alone.
            following = text[match.end() :].lstrip().lower().split(maxsplit=1)
            if following:
                noun = following[0].rstrip(".,?!")
                if noun in {"team", "gun", "name", "ult", "ammo", "hp", "ping", "turn", "back"}:
                    return "your"
                if noun in {"dead", "low", "ready", "right", "late", "welcome", "alone"}:
                    return "you are"
        return _FORMS[key][0] if key in _FORMS else word

    return _TOKEN.sub(expand, text)
