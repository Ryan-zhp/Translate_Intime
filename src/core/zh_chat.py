"""Short Chinese game-chat reactions. Never replace a substring inside a sentence."""

from __future__ import annotations

import re

# Full clauses only: 服了药, 我不服了 and 我服了你的技术 are not standalone reactions.
_REACTION = re.compile(r"我?(?:也?真(?:的|是|的是)?|也是|也|都|彻底)?服了[啊呀啦]?")
_PRAISE = {
    "太强了": "That was insane",
    "你太强了": "You're so good",
    "你也太强了": "You're insanely good",
    "你真厉害": "You're really good",
    "你太厉害了": "You're amazing",
    "这波太强了": "What a play",
    "这波操作太强了": "What a play",
    "这操作太强了": "What a play",
    "这波太秀了": "What a play",
    "打得漂亮": "Well played",
}
_COMPLAINT = {
    "这怎么又掉线了": "Why did I disconnect again?",
    "怎么又掉线了": "Why did I disconnect again?",
    "又掉线了": "Disconnected again",
    "又输了": "We lost again",
    "怎么又是我": "Why me again?",
    "这都能输": "How did we lose that?",
    "这也能输": "How did we lose that?",
    "这也太离谱了": "That's ridiculous",
    "太离谱了": "That's ridiculous",
    "别送了": "Stop feeding",
    "别再送了": "Stop feeding",
}
_SHORT = {
    "掩护我": "Cover me",
    "请掩护我": "Please cover me",
    "我的锅": "My bad",
    "这波我的": "That one's on me",
    "这波我的锅": "That one's on me",
    "这波我背锅": "That one's on me",
    "我人麻了": "I'm so done",
    "人麻了": "I'm so done",
    "我裂开了": "I'm losing it",
    "我真无语了": "I have no words",
    "我真的无语了": "I have no words",
    "无语了": "I have no words",
    "笑死我了": "I'm dying laughing",
    "笑死了": "Lmao",
    "绷不住了": "I can't even",
    "别上头": "Don't get carried away",
    "稳住": "Stay calm",
    "我来开团": "I'll engage",
    "这波我没打好": "I messed up that fight",
    "下次我来开团": "I'll engage next time",
    "你们先打": "Go ahead without me",
    "我马上就到": "I'll be right there",
}
_TO_EN = str.maketrans("。！？，；", ".!?,;")


def _render(phrase: str, punctuation: str) -> str:
    tail = punctuation.translate(_TO_EN)
    if phrase.endswith("?") and tail.startswith(("?", ".")):
        tail = tail[1:]
    return phrase + tail


def translate_zh_chat(body: str, tail: str) -> str | None:
    """Respect explicit praise; use the exasperated reading for a lone 服了 in chat."""
    if _REACTION.fullmatch(body):
        return _render("I'm so done", tail)
    if phrase := _SHORT.get(body) or _COMPLAINT.get(body) or _PRAISE.get(body):
        return _render(phrase, tail)

    # Recognize either order, but never discard an unknown clause or guess its tone.
    parts = re.split(r"\s*([，,。！!？?；;]+)\s*", body)
    if len(parts) != 3:
        return None
    left, sep, right = parts
    if left in _SHORT and right in _SHORT:
        start, end = _SHORT[left], _SHORT[right]
    else:
        first = bool(_REACTION.fullmatch(left))
        if not first and not _REACTION.fullmatch(right):
            return None
        context = right if first else left
        if context in _PRAISE:
            reaction, other = "Respect", _PRAISE[context]
        elif context in _COMPLAINT:
            reaction, other = "I'm so done", _COMPLAINT[context]
        else:
            return None
        start, end = (reaction, other) if first else (other, reaction)
    boundary = sep.strip(",，;；") or ("" if start.endswith("?") else ".")
    return f"{_render(start, boundary)} {_render(end, tail)}"


# For a longer complaint, clarify only an isolated reaction for the model. Do not
# label an unknown context as frustration or touch embedded words like 说服了.
_FRUSTRATION = re.compile(
    r"(?:又|一直|老是)(?:掉线|断线|卡住|闪退|送人头|挂机)|(?:匹配|队友|网络).{0,8}(?:有问题|太差|太坑|真烂)"
)


def clarify_reaction(text: str) -> str:
    if "服了" not in text or len(text) > 120 or "\n" in text:
        return text
    body = text.rstrip("。！？.!?…")
    parts = re.split(r"([，,。！？!?；;]+)", body)
    if len(parts) != 3:
        return text
    for index in (0, 2):
        phrase, context = parts[index].strip(), parts[2 - index]
        if _REACTION.fullmatch(phrase) and _FRUSTRATION.search(context):
            parts[index] = parts[index].replace(phrase, "我受够了")
            return "".join(parts) + text[len(body) :]
    return text
