"""Keep high-impact information in unambiguous, complete tactical callouts."""

from unittest.mock import Mock

import pytest

from src.engines.pipeline.nllb_mt import NllbCt2Mt


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("我正在拆弹！", "I am defusing the bomb!"),
        ("他们在拆炸弹", "They are defusing the bomb."),
        ("还有 12.5 秒就爆炸了。", "It will explode in 12.5 seconds."),
        ("还有十六秒就爆炸", "It will explode in 16 seconds."),
        ("我们从右侧绕过去！", "We are going around on the right!"),
        ("别扔闪光弹", "Don't throw a flashbang."),
        ("不要丢手雷！", "Don't throw a grenade!"),
        ("不要扔烟雾弹。", "Don't throw a smoke grenade."),
        ("左边有两个敌人", "There are 2 enemies on the left."),
        ("右侧有一名敌人！", "There is 1 enemy on the right!"),
        ("还有一秒就爆炸了", "It will explode in 1 second."),
        ("投掷一颗手雷！", "Throw a grenade!"),
        ("扔烟雾弹", "Throw a smoke grenade."),
        ("不要扔一枚手雷", "Don't throw a grenade."),
        ("扔一枚手雷？", None),
        ("如果扔一枚手雷", None),
        ("“扔一枚手雷”", None),
        ("扔一枚手雷，再撤退。", None),
        ("不是让你扔手雷。", None),
        ("扔两枚手雷", None),
        ("扔一颗燃烧瓶", None),
        ("扔一枚__G0__", None),
        ("他们正在拆弹吗？", None),
        ("他们没在拆炸弹", None),
        ("还有二三秒就爆炸了", None),
        ("不要丢__G0__。", None),
        ("别扔手雷，先等我。", None),
        ("他们正在拆弹？", None),
        ("从左边绕过去看风景", None),
        ("不要丢手雷给他", None),
        ("她正在拆弹", "She is defusing the bomb."),
        ("十还有四秒就开始", None),
        ("还有二十秒就开始", "It will start in 20 seconds."),
        ("左边有1.5个敌人", None),
        ("我们从左边绕过去，如果安全的话", None),
        ("还有0秒就爆炸", None),
    ],
)
def test_chinese_callouts(source, expected):
    mt = NllbCt2Mt(auto_download=False)
    mt._started = mt._ready = True
    mt._translate_locked = Mock(return_value="fallback")
    assert mt.translate(source, source_lang="zh", target_lang="en") == (expected or "fallback")
    assert mt._translate_locked.call_count == int(expected is None)
    assert mt.translate(source, source_lang="zh", target_lang="ja") == "fallback"


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("Cover us while we reload!", "我们换弹时掩护我们！"),
        ("DON’T THROW A FLASHBANG!", "别扔闪光弹！"),
        ("Do not throw a smoke grenade.", "别扔烟雾弹。"),
        ("THREE ENEMIES ON THE RIGHT!", "右边有3个敌人！"),
        ("One enemy on the left", "左边有1个敌人。"),
        ("TOSS  A   FLASHBANG!", "扔一枚闪光弹！"),
        ("Throw a grenade?", None),
        ("If you throw a grenade", None),
        ('"Throw a grenade."', None),
        ("Throw a grenade and run.", None),
        ("Never throw a grenade.", None),
        ("Throw two grenades.", None),
        ("Throw the grenade.", None),
        ("Throw a __G0__.", None),
        ("Cover me while we reload", None),
        ("No enemies on the left", None),
        ("Do not throw a smoke grenade unless I say so", None),
        ("Two enemies on the right?", None),
    ],
)
def test_english_callouts(source, expected):
    mt = NllbCt2Mt(auto_download=False)
    mt._started = mt._ready = True
    mt._translate_locked = Mock(return_value="fallback")
    assert mt.translate(source, source_lang="en", target_lang="zh") == (expected or "fallback")
    assert mt._translate_locked.call_count == int(expected is None)


def test_callouts_do_not_override_disabled_model():
    mt = NllbCt2Mt(auto_download=False)
    assert not mt.translate("他们在拆弹", source_lang="zh", target_lang="en")


def test_explicit_glossary_takes_priority_over_callouts():
    from src.engines.pipeline.glossary import Glossary

    mt = NllbCt2Mt(auto_download=False)
    mt._started = mt._ready = True
    mt._translate_locked = Mock(return_value="Don't throw __G0__.")
    for key, value in [("别扔手雷", "Hold fire"), ("手雷", "my grenade")]:
        result = Glossary({key: value}).translate(
            mt, "别扔手雷", source_lang="zh", target_lang="en"
        )
        assert result == ("Hold fire" if key == "别扔手雷" else "Don't throw my grenade.")
    mt._translate_locked.assert_called_once()


@pytest.mark.parametrize(
    ("item", "classifier", "english"),
    [
        ("手雷", "枚", "grenade"),
        ("闪光弹", "枚", "flashbang"),
        ("烟雾弹", "枚", "smoke grenade"),
        ("燃烧瓶", "个", "Molotov cocktail"),
        ("诱饵弹", "枚", "decoy grenade"),
    ],
)
def test_throw_commands_keep_item_and_polarity(item, classifier, english):
    from src.engines.pipeline.callouts import translate_callout

    for zh, en in [
        (f"扔一{classifier}{item}。", f"Throw a {english}."),
        (f"别扔{item}！", f"Don't throw a {english}!"),
    ]:
        assert translate_callout(zh, "zh", "en") == en
        assert translate_callout(en, "en", "zh") == zh


def test_positive_throw_respects_explicit_glossary_and_raw_mode():
    from src.engines.pipeline.glossary import Glossary

    mt = NllbCt2Mt(auto_download=False)
    mt._started = mt._ready = True
    mt._translate_locked = Mock(side_effect=["Throw a __G0__.", "raw"])
    text = "扔一枚手雷。"
    assert (
        Glossary({"扔一枚手雷": "Custom"}).translate(mt, text, source_lang="zh", target_lang="en")
        == "Custom。"
    )
    assert (
        Glossary({"手雷": "frag"}).translate(mt, text, source_lang="zh", target_lang="en")
        == "Throw a frag."
    )
    assert mt._translate_locked.call_args.args == ("扔一枚__G0__。",)
    assert mt.translate(text, source_lang="zh", target_lang="en", use_callouts=False) == "raw"
    assert mt._translate_locked.call_args.args == (text,)
