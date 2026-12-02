"""Tests for nepsent.cleaning."""
import pandas as pd

from nepsent.cleaning import clean_text, is_retweet, map_labels


def test_keeps_vowel_signs_and_virama():
    # matras (ि ी ु ू े ै ो ौ ं ँ ः) and virama (्) must survive unchanged
    words = "किताब नेपाली कुरा पूर्व सेवा कैलाश कोशी गौरव संसद चाँद दुःख विद्यालय"
    assert clean_text(words) == words


def test_removes_urls_mentions_hashtags():
    assert clean_text("@user नमस्ते https://t.co/abc #चुनाव www.x.com साथी") == "नमस्ते साथी"


def test_removes_latin_and_digits():
    assert clean_text("COVID 19 को ३ हजार केस २०२२") == "को हजार केस"


def test_danda_becomes_space():
    assert clean_text("राम्रो।नराम्रो॥") == "राम्रो नराम्रो"


def test_zero_width_joiner_deleted_not_split():
    assert clean_text("क‍ष") == "कष"
    assert clean_text("क्‌ष") == "क्ष"


def test_emoji_and_whitespace():
    assert clean_text("  राम्रो 😀😀\n\t काम  ") == "राम्रो काम"


def test_non_string_and_empty():
    assert clean_text(None) == ""
    assert clean_text(float("nan")) == ""
    assert clean_text("hello world 123") == ""


def test_nfc_normalization():
    # decomposed and composed forms clean to the same string
    assert clean_text("क़") == clean_text("क़")


def test_is_retweet():
    assert is_retweet("RT @abc: नमस्ते")
    assert is_retweet("  RT @abc नमस्ते")
    assert not is_retweet("नमस्ते RT @abc")
    assert not is_retweet(None)


def test_map_labels():
    assert map_labels("nepcov", pd.Series(["-1", "0", "1", "positive\"\""])).tolist()[:3] == ["negative", "neutral", "positive"]
    assert map_labels("nepcov", pd.Series(["positive\"\""])).isna().all()
    assert map_labels("nepelec", pd.Series([0, 1, 2, 3])).tolist()[:3] == ["neutral", "positive", "negative"]
    assert pd.isna(map_labels("nepelec", pd.Series([3])).iloc[0])
