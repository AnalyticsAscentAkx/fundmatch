"""The keyword pattern, and choosing a search from the SEARCH setting."""
import re

import pytest

from fundmatch import search
from fundmatch.search import BigQuerySearch, _keyword_pattern, make_search


def test_keyword_pattern_joins_lowercase_keywords():
    assert _keyword_pattern(["Metastasis", "TUMOUR"]) == "metastasis|tumour"


def test_keyword_pattern_treats_special_characters_as_plain_text():
    pattern = _keyword_pattern(["il.6"])
    assert re.search(pattern, "the role of il.6")
    assert not re.search(pattern, "the role of ilx6")


def test_keyword_pattern_without_keywords_matches_nothing():
    pattern = _keyword_pattern([])
    assert not re.search(pattern, "")
    assert not re.search(pattern, "any funding call")


def test_make_search_uses_bigquery_by_default():
    assert isinstance(make_search(), BigQuerySearch)


def test_make_search_picks_the_class_named_in_the_setting(monkeypatch: pytest.MonkeyPatch):
    class OtherSearch:
        pass

    monkeypatch.setitem(search.SEARCHES, "other", OtherSearch)
    monkeypatch.setenv("SEARCH", "other")
    assert isinstance(make_search(), OtherSearch)
    monkeypatch.setenv("SEARCH", "bigquery")
    assert isinstance(make_search(), BigQuerySearch)


def test_make_search_rejects_an_unknown_value(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("SEARCH", "nope")
    with pytest.raises(ValueError, match="nope"):
        make_search()
