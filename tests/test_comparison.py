import json

import httpx
import pytest

from speech_translate.comparison import GoogleTranslator, compare, markdown_table


def report():
    samples = []
    for language in ("es", "fr"):
        for i in range(3):
            samples.append({"id": f"s{i}", "language": language, "reference_english": f"Gold {i}.",
                            "english": f"Heard {i}.", "translation": f"{language}-ours-{i}",
                            "gold_text_translation": f"{language}-ours-gold-{i}",
                            "reference": f"{language}-ref-{i}"})
    return {"config": {"asr": "fake"}, "samples": samples}


def mock_client(calls, status=200):
    def handler(request):
        calls.append(request)
        if status != 200:
            return httpx.Response(status, json={"error": {"message": "API key not valid"}})
        body = json.loads(request.content)
        return httpx.Response(200, json={"data": {"translations": [
            {"translatedText": f"{body['target']}-google:{text}"} for text in body["q"]]}})
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_google_translator_batches_caches_and_hides_the_key(tmp_path):
    calls, cache = [], tmp_path / "cache.json"
    translator = GoogleTranslator("secret-key", cache, mock_client(calls))
    assert translator(["A", "B", "A"], "es") == ["es-google:A", "es-google:B", "es-google:A"]
    assert len(calls) == 1 and json.loads(calls[0].content)["q"] == ["A", "B"]
    assert calls[0].headers["x-goog-api-key"] == "secret-key"
    assert "secret-key" not in str(calls[0].url) and "key=" not in str(calls[0].url)
    assert "secret-key" not in cache.read_text()
    # A new instance reuses the cache and needs neither the network nor a key.
    again = GoogleTranslator(None, cache, mock_client(calls))
    again.api_key = None
    assert again(["B"], "es") == ["es-google:B"] and len(calls) == 1


def test_google_translator_errors_do_not_leak_credentials(monkeypatch):
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    with pytest.raises(ValueError, match="GOOGLE_API_KEY"):
        GoogleTranslator(None, None, mock_client([]))(["x"], "es")
    with pytest.raises(ValueError) as error:
        GoogleTranslator("secret-key", None, mock_client([], status=403))(["x"], "es")
    assert "API key not valid" in str(error.value) and "secret-key" not in str(error.value)


def test_compare_scores_four_systems_and_marks_google_difference():
    result = compare(report(), GoogleTranslator("k", None, mock_client([])), ("es", "fr"))
    es = result["languages"]["es"]
    assert set(es["scores"]) == {"ours_asr", "google_asr", "ours_gold", "google_gold"}
    assert es["hypotheses"]["google_asr"][0] == "es-google:Heard 0."
    assert es["hypotheses"]["google_gold"][1] == "es-google:Gold 1."
    assert es["count"] == 3
    assert es["google_minus_ours_chrf_pp"] == pytest.approx(
        es["scores"]["google_asr"]["chrf_pp"] - es["scores"]["ours_asr"]["chrf_pp"])
    table = markdown_table(result)
    assert "| es | Google, recognized English |" in table and "COMET" not in table
    with pytest.raises(ValueError):
        compare(report(), GoogleTranslator("k", None, mock_client([])), ("de",))
