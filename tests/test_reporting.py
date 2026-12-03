import pytest

from speech_translate.reporting import (
    analyze_errors,
    markdown_report,
    rating_sheet,
    summarize_ratings,
)


def language_report(**overrides):
    item = {"count": 2, "scores": {
        "gold_text": {"chrf_pp": 50.0, "bleu": 20.0},
        "raw_asr": {"chrf_pp": 44.0, "bleu": 15.0},
        "processed": {"chrf_pp": 48.0, "bleu": 18.0, "comet": 0.81}},
        "accuracy_ratio_chrf_pp": .96, "ratio_target_met": True, "cleaning_delta_chrf_pp": 4.0,
        "audio_seconds": 10.0, "rtf": .5, "asr_seconds": 3.0, "processing_seconds": .01,
        "translation_seconds": 2.0}
    return {"languages": {"es": {**item, **overrides}}, "samples": [
        {"id": str(i), "language": "es", "reference_english": "I did not meet Sarah in 2019.",
         "raw_english": "I did meet Sara in 2018.", "english": "I did meet Sara in 2018.",
         "translation": f"hola {i}"} for i in range(30)]}


def test_error_analysis_flags_names_numbers_and_negation():
    result = analyze_errors("I did not meet Sarah in 2019.", "I did meet Sara in 2018.")
    assert result["negation_mismatch"] and result["number_mismatch"]
    assert result["name_errors"] == ["sarah"]
    assert analyze_errors("Hello there.", "hello there")["word_errors"] == 0


def test_markdown_report_has_accuracy_speed_and_error_sections():
    text = markdown_report({"held-out": language_report()})
    assert "| held-out | es | 50.00 | 44.00 | 48.00 | +4.00 | 96.0% | yes | 0.810 |" in text
    assert "ASR (60%)" in text
    assert "negations: 30" in text


def test_rating_sheet_samples_20_per_language_and_summary_validates(tmp_path):
    path = tmp_path / "rating.csv"
    rows = rating_sheet(language_report(), path)
    assert len(rows) == 20
    assert summarize_ratings(path)["es"] == {"rated": 0, "unrated": 20, "fluency": None,
                                             "adequacy": None, "mean": None, "target_met": False}
    text = path.read_text().replace(",,,\n", ",5,3,\n", 1)
    path.write_text(text)
    assert summarize_ratings(path)["es"]["mean"] == 4.0
    path.write_text(path.read_text().replace(",5,3,", ",9,3,"))
    with pytest.raises(ValueError):
        summarize_ratings(path)
