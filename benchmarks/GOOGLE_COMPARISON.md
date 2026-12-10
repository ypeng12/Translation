# Comparison with Google Cloud Translation

Our OPUS-MT translators (`Helsinki-NLP/opus-mt-en-{es,fr,de}`) against Google Cloud Translation (Basic, v2) on the same 40 FLEURS recordings per language (120 samples, 375.1 s of audio). All scores use the same human reference translations. The English recognizer is `openai/whisper-base.en`, with the `pause` segmentation strategy.

## Systems

| System | Translator input |
| --- | --- |
| Ours, recognized English | Our cleaned Whisper output |
| Google, recognized English | The identical text, so only the translator differs |
| Ours, human English | The human English transcript (our ceiling) |
| Google, human English | The human English transcript (Google's ceiling) |

## Results

| Lang | System | chrF++ | BLEU | COMET |
| --- | --- | ---: | ---: | ---: |
| es | Ours, recognized English | 48.06 | 19.34 | 0.772 |
| es | Google, recognized English | 52.19 | 26.63 | 0.830 |
| es | Ours, human English | 51.49 | 24.61 | 0.841 |
| es | Google, human English | 56.93 | 32.37 | 0.870 |
| fr | Ours, recognized English | 60.48 | 37.76 | 0.786 |
| fr | Google, recognized English | 61.59 | 37.39 | 0.847 |
| fr | Ours, human English | 67.74 | 47.57 | 0.864 |
| fr | Google, human English | 67.87 | 46.88 | 0.888 |
| de | Ours, recognized English | 55.55 | 27.65 | 0.780 |
| de | Google, recognized English | 60.61 | 34.86 | 0.862 |
| de | Ours, human English | 60.54 | 34.48 | 0.847 |
| de | Google, human English | 66.62 | 43.78 | 0.897 |

## Google minus ours on the same recognized English

| Lang | chrF++ | BLEU | COMET |
| --- | ---: | ---: | ---: |
| es | +4.13 | +7.29 | +0.058 |
| fr | +1.11 | -0.37 | +0.061 |
| de | +5.06 | +7.21 | +0.082 |

## Reading the numbers

- **French is close on string metrics but not on COMET.** Google leads by 1.1 chrF++ and trails by 0.4 BLEU, which is within the noise of 40 sentences, yet COMET favours Google by 0.062, so the neural metric sees a quality gap the overlap metrics miss.
- **COMET favours Google in every language.** The margin on recognized English is 0.058 (es), 0.062 (fr) and 0.082 (de). By COMET, Google on recognized English beats our translator on the human transcript only in German (0.862 vs 0.847); in Spanish (0.830 vs 0.841) and French (0.847 vs 0.864) it does not.
- **Spanish and German favour Google.** The gap is 4 to 5 chrF++ and about 7 BLEU on identical input.
- **Recognition costs us more than translation in French.** Moving from human to recognized English loses 7.3 chrF++ for ours and 6.3 for Google, so the recognizer limits French more than the translator does.
- **By chrF++, Google on our recognized English beats our translator on the human transcript** in Spanish (52.19 vs 51.49) and German (60.61 vs 60.54), so a stronger translator would offset the recognition loss there. COMET confirms this only for German.
- **Scope:** 40 sentences per language, one reference each, chrF++, BLEU and COMET (`Unbabel/wmt22-comet-da`). Differences under about 1 point should not be treated as real.

## Reproduce

```bash
export GOOGLE_API_KEY="..."
live-translate compare-google outputs/large-pause.json --comet \
  --output outputs/google-comparison.json --cache outputs/google-cache.json
```

Raw output with every hypothesis: [results/google-comparison.json](results/google-comparison.json). Only public test text is sent to Google, and reruns use the cache.
