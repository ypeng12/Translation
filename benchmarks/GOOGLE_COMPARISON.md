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

| Lang | System | chrF++ | BLEU |
| --- | --- | ---: | ---: |
| es | Ours, recognized English | 48.06 | 19.34 |
| es | Google, recognized English | 52.19 | 26.63 |
| es | Ours, human English | 51.49 | 24.61 |
| es | Google, human English | 56.93 | 32.37 |
| fr | Ours, recognized English | 60.48 | 37.76 |
| fr | Google, recognized English | 61.59 | 37.39 |
| fr | Ours, human English | 67.74 | 47.57 |
| fr | Google, human English | 67.87 | 46.88 |
| de | Ours, recognized English | 55.55 | 27.65 |
| de | Google, recognized English | 60.61 | 34.86 |
| de | Ours, human English | 60.54 | 34.48 |
| de | Google, human English | 66.62 | 43.78 |

## Google minus ours on the same recognized English

| Lang | chrF++ | BLEU |
| --- | ---: | ---: |
| es | +4.13 | +7.29 |
| fr | +1.11 | -0.37 |
| de | +5.06 | +7.21 |

## Reading the numbers

- **French is a tie.** Google leads by 1.1 chrF++ and trails by 0.4 BLEU, which is within the noise of 40 sentences.
- **Spanish and German favour Google.** The gap is 4 to 5 chrF++ and about 7 BLEU on identical input.
- **Recognition costs us more than translation in French.** Moving from human to recognized English loses 7.3 chrF++ for ours and 6.3 for Google, so the recognizer limits French more than the translator does.
- **Google on our recognized English beats our translator on the human transcript** in Spanish (52.19 vs 51.49) and German (60.61 vs 60.54), so a stronger translator would offset the recognition loss in those two languages.
- **Scope:** 40 sentences per language, one reference each, chrF++ and BLEU only. COMET was not run for Google. Differences under about 1 point should not be treated as real.

## Reproduce

```bash
export GOOGLE_API_KEY="..."
live-translate compare-google outputs/large-pause.json \
  --output outputs/google-comparison.json --cache outputs/google-cache.json
```

Raw output with every hypothesis: [results/google-comparison.json](results/google-comparison.json). Only public test text is sent to Google, and reruns use the cache.
