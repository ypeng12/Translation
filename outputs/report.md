## Accuracy: gold-text vs raw ASR vs cleaned ASR (chrF++)

| Run | Lang | Gold text | Raw ASR | Cleaned ASR | Cleaning delta | Accuracy ratio | Target ≥ 80% | COMET (cleaned) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| eval-pause | es | 44.95 | 44.49 | 44.49 | +0.00 | 99.0% | yes | 0.862 |
| eval-pause | fr | 59.80 | 56.95 | 56.95 | +0.00 | 95.2% | yes | 0.845 |
| eval-pause | de | 63.07 | 59.01 | 59.01 | +0.00 | 93.5% | yes | 0.875 |
| eval-fixed | es | 44.95 | 44.51 | 44.48 | -0.03 | 98.9% | yes | not run |
| eval-fixed | fr | 59.80 | 54.36 | 54.32 | -0.04 | 90.8% | yes | not run |
| eval-fixed | de | 63.07 | 58.87 | 58.87 | +0.00 | 93.3% | yes | not run |
| eval-punct | es | 44.95 | 44.49 | 44.49 | +0.00 | 99.0% | yes | not run |
| eval-punct | fr | 59.80 | 56.95 | 56.95 | +0.00 | 95.2% | yes | not run |
| eval-punct | de | 63.07 | 59.01 | 59.01 | +0.00 | 93.5% | yes | not run |

## Speed: real-time factor and time per step

| Run | Lang | Audio s | RTF | ASR s | Cleanup s | Translation s | Bottleneck |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| eval-pause | es | 35.5 | 0.078 | 1.55 | 0.000 | 1.06 | ASR (59%) |
| eval-pause | fr | 35.5 | 0.063 | 0.95 | 0.000 | 1.16 | Translation (55%) |
| eval-pause | de | 35.5 | 0.061 | 0.97 | 0.000 | 1.04 | Translation (52%) |
| eval-fixed | es | 35.5 | 0.068 | 1.11 | 0.001 | 1.18 | Translation (52%) |
| eval-fixed | fr | 35.5 | 0.070 | 1.09 | 0.000 | 1.26 | Translation (54%) |
| eval-fixed | de | 35.5 | 0.066 | 1.10 | 0.000 | 1.11 | Translation (50%) |
| eval-punct | es | 35.5 | 0.065 | 0.99 | 0.000 | 1.17 | Translation (54%) |
| eval-punct | fr | 35.5 | 0.066 | 0.97 | 0.000 | 1.24 | Translation (56%) |
| eval-punct | de | 35.5 | 0.063 | 0.98 | 0.000 | 1.11 | Translation (53%) |

## ASR error analysis (names, numbers, negations)

**eval-pause**: 2 of 4 recordings have word errors; names: 1, numbers: 1, negations: 0.
- `fleurs-test-1980`: said “one hundred percent” → heard “100%”
- `fleurs-test-1669`: said “shekhar” → heard “shikar”
- `fleurs-test-1669`: said “the” → heard “that”
**eval-fixed**: 2 of 4 recordings have word errors; names: 1, numbers: 1, negations: 0.
- `fleurs-test-1980`: said “hundred percent” → heard “100%”
- `fleurs-test-1669`: said “shekhar” → heard “shikar”
- `fleurs-test-1669`: said “the” → heard “that”
**eval-punct**: 2 of 4 recordings have word errors; names: 1, numbers: 1, negations: 0.
- `fleurs-test-1980`: said “one hundred percent” → heard “100%”
- `fleurs-test-1669`: said “shekhar” → heard “shikar”
- `fleurs-test-1669`: said “the” → heard “that”
