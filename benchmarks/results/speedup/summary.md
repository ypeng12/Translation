| Setting | Config | WER % | ASR RTF | Speedup | Encoder share | Same text as baseline | ES chrF++ | FR chrF++ | DE chrF++ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| cuda-fp16 | base | 10.00 | 0.031 | — | 3% | — | 48.12 | 60.22 | 55.59 |
| cuda-fp16 | base+spec | 10.00 | 0.050 | 0.62× | 3% | 40/40 | 48.12 | 60.22 | 55.59 |
| cuda-fp16 | small | 6.89 | 0.056 | — | 5% | — | 48.81 | 63.10 | 55.74 |
| cuda-fp16 | small+spec | 6.89 | 0.052 | 1.07× | 6% | 39/40 | 48.80 | 63.09 | 55.70 |
| cuda-fp16 | large-v2 | 5.67 | 0.135 | — | 9% | — | 49.28 | 63.55 | 57.33 |
| cuda-fp16 | large-v2+spec | 5.67 | 0.103 | 1.31× | 24% | 40/40 | 49.28 | 63.55 | 57.33 |
