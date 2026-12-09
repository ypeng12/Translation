# Decoding speedup benchmark: speculative decoding, Medusa heads, int8

This benchmark asks one question. Which decoding technique makes Whisper faster without hurting accuracy, on CPU and on GPU?

| Technique | What it does | Paper |
| --- | --- | --- |
| Speculative decoding (`+spec`) | A small draft model guesses several tokens and the main model checks them in one pass. With greedy decoding the text should be identical to the baseline. | [Leviathan et al. 2023](https://arxiv.org/abs/2211.17192) · [Distil-Whisper](https://arxiv.org/abs/2311.00430) |
| Medusa heads (`medusa-*`) | Extra decoding heads on whisper-large-v2 predict several future tokens at once. No draft model is needed. | [Medusa](https://arxiv.org/abs/2401.10774) · [Whisper-Medusa](https://arxiv.org/abs/2409.15869) |
| int8 quantization (`-int8`) | PyTorch dynamic int8 for Linear layers. CPU only. | [GPTQ](https://arxiv.org/abs/2210.17323) (related) |

All runs use the same 40 held-out FLEURS English recordings (375 s of speech) with human Spanish, French and German references. Each utterance is timed 3 times after a warm-up. The scripts record WER, real-time factor, encoder vs decoding time, translation chrF++, and whether each transcript matches the baseline word for word.

## Run on a GPU

You need an NVIDIA GPU with CUDA, Python 3.10–3.12, and about 15 GB of free disk for models. From the project root:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e '.[dev,bench]'
bash benchmarks/run_speedup.sh gpu quick   # 5 utterances, ~5 min: checks that everything loads
bash benchmarks/run_speedup.sh gpu         # full run
```

The script downloads the FLEURS audio (about 300 MB) on first use. It installs `whisper-medusa` without changing other packages; that package pins the same `torch==2.2.2` and `transformers==4.49.0` as this project. If your CUDA version needs a different torch build, install torch first from <https://pytorch.org/get-started/locally/>.

On Google Colab, choose a GPU runtime and run:

```bash
!git clone -b experiment/speculative-decoding https://github.com/ypeng12/Translation-.git translate
%cd translate
!pip install -q -e '.[dev,bench]'
!bash benchmarks/run_speedup.sh gpu
```

## Run on a CPU

```bash
bash benchmarks/run_speedup.sh cpu
```

This runs tiny, base and small with speculative decoding and int8 at 6 threads. It then repeats the main configurations at 2 threads, which is about what the free Hugging Face Space tier provides. Close heavy applications first, because background load distorts the timings.

## Output

| Path | Contents |
| --- | --- |
| `benchmarks/results/speedup/<config>-<setting>.json` | Per-utterance transcripts, timings, WER and translations |
| `benchmarks/results/speedup/summary.md` | One table with every run |
| `benchmarks/figures/fig1_tradeoff.pdf` | Speed vs WER with the Pareto front, one panel per hardware setting |
| `benchmarks/figures/fig2_speedup.pdf` | Speedup of each technique over the same model on the same hardware |
| `benchmarks/figures/fig3_breakdown.pdf` | Encoder vs token-decoding time |
| `benchmarks/figures/fig4_latency_vs_length.pdf` | Latency vs utterance length, mean ± SD |
| `benchmarks/figures/fig5_error_propagation.pdf` | Per-utterance WER vs translation chrF++ |

Every figure is also written as a PNG. To redraw the figures from existing results, run `python benchmarks/plot_speedup.py`.

Please commit the `results/speedup/` JSON files and the figures, or send them back. The JSON files record the GPU model and library versions.

## Caveats

- The Medusa checkpoints were fine-tuned on LibriSpeech, and this test set is FLEURS. A WER change for Medusa can come from the domain shift as well as from the heads.
- whisper-large-v2 is multilingual and is told to transcribe English. The base and small models are English-only (`.en`), so compare large-v2 runs with each other first.
- A preliminary CPU check on 4 utterances found that speculative decoding was slightly slower than the baseline (0.94×), while int8 was 1.23× faster. On CPU the encoder takes about half the time, and speculative decoding only speeds up token decoding. The GPU run tests whether this changes when decoding dominates.
