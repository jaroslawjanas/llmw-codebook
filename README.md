# Look It Up: BCH variant (`bch` branch)

This branch holds the codebook-free **BCH variant** from the paper "Look It Up: Multi-bit LLM Watermarking via Codebook Search". It covers only what differs from the main implementation. For the method, installation details and the citation, see the [README on `master`](https://github.com/jaroslawjanas/llmw-codebook/blob/master/README.md). The results are in the paper.

## How this branch differs

On `master`, an `n`-bit payload is mapped to a `u`-bit codeword through a secret precomputed table, and extraction searches that table for the nearest codeword. Here the codeword is computed with a BCH (Bose–Chaudhuri–Hocquenghem) error-correcting code and extraction decodes it algebraically, so there is no table to build, store or search.

| | `master` (codebook) | `bch` (this branch) |
|---|---|---|
| Payload to codeword | Lookup in a table of 2<sup>n</sup> codewords | BCH encoding, computed on the fly |
| Extraction | Nearest-neighbour search (Hamming or Levenshtein) | Algebraic BCH decoding |
| Confidence measure | Distance to the nearest codeword | `bit_errors`, the number of bits the decoder corrected |
| Storage | Grows as 2<sup>n</sup> · u | None |
| Payload size in the paper | Up to 24 bits | Up to 32 bits |
| Role of the secret key | Vocabulary split and codebook | Vocabulary split only; the BCH mapping itself is public |
| Robustness | Levenshtein search tolerates deletions and light paraphrasing | Bit substitutions only; an inserted or deleted token shifts every later bit |

Embedding is the same as on `master`: one codeword bit per generated token, green/red list biasing, tokenization-inconsistency correction and multi-GPU generation. Nucleus sampling (`--top-p`) is not available here.

## How the code is chosen

BCH codes have native lengths of 2<sup>m</sup> − 1 bits (63, 127, 255, 511, …). The codec picks its parameters from `--n` and `--u`, for `m` from 3 to 9:

1. If `u` is a native length, the code is used as is.
2. Otherwise the next larger code is *shortened*: unused message positions are fixed to zero and not transmitted. The number of correctable errors `t` is preserved.
3. Only if neither exists is a smaller code padded with zeros, which are not protected.

The settings used in the paper:

| `--n` | `--u` | Code | Corrects `t` | `t / u` |
|---:|---:|---|---:|---:|
| 16 | 127 | BCH(127, 22) | 23 | 18.1% |
| 20 | 127 | BCH(127, 22) | 23 | 18.1% |
| 24 | 127 | BCH(127, 29) | 21 | 16.5% |
| 24 | 200 | BCH(255, 79), shortened by 55 | 27 | 13.5% |
| 32 | 200 | BCH(255, 87), shortened by 55 | 26 | 13.0% |

Prefer a native length. With a 24-bit payload, `--u 127` corrects 21 errors, whereas `--u 128` corrects only 13, because 128 bits have to be cut down from a 255-bit code. The default `--u 100` is not native either (BCH(127, 43), `t = 14`). `--bch-m` forces a particular field degree.

## Setup

Use a separate folder for this branch. `output/` and `cache/` are not tracked, so switching branches inside one folder would mix the runs of both variants, and the scripts here pool every watermarked run under `output/` that has the same `n` and `u`, and take the runs without a watermark there as negatives.

```bash
git worktree add ../llmw-bch bch      # from an existing clone
cd ../llmw-bch
```

Without an existing clone, use `git clone -b bch https://github.com/jaroslawjanas/llmw-codebook.git llmw-bch` instead of the first line.

The environment is the one of `master`: both branches hold the same `environment.yml` and the same `docker/pip-lock.txt` (every package of the image with its exact version), so one Docker image, or one conda environment, serves both. This branch uses only a part of its packages; it does not need Triton.

**Docker.** This is how the experiments are run; "Running in Docker" in the README on `master` has the details.

```bash
bash docker/build.sh                                       # not needed if master's image is already built
bash docker/run.sh --gpu 0 --fg -- bash docker/check.sh    # must end with ALL CHECKS PASSED
bash docker/run.sh --gpu 0,1 --name demo -- python main.py --model facebook/opt-125m --n 16 --u 127 --n-prompts 5
```

A machine can name its cache and output folders once in `docker/local.conf` (copy `docker/local.conf.template`); for one model cache shared with `master`, name the same cache folder in both, but give each branch its own output folder. Containers of this branch are named `codebook-bch-<name>`, and the defaults of `--cache` and `--output` come from `LLMWC_BCH_CACHE` and `LLMWC_BCH_OUTPUT`, so the two branches never write to the same results folder by accident.

**Experiments.** `runs/` holds one script per experiment of the paper that has a BCH result. They work like the ones on `master`: started as it is, a script repeats the paper's experiment; all its settings are at its top, to be changed for one start with `env NAME=value` or in a copy named `runs/my-<name>.sh`, which git ignores. The README of `master` has the details. `docker/check_experiments.sh` runs all of them at a tiny size.

| Experiment | What it does | In the paper |
|---|---|---|
| `match-rate-payload-sizes` | Match rate for 16, 20 and 24 bits in 127 tokens and 32 bits in 200 tokens | Table II, BCH row |
| `match-rate-across-models` | Match rate at FPR ≤ 1% for six models on Essays (all 2,064 prompts) and as many prompts of HC3, pooled and each on its own | Table III, BCH column |
| `extraction-time` | Decoding time per read, and the parameters of the codes | Table IV, BCH row, and Table V |
| `roc-curves` | The BCH curve; the figure with all curves is drawn on `master` | Appendix, AUROC |

```bash
bash docker/run.sh --gpu 0,1 --name payload-sizes -- bash runs/match-rate-payload-sizes.sh
```

`docker/check.sh` also tests that the environment still gives the paper's values: BCH codewords equal stored ones, and a stored text of a paper run is read back and decoded to the payload stored with it. It checks the evaluation rules (intervals, thresholds, outcomes) and runs the analysis scripts on small runs with and without a watermark. The paper's results for this variant were made with `transformers` 4.51.3 and PyTorch 2.5.1; the check confirms that the current versions read those runs back unchanged.

**conda.** `conda env create -f environment.yml`, then `conda activate llmw-codebook`, as on `master`.

Gated models need a Hugging Face token: copy `.hftoken.template` to `.hftoken` in the folder root and put the token on its first line.

## Quick start

A smoke test with a small public model:

```bash
python main.py --model facebook/opt-125m --n 16 --u 127 --n-prompts 5
```

The run prints the selected code, `BCH(n0=127, k=22, t=23)`, and ends with a summary such as `Made 3 successful watermark recoveries out of 3`. Texts that end before `u` tokens are not scored, so the total can be lower than the number of prompts; they are kept in `short_generations.csv`. In a run this short, the reported average BCH decode time is dominated by one-off compilation on the first decode; use `scripts/benchmark_bch_decode.py` for timings.

A setting from the paper, 24 bits in 127 tokens with Llama 2 7B on OpenGen:

```bash
python main.py --model meta-llama/Llama-2-7b-hf \
  --dataset jaroslawjanas/open-generation-data default train prefix \
  --n 24 --u 127 --n-prompts all --context-window 5000
```

### Differences in `main.py`

- `--bch-m` selects the BCH field degree `m`; by default it is chosen automatically.
- `--dataset` takes exactly four arguments naming a Hugging Face dataset (`<name> <subset> <split> <column>`). Local `.json` and `.txt` prompt files are not supported.
- These flags do not exist: `--distance`, `--codeword-generation`, `--top-p`, `--workers`, `--chunk-rows`, `--dedicated-search-gpu`, `--delayed-search`.

The remaining flags are the same as on `master`.

## Output

Each run writes `output/<model>_<dataset>_n<n>_u<u>_<timestamp>/` with `config.json`, `provenance.json`, `results.txt`, `generations.csv` and `generations.txt`. With `--output-dir <folder>` the files go to exactly that folder instead. The two `generations` files are written in the order of the prompts, whatever the number of cards, and `generations.csv` starts with `prompt_number` (the number `generations.txt` gives the prompt). `config.json` records the image, the cards, a fingerprint of the code and the Hub commits of the model and the dataset; `provenance.json`, which every results folder gets, has the command line. As on `master`, `--dataset` also takes one data file on the Hub (`hf://datasets/<repository>@<commit>/<file> default <split> <column>`), which is how HC3 is read.

- `config.json` has a `bch` block with the selected code: `m`, `n0`, `k`, `t`, `padding` and `shortening`. It also records the versions of PyTorch and transformers, and the Docker image when the run was started through `docker/run.sh`.
- `generations.csv` has the columns `watermark`, `codeword`, `decoded_codeword`, `recovered_watermark`, `bit_errors`, `successful_watermark`, `generated_token_ids`, `decoded_token_ids` and `generated_text`.
- `short_generations.csv` holds the texts that ended before `u` tokens, which are not scored: the prompt, the payload, the number of tokens generated, the tokens, and the bits the decoder reads from them. A text of `u` tokens that reads back as fewer, for example because it ends in broken characters, is kept there too. The file is written even when it is empty.
- During generation, a sampled token is kept only if the generated tokens come back as the same token IDs after a round trip through text (the TI correction, as on `master`; `config.json` names the check in `ti_check`). `results.txt` reports the texts in which no such token was found, and the texts whose tokens read back differently from the generated ones.

`bit_errors` counts the positions where the bits read from the text differ from the codeword of the recovered payload. If at most `t` bits are wrong, the payload is recovered and `bit_errors` is the number of wrong bits. Beyond `t` the decode fails: the decoder returns the first `n` bits as they were read and a `bit_errors` above `t`. The analysis scripts count a decode as successful only when `bit_errors` is at most `t`, and never accept a failed one; `successful_watermark` in `generations.csv` compares the payloads only, so it can be true for a failed decode whose first `n` bits were read right.

## Using the codec directly

```python
from src.bch_codec import BCHCodec

codec = BCHCodec(n=24, u=127)                 # BCH(127, 29), corrects up to 21 bit errors
codeword = codec.encode_int(1234567)          # 127 bits, one per generated token
codeword[[3, 40, 99]] ^= 1                    # three bits read back wrongly
payload, bit_errors = codec.decode_int(codeword)
print(payload, bit_errors)                    # 1234567 3
```

## Analysis scripts

| Script | Purpose |
|---|---|
| `matchrate_at_fpr.py` | The three outcomes of the watermarked texts (correct payload accepted, wrong payload accepted, rejected) at a `bit_errors` threshold whose false-positive rate is at most `--fpr-target`. Scores every watermarked run in `output/` (or in the folder given with `--output-root`) with the given `n` and `u`, model by model, and writes `results.txt`, `results.json`, `table.png` and `histogram.png`. |
| `auroc_bch.py` | ROC curve and AUROC of one run against each source of negatives. |
| `benchmark_bch_decode.py` | Encoding and decoding time per payload. |
| `attack_robustness.py` | The three outcomes under bit-level substitution, insertion and deletion applied to the bits read from the text, for every budget from 0 to the maximum. Unlike on `master`, the attacks do not edit the text. |

```bash
python main.py --model <model> --n 24 --u 200 --bias 0 --n-prompts 1000 --output-dir output/<negatives>/<run>
python scripts/matchrate_at_fpr.py --n 24 --u 127 --negatives both --negatives-root output/<negatives> --z 10000
python scripts/auroc_bch.py --input-dir output/<run> --negatives-root output/<negatives> --z 50000
python scripts/benchmark_bch_decode.py --n 24 --u 127 --z 10000
python scripts/attack_robustness.py --n 24 --u 127 --attack-budget 0.1 --negatives-root output/<negatives>
```

`<run>` is a run directory created by `main.py`. Each script writes its results to a new directory under `output/`, or to the folder given with `--output-dir`. `matchrate_at_fpr.py` and `attack_robustness.py` pool every watermarked run they find with the given `n` and `u`: by default in `output/`, with `--output-root <folder>` in that folder, so an experiment can keep its runs apart. The first, second and fourth use all CPU cores by default (`--workers`), and each worker takes a few seconds to build its decoder.

**Negatives.** `--negatives` names what the threshold is set on and the false-positive rate is measured on:

- `generated`: texts of the same model written without a watermark, the runs made with `main.py --bias 0`. The scripts look for them under `--negatives-root` (by default the folder of `--output-root`; for `auroc_bch.py`, the folder that holds `--input-dir`) by model name; `matchrate_at_fpr.py` takes those on the same datasets as the watermarked runs when there are any. The bits read from a text depend on the model and its tokenizer, so each model gets its own threshold. A run without a watermark must share the secret key, device and green fraction of the watermarked runs, and have a `u` at least as large: each read is cut to its first `u` bits, which are what a text of `u` tokens gives, and a text that ended between the two lengths counts when `u` bits were read from it. Every read is decoded with the code of the watermarked runs.
- `random`: `--z` words of `u` random bits, the same for every model. They depend on `--seed` and `--z` only, not on the number of workers.
- `both` (the default): both, side by side, so that the two can be compared; the headline numbers use the generated ones.

A script stops with a message if a model has no run without a watermark and `generated` or `both` was asked for. Non-watermarked texts generated by a model can be far from random: a text that repeats itself gives a read of few distinct bits, which a BCH code may decode.

**Rules.** A text is scored when `u` bits were read from it; shorter texts (`short_generations.csv`) are reported as a count beside the shares. A text is accepted when its decode succeeds and `bit_errors` is at most the threshold, and a negative accepted with any payload is a false positive. The negatives are split by prompt number: odd numbers set the threshold, even numbers measure its false-positive rate (random words: odd and even positions). The threshold is the largest whose false-positive rate on the calibration half is at most the target, never above it; when even accepting every successful decode stays within the target, there is no limit. Every rate is printed with its counts and a 95% Wilson interval, for example `195 / 200 = 97.50% [94.28%, 98.93%]`. The rules are in `scripts/utils/evaluation.py`, which `master` shares.

`auroc_bch.py` scores a text by its `bit_errors` when it is decoded to its own payload (a negative: to any payload); a failed decode has no score, which makes it a missed positive and a rejected negative at every threshold. AUROC uses all negatives of a source; the operating point it reports beside it is set and measured as above. `roc_curve.csv` holds one curve per source of negatives.

`attack_robustness.py` attacks every scored text, not only the ones recovered before the attack. With `--calibrate-on-attacked` it attacks the negatives the same way and sets a threshold for each attack and budget on the attacked calibration half; by default one threshold per model is set on the negatives as they were read.

## Limitations

- **Low-entropy models.** Instruction-tuned models produce peaked output distributions that can overpower the logit bias, which lowers the match rate. It drops further at 200 tokens, where the shortened code corrects a smaller share of the bits than the code at its native length of 127.
- **Edits.** Decoding compares bits at fixed positions, so an inserted or deleted token breaks it. Use Levenshtein search on `master` when texts may be edited.
