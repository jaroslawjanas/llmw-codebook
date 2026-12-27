# Look It Up: Multi-bit LLM Watermarking via Codebook Search

Official implementation of the paper **"Look It Up: Multi-bit LLM Watermarking via Codebook Search"** by Jarosław Janas, Paweł Morawiecki, and Josef Pieprzyk (Institute of Computer Science, Polish Academy of Sciences; CSIRO).

**Paper:** preprint; a link will be added here once it is public. The results are in the paper. This README is about the code: how the method works, how to install and run it, and how to repeat each experiment.

A multi-bit watermark hides a short message, the *payload*, in text while a language model generates it, so that a text found later can be traced to its source, for example to a user or session ID. This repository embeds an `n`-bit payload by biasing the model's choice of each token and recovers it from the text alone, using only the secret key and the model's tokenizer. In most settings a text of 127 tokens is enough.

Instead of decoding the payload bit by bit, the extractor reads one noisy bit per token and looks up the nearest entry in a secret, precomputed table of 2<sup>n</sup> codewords, the *codebook*. Embedding needs access to the model's logits, so the scheme is meant for whoever runs the model.

![Overview of the watermarking scheme: a pre-generated codebook maps watermarks to codewords; embedding biases token selection to encode a codeword; extraction decodes a noisy codeword and searches the codebook for the closest match.](assets/watermark_codebook_scheme.png)

*In the figure, "watermark" means the payload, an integer from 0 to 2<sup>n</sup> − 1. The codewords are shortened for display.*

## Contents

- [Highlights](#highlights)
- [How it works](#how-it-works)
- [Installation](#installation)
- [Running in Docker](#running-in-docker)
- [Quick start](#quick-start)
- [Command-line reference](#command-line-reference)
- [Output files](#output-files)
- [Python API](#python-api)
- [Analysis scripts](#analysis-scripts)
- [Reproducing the paper](#reproducing-the-paper)
- [Implementation notes](#implementation-notes)
- [Limitations](#limitations)
- [Citation](#citation)
- [Acknowledgements](#acknowledgements)

## Highlights

- **Short texts.** One payload of `n` bits is embedded in one text of `u` tokens. The paper uses payloads of 16 to 24 bits in 127 and 200 tokens.
- **Exact search.** Extraction compares the text with every one of the 2<sup>n</sup> codewords (about 16.8M for 24 bits): with Faiss on the CPU for Hamming distance, and with custom Triton kernels on the GPU for Levenshtein distance.
- **Edited text.** Levenshtein search is meant for text that was changed after it was generated. It allows for deleted and inserted tokens, which shift every later bit that a position-by-position comparison relies on.
- **Three variants.** Codebook search with Levenshtein distance (recommended when texts may be edited), codebook search with Hamming distance (the faster codebook search), and a codebook-free variant built on BCH error-correcting codes for larger payloads (on the `bch` branch).
- **Repeatable runs.** One Docker image with every package version fixed, result files written in the same order whatever the number of cards, and a record in each results folder of the command, the environment and the code that made it.

## How it works

The scheme has one offline step and two online steps.

1. **Codebook generation (offline).** Every payload `W`, an integer in `0 … 2^n − 1` that the code also calls the watermark identity, is mapped to a `u`-bit codeword, with `u > n`. The default construction is a random linear code over GF(2) with an affine offset:

   ```
   L_W = bits(W) · G  mod 2  ⊕  r
   ```

   In words: each codeword is the XOR of the rows of a secret random matrix `G` that are selected by the bits of `W`, plus a secret offset `r`. The `n × u` matrix `G` and the `u`-bit offset `r` are derived from the secret key with SHA-256, so the codebook cannot be rebuilt without the key.

2. **Embedding.** The LLM generates up to `u` tokens, one per codeword bit, and stops early only at end-of-sequence. At each step the vocabulary is split into a *green list* and a *red list* (equal halves by default) using a hash of the previous generated token and the secret key, as in [Kirchenbauer et al., 2023](https://arxiv.org/abs/2301.10226). The first token uses a fixed value in place of the previous token, so extraction does not need the prompt. A logit bias `δ` is added to the green list when the current bit is 1 and to the red list when it is 0, and the next token is then chosen greedily by default.

3. **Extraction.** The text is re-tokenized and each token is classified as green (1) or red (0), which reads back a noisy `u`-bit sequence. The codebook is then searched for the nearest codeword, either by Hamming distance (the number of differing bit positions) or by Levenshtein distance (edit distance, which also allows inserted and deleted bits). The search returns the payload and its distance. A threshold on that distance separates watermarked from non-watermarked text; `main.py` reports the nearest match without a threshold, and the analysis scripts apply one.

The redundancy `u − n` is what makes this reliable. With the default secret key and `n = 24`, the linear codebook has a minimum Hamming distance `d` of 35 at `u = 127` and 62 at `u = 200`, so Hamming search always corrects up to ⌊(d − 1)/2⌋ = 17 and 30 flipped bits respectively. Other keys give slightly different values (for example 34 and 61), and the guarantee does not extend to Levenshtein search, where nearest-neighbour distances are smaller and vary between codewords. The probability that any two payloads share a codeword is at most 2<sup>2n−u−1</sup>, which is 2<sup>−80</sup> at `n = 24`, `u = 127`.

### Variants

*Match rate*, here and below, is the percentage of texts from which the complete payload is recovered.

| Variant | How to run it | Best for | Trade-off |
|---|---|---|---|
| Codebook + Levenshtein (recommended when texts may be edited) | `--distance levenshtein-triton` (GPU) or `--distance levenshtein` (CPU) | Robustness to word deletion and light paraphrasing | Slower search; lower match rate than Hamming on unmodified text from instruction-tuned models; word insertion remains hard |
| Codebook + weighted Levenshtein | `--distance wlev-<λ>-triton` (GPU) or `--distance wlev-<λ>` (CPU) | A middle way between the two above: an inserted or deleted bit costs `λ` instead of 1, so an unrelated codeword cannot look close through a shift alone, while real shifts are still followed (choose `λ` on validation texts, see [Weighted Levenshtein](#weighted-levenshtein-λ)) | Slower search than standard Levenshtein; `λ` has to be chosen |
| Codebook + Hamming | `--distance hamming` (the default) | Speed and the highest match rate on unmodified text | One inserted or deleted token shifts every later bit |
| BCH, no codebook | [`bch` branch](https://github.com/jaroslawjanas/llmw-codebook/tree/bch) | Payloads too large for a codebook (e.g. 32 bits) | Lower accuracy and robustness, especially on instruction-tuned models |

> **Note on BCH.** BCH (Bose–Chaudhuri–Hocquenghem) codes are classical error-correcting codes. On `master`, `--codeword-generation bch` fills the *codebook* with BCH codewords and still extracts by nearest-neighbour search. The codebook-free BCH variant evaluated in the paper (algebraic decoding with code shortening) is implemented on the `bch` branch.

## Installation

The environment is one file, `environment.yml`, with an exact version for every package. There are two ways to install it: as a Docker image, which is how the experiments are run (see [Running in Docker](#running-in-docker)), or as a [conda](https://docs.conda.io/) environment on a single machine. For anything beyond small smoke tests you need an NVIDIA GPU.

1. Clone the repository:

   ```bash
   git clone https://github.com/jaroslawjanas/llmw-codebook.git
   cd llmw-codebook
   ```

2. For conda, create and activate the environment (for Docker, skip this step):

   ```bash
   conda env create -f environment.yml
   conda activate llmw-codebook
   ```

Two things to know about `environment.yml`:

- **PyTorch / CUDA.** The file installs PyTorch 2.14.1 built for CUDA 12.6, which needs an NVIDIA driver of version 560.28 or newer. If your GPU needs a different build, change the two PyTorch lines (the index URL and the version).
- **Triton.** [Triton](https://github.com/triton-lang/triton) is imported at start-up, so it must be installed even if you only use Hamming distance. On Linux it comes with PyTorch; on Windows the file installs `triton-windows` in its place. On Linux, Triton also needs a C compiler (`gcc`) when it is first used; the Docker image has one.

On Linux without Docker, if Triton later reports a missing `libcuda.so`, create a symlink next to the existing library: `ln -s libcuda.so.1 libcuda.so`.

**Hugging Face token.** The smoke test below does not need one. Gated models such as Llama require you to request access on the model page and to supply an access token: copy `.hftoken.template` to `.hftoken` in the repository root and put the token on its first line. Lines that start with `#` are ignored. The file is gitignored.

Run all commands from the repository root: `./cache` and `./output` are resolved relative to the working directory. Multi-line commands below use the bash line continuation `\`; in PowerShell, put the command on one line or use a backtick instead.

## Running in Docker

The experiments run in a Docker image that holds the Python environment and nothing else. The repository folder is mounted into each container at `/work`, so the code, `cache/` and `output/` are the ones on the machine, and a code change never needs a rebuild. You need Docker with the NVIDIA Container Toolkit and an NVIDIA driver of version 560.28 or newer. On Windows, run the commands from Git Bash with Docker Desktop running.

```bash
bash docker/build.sh                                       # once per machine
bash docker/run.sh --gpu 0 --fg -- bash docker/check.sh    # must end with ALL CHECKS PASSED
```

**Fixed versions.** A rebuild gives the same environment. `environment.yml` names the packages the project uses, with exact versions, and `docker/pip-lock.txt` lists every Python package of the image, including the ones those pull in. The build installs under that list and stops if the result differs from it; `docker/check.sh` compares the running image with it. The base image, micromamba, Python and the NLTK data of the word attacks are fixed too. After a change to `environment.yml`, run `bash docker/build.sh --relock`: pip then chooses the versions the file leaves open and the lock is rewritten from what was installed. Run the check and commit the new lock with the change.

`docker/check.sh` tests the card, the packages and the three search backends, and watermarks a few prompts with a small public model. It also tests that the environment still gives the paper's values: it reads a stored text of a paper run back to the bits stored with it, compares small codebooks with stored hashes, and reads a results file back through the scripts' loader. Every step has a time limit, so a step that hangs counts as failed. Run it after every build, because a new version of a package can change these values without raising any error. pandas 3 did: it reads the stored bit strings as numbers and drops their leading zeros, which is why `environment.yml` holds pandas at 2.3.3.

One job is one container. It runs in the background, writes what it prints to `logs/<name>.log`, and is removed when the command ends:

```bash
bash docker/run.sh --gpu 0,1 --name demo -- python main.py --model facebook/opt-125m --n-prompts 5
docker logs -f codebook-demo     # watch it
docker stop codebook-demo        # abort it; the cards are free again
```

- `--gpu` names the cards: `0`, `0,1`, or `none`. Inside the container they are the only cards, so `main.py` uses all of them by default.
- `--cache DIR` and `--output DIR` put `cache/` and `output/` on another disk. The environment variables `LLMWC_CACHE` and `LLMWC_OUTPUT` set their defaults. Inside the container the paths stay `./cache` and `./output`.
- A machine can name both folders once in `docker/local.conf` (copy `docker/local.conf.template`), so that models and results never land on a small home disk when the options are left out. The file is not tracked. An option wins over its variable, and the variable over the file.
- `--fg` stays attached and returns the command's exit code. `--shell` opens a shell in the image.
- API keys for the paraphrasing attack and the judge go into `.env` (copy `.env.template`). `docker/run.sh` hands that file to Docker, so a key never appears on a command line.
- Whatever a library writes to the home folder, such as Triton's compiled kernels, lands in `.home/` in the repository. What a Hugging Face library downloads without being told where goes to `cache/huggingface/`.
- Python's hash seed is fixed inside the container (`PYTHONHASHSEED=0`), so nothing can depend on the order of a set from one run to the next.

**Experiments.** Every experiment is one script, `runs/<experiment>.sh`, that generates the texts, scores them and writes the table or figure. [Reproducing the paper](#reproducing-the-paper) lists them. Started as it is, a script repeats the paper's experiment. It names no card and no path of a particular machine, and runs inside a container:

```bash
bash docker/run.sh --gpu 0,1 --name payload-sizes -- bash runs/match-rate-payload-sizes.sh

DRY_RUN=1 bash runs/match-rate-payload-sizes.sh                      # print its commands and run nothing
```

All settings of an experiment (models, dataset, bits, tokens, bias, number of texts, ...) are at the top of its script. There are two ways to change them:

```bash
# for one start: name the setting and a results folder of its own
bash docker/run.sh --gpu 0 --name trial -- env OUT=output/trial BITS=20 PROMPTS=100 bash runs/match-rate-payload-sizes.sh

# to keep: copy the script and edit the values in the copy; git ignores runs/my-*
cp runs/match-rate-payload-sizes.sh runs/my-payload-sizes.sh
```

- **Results** go to `output/paper/` (`OUT`); the tables and figures are in `output/paper/results/`, under the name of the script. A copy therefore has its own tables and figures, and still uses the texts it has in common with the paper's experiments.
- **Nothing is overwritten.** Every finished folder, table and figure records the command that made it (`.step`). Before a script runs anything, it compares these with its own commands and stops if one was made with other settings; choose another `OUT` then.
- **Stopping and starting again.** A finished step is skipped, so a stopped experiment goes on where it was. A run that several experiments need, such as the 20-bit OpenGen run, is made once by whichever comes first; experiments started side by side wait for each other there.
- **Changing more than a setting.** The steps follow the settings in each script, and the ones that several experiments share are in `runs/common.sh`. After a change, `docker/check_experiments.sh` runs every experiment at a tiny size, with a 125M model and a stand-in for the paid service.

## Quick start

A smoke test with a small public model. It downloads `facebook/opt-125m` and the default prompt dataset, builds a 2<sup>16</sup>-entry codebook, and watermarks five prompts:

```bash
python main.py --model facebook/opt-125m --n 16 --u 127 --n-prompts 5 --verbose
```

The run ends with a summary such as `Made 5 successful watermark recoveries out of 5` and writes its results to a new directory under `output/` (see [Output files](#output-files)). Texts that end before 127 tokens are not scored, so the total can be lower than 5.

A setting from the paper: 24-bit payload, 200 tokens, Llama 2 7B on the OpenGen prompts, Levenshtein search on GPU (`--context-window 5000` matches the paper's runs):

```bash
python main.py \
  --model meta-llama/Llama-2-7b-hf \
  --dataset jaroslawjanas/open-generation-data default train prefix \
  --n 24 --u 200 \
  --distance levenshtein-triton \
  --n-prompts 100 --context-window 5000
```

A single custom prompt:

```bash
python main.py --model mistralai/Mistral-7B-Instruct-v0.1 --n 20 --u 127 \
  --prompt "Write a short review of a budget mechanical keyboard." --verbose
```

The first run with a new `(n, u, secret key, generator)` combination builds the codebook and caches it under `cache/codebooks/`. Each prompt is assigned a pseudo-random payload derived from `--seed`. `main.py` only extracts from the texts it has just generated; to embed a specific payload or to extract from your own text, use the [Python API](#python-api).

## Command-line reference

`main.py` generates watermarked text, extracts the payload from each text, and reports the match rate.

### Watermark

| Flag | Default | Description |
|---|---|---|
| `--n` | `16` | Payload size in bits. The codebook holds 2<sup>n</sup> payloads. |
| `--u` | `100` | Codeword length in bits, which is also the number of tokens generated. |
| `--bias` | `6.0` | Logit bias `δ` added to the favoured list. `0` disables the watermark. |
| `--green-fraction` | `0.5` | Fraction of the vocabulary in the green list. |
| `--secret-key` | `25111915` | Key for the vocabulary split and the codebook. The default is public: change it for any real use, and see [Codebook storage](#codebook-storage) for where the key is written. |
| `--codeword-generation` | `linear` | Codebook construction: `linear` (random linear code), `rng` (independent random codewords), or `bch` (BCH codewords stored in the codebook; not the paper's BCH variant, see the [note on BCH](#variants)). |
| `--bch-m` | auto | BCH field degree `m`, from 3 to 9. The native length 2<sup>m</sup> − 1 must be at least `u`. Only used with `bch`. |
| `--distance` | `hamming` | Search metric and backend: `hamming` (Faiss, CPU), `levenshtein` (Numba, CPU), `levenshtein-triton` (Triton, GPU), or the weighted Levenshtein distance `wlev-<λ>` (CPU) / `wlev-<λ>-triton` (GPU), where `λ` is the cost of inserting or deleting a bit, at least 1 and a multiple of 0.5 (e.g. `wlev-1.5-triton`). See [Weighted Levenshtein](#weighted-levenshtein-λ). |
| `--skip-ti-correction` | off | Disable the tokenization-inconsistency (TI) correction during generation. With `--distance hamming`, a text that then re-tokenizes to fewer than `u` tokens aborts the run, so combine this flag with `--bypass-tokenization` or a Levenshtein distance. |
| `--bypass-tokenization` | off | Read the bits from the generated token IDs instead of re-tokenizing the text. |

### Model and sampling

| Flag | Default | Description |
|---|---|---|
| `--model` | `facebook/opt-125m` | Hugging Face model ID. The model's chat template is applied when it has one; otherwise the raw prompt is used. |
| `--max-tokens` | `--u` | Largest length of a text. If larger than `--u`, a text goes on after its `u` tokens to its first sentence end, and the codeword starts over. `generations.csv` then has `tokens_generated` and `ended` (`sentence`, `model`, or `limit` for a text without an end). |
| `--prompt-suffix` | none | Text the model gets after every prompt, such as a wish for the length. The prompt is saved without it. |
| `--temperature`, `--temp` | `0.0` | Sampling temperature. `0` means greedy selection. |
| `--top-p` | `1.0` | Nucleus sampling threshold. `1.0` disables it. Ignored when the temperature is 0. |
| `--context-window` | `1500` | Maximum number of context tokens kept during generation. |
| `--no-cuda` | off | Generate and read back bits on CPU. `levenshtein-triton` still requires a CUDA GPU. |

### Prompts

| Flag | Default | Description |
|---|---|---|
| `--prompt` | none | A single custom prompt. Overrides `--dataset` and `--n-prompts`. |
| `--dataset` | Essays-With-Instructions | One argument: a local `.json` file (array of strings) or `.txt` file (one prompt per line). Four arguments: a Hugging Face dataset as `<name> <subset> <split> <column>`. The name can also be one data file (`.jsonl`, `.json`, `.parquet`, `.csv`), such as `hf://datasets/<repository>@<commit>/<file>` on the Hub; the subset is then not used (write `default`). |
| `--n-prompts` | `1` | Number of prompts, or `all`. |
| `--seed` | `42` | Seed for prompt shuffling, payload selection and sampling. At a temperature above 0 each prompt is sampled with its own seed (`--seed` plus the prompt's number), so a run gives the same texts with one card, several cards or `--synch`. |

### Performance

| Flag | Default | Description |
|---|---|---|
| `--num-gpus` | `0` | GPUs to use. `0` uses all of them, with one generation process per GPU. |
| `--dedicated-search-gpu` | off | Reserve the last GPU for codebook search and generate on the others. Needs a GPU distance (`levenshtein-triton` or `wlev-<λ>-triton`) and at least 2 GPUs. |
| `--delayed-search` | off | Generate everything first, then search on all GPUs in parallel. Needs a GPU distance (`levenshtein-triton` or `wlev-<λ>-triton`) and at least 1 GPU. |
| `--synch` | off | Run in a single process, without worker processes. Useful for debugging. |
| `--workers` | `4` | Processes for codebook generation (`rng` and `bch`). |
| `--chunk-rows` | auto | Rows per chunk during codebook generation. |
| `--cache-dir` | `./cache` | Location for codebooks, datasets and the extractor's tokenizer. The generation processes load the model from `./cache/models` regardless, unless `--synch` is set. |
| `--output-dir` | a new folder under `output/` | Write the results to exactly this folder. Result files already in it are replaced. |
| `--verbose` | off | Print per-prompt details. |

`--dedicated-search-gpu` and `--delayed-search` are mutually exclusive, and neither can be combined with `--synch`.

`--stats` and `--hash-window` are accepted but currently have no effect; the vocabulary split always hashes the single previous token.

## Output files

Each run writes a directory under `output/`:

```
output/<model>_<dataset>_n<n>_u<u>_c-<generator>_<distance>_<timestamp>/
├── config.json       the main parameters, plus a SHA-256 hash of the codebook
├── provenance.json   the command, the environment and a fingerprint of the code
├── results.txt       match rate, bit accuracy, TI corrections, timings
├── generations.csv   one row per scored text (see below)
├── generations.txt   prompts and generated texts in readable form
└── short_generations.csv   texts with fewer than u tokens, or fewer than u bits read: kept, not scored
```

The `<dataset>` part is empty with `--prompt` and is the file's base name for a local file. With `--output-dir <folder>` the files go to that folder instead, which lets a script name the run in advance.

`config.json` also records what made the run: the versions of PyTorch and transformers, the Docker image when the run was started through `docker/run.sh`, the cards' names, a fingerprint of the code (one SHA-256 over `main.py`, `src/` and `scripts/`), and the Hub commits of the model and the dataset that were loaded (for a prompt file, its SHA-256). For a linear codebook it records the rank of the generator matrix and the number of draws it took (`linear_code`), and `ti_check` names what the [TI correction](#tokenization-inconsistency-ti-correction) compared. The record shows when a model or dataset on the Hub has changed between two runs; it does not prevent the change. Every results folder, including those of the analysis scripts, gets a `provenance.json` with the command line (an API key is left out), the image and the same code fingerprint.

`generations.csv` and `generations.txt` are written in the order of the prompts, whatever the number of cards, so two runs of one command give the same files. The analysis scripts rely on that order: their seeded choices are drawn row by row.

`generations.csv` has the columns `prompt_number` (the number `generations.txt` gives the prompt, 1 for the first), `prompt_text`, `codeword`, `watermark`, `decoded_codeword`, `retrieved_watermark`, `successful_watermark`, `distance`, `runner_up_distance`, `generated_token_ids`, `decoded_token_ids`, and `generated_text`. Here `watermark` is the embedded payload and `retrieved_watermark` the extracted one. `runner_up_distance` is the distance of the second-closest codeword: when it equals `distance`, two IDs are equally near (a tie), and the analysis scripts count the text as rejected rather than trust whichever ID the search met first.

Only texts that reach the full `u` tokens are scored. A text that hits end-of-sequence early is counted in "total prompts processed" but is excluded from the match rate and appears in neither `generations.csv` nor `generations.txt`. It is kept in `short_generations.csv`, which is written even when it is empty: the prompt, the payload, the number of tokens generated, the tokens, and the bits the decoder reads from them. An analysis can then decide what such a text counts as. A text of `u` tokens that reads back as fewer, for example because it ends in broken characters, is treated the same way; `results.txt` counts these separately.

## Python API

The classes can be used directly, for example to embed a chosen payload:

```python
from src.codebooks import CodebookBase, CodebookHamming, LinearCodeGenerator
from src.llm_watermark import LLMWatermarkEncoder, LLMWatermarkDecoder

MODEL, KEY, N, U = "facebook/opt-125m", "my-secret", 16, 127

# Offline: build (or load from cache) the codebook and its search index
base = CodebookBase(n=N, u=U, secret_key=KEY, generator_cls=LinearCodeGenerator)
codebook = CodebookHamming(base)

# Embed identity 12345
watermark = 12345
codeword = base.get_codeword_by_index(watermark).tolist()
encoder = LLMWatermarkEncoder(MODEL, secret_key=KEY, n=N, u=U, device="cpu")
prompt = "The history of the bicycle begins in the early nineteenth century, when"
_, text, *_ = encoder.generate_text(prompt, codeword)

# Extract it again from the text alone
decoder = LLMWatermarkDecoder(MODEL, secret_key=KEY, n=N, u=U, device="cpu")
bits, _, _ = decoder.decode(text)
assert len(bits) == U, "generation ended before u tokens"
_, recovered, distance = codebook.find_closest_match(bits)
print(recovered == watermark, distance)   # True, with a small distance
```

`generate_text` returns `(full_text, generated_text, token_ids, formatted_prompt, statistics)`, `decode` returns `(bits, token_count, token_ids)`, and `find_closest_match` returns `(codeword, payload, distance)`.

Details to keep in mind:

- Generation stops at end-of-sequence, so a text can come out shorter than `u` tokens.
- `opt-125m` is a base language model without a chat template: give it a text to continue, as above, rather than an instruction.
- `CodebookHamming.find_closest_match` needs exactly `u` bits. `CodebookLevenshtein` and `CodebookLevenshteinTriton` accept shorter or longer sequences, but `decode` keeps only the first `u` tokens unless it is called with `truncate=False`.
- Use the same device type (`"cpu"` or `"cuda"`) for the encoder and the decoder. See [Encoder and decoder must use the same device type](#encoder-and-decoder-must-use-the-same-device-type).
- To decide whether a text is watermarked at all, compare `distance` with a threshold for your `(n, u, metric)`, and reject a tie. `scripts/matchrate_at_fpr.py` reports the threshold for a target false-positive rate.

## Analysis scripts

All scripts are run from the repository root, for example `python scripts/auroc.py --help`. Most of them read one or more run directories produced by `main.py` and write their own results to a new timestamped folder under `output/`. Every script that writes such a folder accepts `--output-dir <folder>` to name it exactly.

Two naming points: the scripts call the generator flag `--codebook-generation`, whereas `main.py` calls it `--codeword-generation`; and `--z` is a sample count, namely the number of random bit sequences used as non-watermarked negatives, or the number of queries or sampled codewords in the benchmark and spread scripts.

**How the evaluation scripts decide** (`scripts/utils/evaluation.py`). A read is accepted when its nearest ID is unique (a tie is a rejection) and its distance is at most the threshold. Each watermarked text then ends in one of three outcomes: correct ID accepted, wrong ID accepted, or rejected; the three are shares of the scored texts, and texts that ended before `u` tokens are counted beside them. The threshold is the largest whose false-positive rate (FPR) on calibration negatives is at most the target, never above it. Negatives are texts without a watermark: runs of `main.py` with `--bias 0` (generated negatives), or `--z` random bit sequences (random negatives). Odd prompt numbers calibrate the threshold and even ones measure the FPR (random negatives are split by position the same way). Every rate is printed with its counts and a 95% Wilson interval.

A text generated without a watermark depends only on the model, the prompts and the decoding settings, not on `n`, `u`, the key or the codebook, and bit `i` of a read depends only on tokens `i` and `i-1`. So one `--bias 0` run per model, dataset and decoding setting, with `u` at least the largest `u` you evaluate, serves every payload size, every decoder and every shorter `u`: the scripts cut each read to its first `u` bits, and also use the texts in `short_generations.csv` that reached `u` tokens. The same run is the non-watermarked baseline of the text-quality scripts.

| Script | Purpose |
|---|---|
| `re_search.py` | Re-run the codebook search on an existing run with a different distance metric, without regenerating text. Verifies the codebook hash first. Writes a new run directory that holds search results only, with no generated text. |
| `matchrate_at_fpr.py` | The three outcomes at FPR at most a target. Pools the watermarked runs named with `--runs`, or all under `--output-root` that match `n`, `u`, the metric, the generator and the key, per model, and sets one threshold per model from that model's `--bias 0` runs under `--negatives-root` (same key, device, dataset and decoding settings). `--negatives generated\|random\|both` (default `both`: the generated threshold drives the headline, and a comparison shows each source's threshold and the FPR it gives on both test halves). Writes `results.txt`, `results.json`, `table.png` and `histogram.png`. |
| `auroc.py` | ROC curve and AUROC for one run: texts found (right ID, unique nearest) over all scored texts, against generated and/or random negatives (`--negatives`, `--negatives-root`). With both, `roc_curve.csv` holds the generated curve and `roc_curve_random.csv` the random one. |
| `combine_auroc.py` | Overlay several ROC curves in one plot. |
| `attack_robustness.py` | Match rate under word deletion, word insertion, synonym replacement, and LLM paraphrasing at a given attack budget. Paraphrasing is on by default and needs an API. Every attacked text is saved with the tokens and bits read from it, so the same attacks can be scored again with another distance or length policy (`--from-attacks`). |
| `compare_robustness.py` | Bar chart comparing attack results, one or several (`--input-dir`, `--label`), with Qu et al., Yoo et al., and Cohen et al. The baseline values are fixed to the paper's setting (20 bits, 200 tokens, 10% budget). |
| `codebook_spread.py` | Nearest-neighbour distance statistics of a codebook. |
| `spread_vs_n.py` | The same statistics swept over `n`, as a table and a plot. |
| `benchmark_search.py` | Codebook search time per query. With a Levenshtein distance it times the best match and the runner-up, as the evaluation scripts search (`--top-k 1` for the best match only). |
| `match_rate_table.py` | One table (Markdown and CSV) from several `matchrate_at_fpr.py` outputs, such as several payload sizes and decoders. |
| `plot_spread_comparison.py` | The spread figure: linear against RNG codebooks under both distances, from four `spread_vs_n.py` outputs. |
| `choose_indel_cost.py` | Chooses λ of the weighted Levenshtein decoder on validation texts and reports every decoder on held-out texts; see [Weighted Levenshtein](#weighted-levenshtein-λ). |
| `benchmark_tokenizer.py` | Overhead of the TI correction. |
| `perplexity.py` | Token-level perplexity of human, non-watermarked, and watermarked text under an evaluator model. Multi-GPU. |
| `perplexity_boxplot.py` | Box plot of the perplexity results. |
| `diversity.py` | Distinct-1, Distinct-2, and trigram repetition rate. CPU only. |
| `llm_judge.py` | Pairwise LLM-as-a-judge comparison of watermarked and non-watermarked text, using an OpenAI-compatible API or a local model. The rubric is fixed to how believable a text is as a human-written product review or social media post, and the two runs are paired by identical prompt. `--both-orders` judges each pair twice with the texts swapped, and a text wins only if it wins both times. Texts that ran into `--max-tokens` without an end are left out. |

**API access.** The paraphrasing attack and the API judge call an OpenAI-compatible endpoint.

- The attack needs `--api-base-url`, `--paraphrase-model` and a key (`--api-key` or the `OPENROUTER_API_KEY` environment variable). To run without paraphrasing, pass `--attacks deletion insertion synonym`.
- The judge takes its key from `--api-key`, `OPENROUTER_API_KEY` or `OPENAI_API_KEY`, and uses the OpenAI endpoint unless `--api-base-url` is given.
- On OpenRouter many companies host the same model, at different precisions, and by default each request goes to any of them. `--provider` (judge) and `--paraphrase-provider` (attack) name the one host that answers, such as `siliconflow/fp8`; a request it does not answer fails. `--thinking` and `--paraphrase-thinking` set how much a thinking model thinks first. Both are recorded with the results. Even so, a service can answer the same request differently on another day.
- In Docker, put the keys into `.env` (see [Running in Docker](#running-in-docker)); the variables are then set inside every container.
- Failed or unreadable judge answers are counted on their own and left out of the win and tie rates, which are taken over the answered pairs. Skipped paraphrase calls count as misses in the attack table and are left out of the outcome shares. Check the `Errors` and `failed` lines and the `Skipped` column in the respective `results.txt`. When more than `--max-failure-rate` of the calls fail (default 0.05), both scripts still write their files and then end with an error (exit code 3).
- The judge and the paraphrasing service are outside this repository, so two runs of these two steps do not give the same texts.

The insertion and synonym attacks need NLTK data (a tagger, WordNet and a word list). The Docker image holds fixed copies; outside Docker they are downloaded into `cache/nltk/` on first use.

**Attacked texts are saved and can be scored again.** `attack_robustness.py` writes, next to `results.txt`:

- `baseline.csv`: for every unattacked text, the tokens and bits the decoder reads from it and what the search found.
- `detail_<attack>.csv`: for every attacked text, the original and the attacked text, the attacked tokens (`attacked_token_ids`) and the full read (`attacked_bits`), the search result, and two measured distances between the attacked read and the original read: `token_edit_distance` and `bit_edit_distance`. They show what an attack did to the text as the decoder sees it. A changed token can change two bits, its own and the next one, so the attack budget alone does not say how many bits moved.
- `attack_config.json`: the run's watermark settings, the attack settings and the decoder used.

`--from-attacks <folder>` scores such a folder again without attacking and without a tokenizer; `--distance`, `--length-policy` and `--short-reads` choose the decoder. Comparing decoders this way uses identical attacked texts, which the paraphrasing attack could not give twice. Each attack has its own random stream, so an attack produces the same texts whichever other attacks run beside it.

An attacked text rarely gives exactly `u` bits, and what the decoder does then is part of the result. Every row names it in `length_policy`, with `read_length`, `query_length`, `cut_bits` and `padded_bits`:

- `--length-policy cut` (default) searches the first `u` bits of a longer read; `full` searches the whole read and works with a Levenshtein distance only (`--no-truncate` is the older name for it).
- A Levenshtein search takes a read shorter than `u` as it is. Hamming distance needs `u` bits: `--short-reads pad` (default) adds zeros at the end, `reject` does not search the read and counts a miss. The policy is then named `cut+pad` or `cut+reject`.

### Weighted Levenshtein (λ)

The weighted Levenshtein distance charges 1 for a flipped bit and `λ` for an inserted or deleted bit. `λ = 1` is the standard Levenshtein distance. A larger `λ` makes a shift of the alignment dearer, so an unrelated codeword can no longer look close through one deletion plus one insertion, while a real shift (a deleted or inserted token) can still be followed. `λ` changes the extraction only, so every `λ` can be tried on the same saved reads.

- **Name.** `λ` is part of the distance name: `--distance wlev-2-triton` (GPU) or `wlev-2` (CPU), in `main.py`, `re_search.py`, `matchrate_at_fpr.py`, `auroc.py`, `attack_robustness.py` and `benchmark_search.py`. The name, and with it `λ`, goes into `config.json`, result folder names and cache file names, and runs are matched on it. `λ` must be at least 1 and a multiple of 0.5.
- **Unit.** Costs are doubled so that the arithmetic stays in whole numbers: a weighted distance is written in half-steps (`7` means 3.5), in `generations.csv`, thresholds and plots alike. `config.json` records `"indel_cost"` and `"distance_unit": 0.5`, and `results.txt` says so in a line of its own.
- **Exact search.** The search is exact, like the others. It takes the two nearest codewords by standard Levenshtein distance, computes their weighted distances, and uses the larger as a bound `U`: a path that costs at most `U` has at most `U / 2λ` insertions and deletions, so the table is only computed on that band of diagonals. Every codeword within the bound gets its exact distance, and so the best match and the runner-up are exact. At `λ = 1` the standard search answers directly.
- **Speed.** Slower than the standard Levenshtein search, whose bit-parallel method only works when every edit costs 1. Time it with `benchmark_search.py --distance wlev-<λ>-triton`. The GPU kernel is written out for each band width (rounded up to a multiple of 8) and compiled on first use.
- **Choosing λ.** `choose_indel_cost.py` scores the saved reads of unedited texts (`--unedited` runs) and attacked texts (`--attacked` folders of `attack_robustness.py`) with Hamming and with every `λ` of `--indel-costs`. Each decoder gets its own threshold per setting from the texts without a watermark (`--unedited-negatives`, `--attacked-negatives`). Odd prompt numbers are the validation half: they set the thresholds and choose `λ` (the largest mean validation share of correct IDs over the settings, then the fewest wrong IDs, then the smaller `λ`). Even prompt numbers are the held-out half, for which the script reports correct, wrong and rejected, the FPR, the search time per read, and how every `λ` differs from `λ = 1` and from Hamming on the same texts, with a 95% interval from a bootstrap by prompt. It writes `results.txt`, `results.json` and `texts.csv`.

## Reproducing the paper

Each experiment is a script in `runs/`; [Running in Docker](#running-in-docker) explains how to start one, stop it and change its settings.

| Experiment | What it does | In the paper |
|---|---|---|
| `match-rate-payload-sizes` | Match rate for 16, 20 and 24 bits on OpenGen | Table II |
| `match-rate-across-models` | Match rate at FPR ≤ 1% for six models on Essays (all 2,064 prompts) and as many prompts of HC3, pooled and each on its own | Table III |
| `extraction-time` | Search time per read | Table IV |
| `attack-robustness` | Word deletion, insertion, synonyms and paraphrasing; reads that grew are searched cut to `u` bits and in full (`LENGTHS`) | Fig. 2 (cut) |
| `roc-curves` | ROC curves and AUROC | Appendix, AUROC |
| `codebook-spread` | Linear against RNG codebooks | Appendix, codebook spread |
| `tokenization-overhead` | Time of the round-trip check | Appendix, TI correction |
| `text-quality` | Perplexity and lexical diversity | Appendix, text quality |
| `llm-judge` | LLM judge, on pairs that differ only in the watermark | Table VI |
| `decoders-on-unedited-texts` | Hamming and weighted Levenshtein on unedited texts of the Instruct models | Revision |
| `decoders-on-attacked-texts` | The same decoders on the attacked texts, read cut to `u` bits and whole | Revision |
| `bias-ablation` | Logit bias 0, 2, 4 and 6, greedy and sampled | Revision |

The BCH results of `match-rate-payload-sizes`, `match-rate-across-models`, `extraction-time` and `roc-curves` come from the scripts of the same names on the `bch` branch. Table V states properties of the BCH codes; the results of that branch's `extraction-time` list them.

`attack-robustness`, `decoders-on-attacked-texts` and `llm-judge` call a paid outside service and need `OPENROUTER_API_KEY` in `.env`; `ATTACKS="deletion insertion synonym"` leaves the paraphrases out of the first two. `text-quality`, `llm-judge` and `bias-ablation` load a 31B evaluator for perplexity, which needs about 65 GB of card memory.

The rest of this section explains the commands behind these scripts, for running a part by hand. `<run>` stands for a run directory created by `main.py`.

**Match rate on 200 tokens (Table II).** Llama 2 7B on OpenGen, with `--n` set to 16, 20 and 24. Generate once with Hamming search, then reuse the same texts for Levenshtein, and score each with `matchrate_at_fpr.py` as described below: the numbers of Table II are match rates at FPR ≤ 1%, like those of Table III.

```bash
python main.py --model meta-llama/Llama-2-7b-hf \
  --dataset jaroslawjanas/open-generation-data default train prefix \
  --n 24 --u 200 --n-prompts all --context-window 5000 --distance hamming

python scripts/re_search.py output/<run> --distance levenshtein-triton
```

**Match rate at FPR ≤ 1% across models.** Run `main.py` with `--n 24` and with `--u 127` or `--u 200` for each of the six models, on the default Essays-With-Instructions dataset and on HC3. The experiment uses all 2,064 prompts of Essays and 2,064 of HC3, drawn with the fixed `--seed` (earlier versions of the paper: 200 of each); a prompt that a dataset holds several times is used once. The paper's HC3 prompts are the `question` column of the `train` split. HC3 is stored on the Hub with a loading script, which the `datasets` version in `environment.yml` no longer runs, so `--dataset Hello-SimpleAI/HC3 <subset> <split> <column>` does not work with it. Name the repository's data file instead, with the commit, so that the same rows are read every time: `--dataset hf://datasets/Hello-SimpleAI/HC3@4d0ff18143b5a7e1b1e79beb540c04549d1e59d3/all.jsonl default train question` (24,322 rows; the other columns are `human_answers`, `chatgpt_answers` and `source`).

`matchrate_at_fpr.py` pools every watermarked run directly under `--output-root` that matches `--n`, `--u`, the metric, the generator and the key, whatever its dataset; `--runs` names the run folders instead. Runs with `--bias 0` are not pooled: they are the negatives. So give the runs for this table a folder of their own, either by writing them there with `--output-dir <folder>/<run>` or by moving them. Add one `--bias 0` run per model and dataset, with the decoding settings of the watermarked runs and `--u 200`, which serves both columns. Then run the script once per table column:

```bash
python main.py --model <model> --dataset <dataset ...> --n 24 --u 200 --n-prompts 2000 --bias 0 \
  --output-dir output/fpr_table/<model>_<dataset>_unwatermarked
python scripts/matchrate_at_fpr.py --n 24 --u 127 --distance hamming --negatives both --z 10000 \
  --fpr-target 0.01 --output-root output/fpr_table
```

Repeat with `--u 200` and with `--distance levenshtein-triton`. Levenshtein runs can come from `main.py` or from `re_search.py`.

**AUROC.** `auroc.py` takes one run per call and uses that run's metric, so call it on the Hamming run and on the Levenshtein run (or its `re_search.py` copy). Generated negatives are looked up next to the run, or under `--negatives-root`:

```bash
python scripts/auroc.py --input-dir output/<hamming-run> --negatives both --z 50000
python scripts/auroc.py --input-dir output/<levenshtein-run> --negatives both --z 50000
python scripts/combine_auroc.py \
  --input-dir "output/auroc_*_hamming_*" --label Hamming \
  --input-dir "output/auroc_*_levenshtein*" --label Levenshtein
```

The BCH curve comes from `scripts/auroc_bch.py` on the `bch` branch; add `--input-dir "output/auroc_bch_*" --label BCH` to include it.

**Attack robustness.** `n = 20`, `u = 200`, Llama 2 7B on OpenGen, 10% budget. `<run>` must be the original `main.py` run, not a `re_search.py` copy, because the attacks need the generated text; `--distance` selects the metric used after the attack. The experiment scripts use GLM 5.3 Flash as the paraphraser (GPT-oss-120B in earlier versions of the paper), and the API key is read from `--api-key` or `OPENROUTER_API_KEY`.

```bash
python scripts/attack_robustness.py --input-dir output/<run> --attack-budget 0.1 \
  --distance levenshtein-triton \
  --api-base-url https://openrouter.ai/api/v1 --paraphrase-model <model>

python scripts/compare_robustness.py --input-dir output/word_attack_n20_u200_budget-0p1_<timestamp>

# the same attacked texts under another decoder, without attacking again
python scripts/attack_robustness.py --from-attacks output/word_attack_n20_u200_budget-0p1_<timestamp> \
  --distance hamming

# and with the reads that grew searched in full, not cut to their first u bits (Levenshtein distances only)
python scripts/attack_robustness.py --from-attacks output/word_attack_n20_u200_budget-0p1_<timestamp> \
  --distance levenshtein-triton --length-policy full

# thresholds per attack from the texts without a watermark, attacked the same way
python scripts/attack_robustness.py --input-dir output/<bias-0 run> --attack-budget 0.1 \
  --distance levenshtein-triton --output-dir output/attack_negatives
python scripts/attack_robustness.py --from-attacks output/word_attack_n20_u200_budget-0p1_<timestamp> \
  --negatives output/attack_negatives
```

With `--negatives`, `results.txt` and `results.json` add, for no attack and for each attack, a threshold set on the attacked negatives (odd prompt numbers), the FPR on the rest, and the three outcomes. The negatives' saved reads are scored with the decoder and length policy of the run they are compared with. Here the bias-0 run must have the same `u` as the watermarked run: an attacked read of a longer text does not stand for a shorter one, because after a deletion it still gives `u` real bits.

**Weighted Levenshtein decoder.** Unedited texts: Llama 3.2 3B Instruct and Mistral 7B Instruct at `n = 24`, `u = 127`, with one `--bias 0` run each. Edited texts: the attacks above on Llama 2 7B at `n = 20`, `u = 200`, with the bias-0 run attacked the same way. Then, per model:

```bash
python scripts/choose_indel_cost.py \
  --unedited output/<run> --unedited-negatives output/<bias-0 run> \
  --attacked output/<attack folder> --attacked-negatives output/<attack folder of the bias-0 run> \
  --indel-costs 1 1.5 2 3 --output-dir output/choose_<model>
```

Give `--attacked` folders made with `--attacks deletion insertion synonym` (and paraphrase, if used) for both the watermarked and the bias-0 run. `--length-policy full` searches whole attacked reads; Hamming is then left out, because it needs reads of `u` bits.

**Extraction time.** Repeat both with `--u 200`:

```bash
python scripts/benchmark_search.py --n 24 --u 127 --z 10000 --distance levenshtein-triton
python scripts/benchmark_search.py --n 24 --u 127 --z 10000 --distance hamming --faiss-threads 8
python scripts/benchmark_search.py --n 24 --u 127 --z 1000 --distance wlev-2-triton
```

**Codebook spread (linear vs. RNG).** Repeat with `--u 200` and with `--distance levenshtein-triton`:

```bash
python scripts/spread_vs_n.py --n 24 --u 127 --z 50000 --distance hamming
python scripts/spread_vs_n.py --n 24 --u 127 --z 50000 --distance hamming --codebook-generation rng
```

**Tokenization-inconsistency overhead.** Like `main.py`, this script takes the token for a gated model from `.hftoken`.

```bash
python scripts/benchmark_tokenizer.py --model meta-llama/Llama-2-7b-hf --n-prompts 500 --max-tokens 200
```

**Text quality.** Each comparison needs a non-watermarked baseline and a watermarked run that share the model, `--dataset`, `--seed`, `--n-prompts`, `--n` and `--u`. For a matched comparison the baseline differs only by `--bias 0`. The paper's judge study gave the baseline `--temperature 0.6 --top-p 0.9` and the watermarked run greedy decoding; `perplexity.py` and `diversity.py` now list each source run's settings in `results.txt` and `sources.json`, and warn when two runs differ in more than the watermark.

- Judge: Mistral 7B Instruct on SAR Prompts at `u = 127` and `u = 200`, each text going on to the end of its sentence (`--max-tokens 300`), judged in both orders by GLM 5.3 Flash (Gemma 4 31B IT in earlier versions of the paper).
- Perplexity: Llama 2 7B on OpenGen at `u = 200`, evaluated with Gemma 4 31B.
- Diversity: both of the above at `u = 200`.

```bash
python scripts/llm_judge.py --no-watermark-text output/<baseline> --watermarked-text output/<run> \
  --judge-backend openai --judge-model <model> --api-base-url https://openrouter.ai/api/v1

python scripts/perplexity.py --no-watermark-text output/<baseline> --watermarked-text output/<run> \
  --model <evaluator-model>

python scripts/diversity.py --no-watermark-text output/<baseline> --watermarked-text output/<run>
```

**BCH variant.** The `bch` branch has its own `main.py` (direct BCH encoding and decoding, no codebook) and its own analysis scripts. Work in a separate clone or worktree, for example `git worktree add ../llmw-bch bch`: `output/` is not tracked, so a plain `git checkout bch` would share it between the branches, and that branch's `matchrate_at_fpr.py` pools every run with the same `n` and `u`. The branch holds the same `environment.yml` and Docker setup, so it runs in the same image; its containers are named `codebook-bch-<name>`.

```bash
# on the bch branch
python main.py --model meta-llama/Llama-2-7b-hf --n 24 --u 127 --n-prompts all
python scripts/matchrate_at_fpr.py --n 24 --u 127 --z 10000
python scripts/auroc_bch.py --input-dir output/<run> --z 50000
python scripts/benchmark_bch_decode.py --n 24 --u 127 --z 10000
```

Datasets: [OpenGen](https://huggingface.co/datasets/jaroslawjanas/open-generation-data), [Essays-With-Instructions](https://huggingface.co/datasets/ChristophSchuhmann/essays-with-instructions), [HC3](https://huggingface.co/datasets/Hello-SimpleAI/HC3), and [SAR Prompts](https://huggingface.co/datasets/jaroslawjanas/sar-prompts) (review-style and social-post prompts).

## Implementation notes

### Repository layout

```
main.py                        generation + extraction pipeline
src/
  llm_watermark.py             LLMWatermarkEncoder, LLMWatermarkDecoder
  codebooks/
    base.py                    CodebookBase: builds and caches the codeword table
    generation.py              linear, RNG, and BCH codeword generators
    hamming.py                 CodebookHamming (Faiss)
    levenshtein.py             CodebookLevenshtein (Numba)
    levenshtein_triton.py      CodebookLevenshteinTriton (Triton GPU kernels)
    weighted_levenshtein.py    weighted Levenshtein search, CPU (Numba) and GPU (Triton)
    distances.py               the distance names (hamming, levenshtein, wlev-<λ>) and their units
  codebook.py                  deprecated stub, superseded by codebooks/
  model_formatters.py          chat-template formatting
  paths.py, utils.py           cache and result paths, dataset and token loading
scripts/                       analysis and benchmark scripts
environment.yml                the Python environment, one exact version per package
docker/
  Dockerfile, build.sh         the environment image and how it is built
  run.sh                       run a command in a container, with this folder at /work
  check.sh, check_env.py       check an image on a machine, including the paper's values
  check_experiments.sh         run every experiment at a tiny size (stub_service.py: its stand-in for the paid service)
  fixtures/                    the stored values those checks compare with
runs/
  <experiment>.sh              one experiment each: settings, then generate, score, table or figure
  common.sh, step.sh           the runs they share, and how steps are run once
```

Not tracked: `cache/` (models, datasets, codebooks), `output/` (results), `logs/` (job and build logs), `.home/` (what libraries write to the home folder inside a container), `.hftoken` and `.env`.

### Codebook storage

The table is stored bit-packed as `cache/codebooks/codebook_c-<generator>_n<n>_u<u>_sk-<key>.npz`. Next to it are a Faiss index for Hamming search and a packed index for Levenshtein search, which the Numba and Triton backends share. Generation is deterministic in `(n, u, key, generator)`. At `n = 24`, `u = 127` the table takes about 256 MB, and each index about as much again.

The secret key appears in the codebook file name, in `config.json`, in `results.txt` and in the console output, so treat `cache/`, `output/` and logs as secret when you use a real key.

### Why a linear code

In a linear code, every codeword has the same nearest-neighbour Hamming distance, so all payloads get the same error tolerance. With independent random codewords some payloads end up unluckily close to a neighbour: at `n = 24`, `u = 127` and the default key, the minimum distance is 35 for the linear code versus a sampled minimum of 25 for RNG.

The codewords of a linear code are all different exactly when its generator matrix has full rank over GF(2). The matrix is drawn from the secret key and then checked (`LinearCodeGenerator.generator_matrix()`). A draw of lower rank is thrown away and the next one is seeded by `linear-G-2`, then `linear-G-3`, and so on, so a key always leads to the same matrix; a key whose first draw is good keeps the codebook it always had. One draw fails with a chance of about 2<sup>n−u</sup>. `config.json` records the rank and the number of draws of every run.

### Search backends

All three are exact brute-force searches.

- *Hamming* uses a Faiss `IndexBinaryFlat` on CPU.
- *Levenshtein (CPU)* uses Myers' bit-parallel algorithm, JIT-compiled with Numba and run in parallel across CPU cores.
- *Weighted Levenshtein (CPU and GPU)* computes the dynamic-programming table on a band of diagonals around the main one, wide enough for every path within a bound taken from the two nearest codewords by standard Levenshtein distance (see [Weighted Levenshtein](#weighted-levenshtein-λ)). The GPU kernel keeps one register per diagonal and is generated for each band width.
- *Levenshtein (GPU)* runs the same algorithm in custom Triton kernels, with one GPU thread per codeword and the whole dynamic-programming loop inside the kernel. It is about 40× faster than the Numba backend at `n = 24` and returns identical results. Queries up to 192 bits use specialized kernels that keep all state in registers; longer queries fall back to a general kernel that keeps its state in GPU memory and is slower per bit.

### Tokenization-inconsistency (TI) correction

The extractor sees text, not token IDs, and re-tokenizing can give other tokens than were generated. A bit is then read from another token than it was put into, and when the number of tokens changes, every later bit shifts. During generation, each sampled token is therefore checked with a decode–encode round trip; a token after which the generated tokens do not come back as the same token IDs is masked and another is sampled from the same logits. The same number of tokens is not enough to pass: until December 2026 the check compared counts only, and `config.json` now names the check in `ti_check`.

If 100 candidates in a row fail, the first one (the model's own choice) is kept and the correction is switched off for the rest of that text, because with one token that does not round-trip every later check would fail as well. `results.txt` reports the number of such unresolved texts, and the number of texts whose tokens read back differently from the generated ones. The correction needs no extra model calls and adds little to the generation time.

### Multi-GPU

`main.py` starts one generation process per GPU and distributes prompts round-robin. The main process consumes results from a queue and runs the codebook search. `--dedicated-search-gpu` and `--delayed-search` keep the GPU search from competing with generation for memory.

### Encoder and decoder must use the same device type

The vocabulary split uses `torch.randperm` with a seeded generator, and PyTorch produces different permutations on CPU and on CUDA for the same seed. Text generated on a GPU therefore has to be read back on a GPU, and likewise for CPU. Using the other device type yields roughly 50% bit agreement, which looks like an unwatermarked text. `scripts/attack_robustness.py`, which re-reads text, takes the device from `config.json` for this reason.

## Limitations

- **Codebook size.** Generating and storing the codebook costs O(2<sup>n</sup> · u), and every extraction compares the query with all 2<sup>n</sup> codewords. A 24-bit payload is comfortable; a 32-bit payload would need about 64 GB at `u = 127`. The paper suggests splitting a longer text into blocks (for example two 16-bit payloads over 256 tokens); this repository embeds a single block per text.
- **Low-entropy models.** Instruction-tuned models produce peaked output distributions that can overpower the logit bias. That lowers the match rate, most of all on short texts and with Levenshtein search.
- **Insertions and heavy rewriting.** Inserted words lower the match rate much more than deleted ones, also with Levenshtein search, and strong paraphrasing is out of scope.
- **Fixed length.** At most `u` tokens are generated per text, and texts that end earlier are not scored.

## Citation

```bibtex
@misc{janas2026lookitup,
  title  = {Look It Up: Multi-bit {LLM} Watermarking via Codebook Search},
  author = {Janas, Jaros{\l}aw and Morawiecki, Pawe{\l} and Pieprzyk, Josef},
  year   = {2026},
  note   = {Preprint}
}
```

## Acknowledgements

This work was supported in part by the National Science Centre, Poland, under Grant OPUS 2023/49/B/ST6/02580.

The token-level biasing follows ["A Watermark for Large Language Models"](https://arxiv.org/abs/2301.10226) (Kirchenbauer et al., 2023). Some code is adapted from [llmw-lagrange](https://github.com/jaroslawjanas/llmw-lagrange). The search backends build on [Faiss](https://github.com/facebookresearch/faiss), [Numba](https://numba.pydata.org/), and [Triton](https://github.com/triton-lang/triton); BCH codes use [galois](https://github.com/mhostetter/galois).
