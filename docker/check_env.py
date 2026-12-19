"""Python side of docker/check.sh: is the environment complete, and does it give the paper's values?

    python docker/check_env.py card              torch sees the cards given to the container and can compute on each
    python docker/check_env.py packages          the packages the code imports are there; prints their versions
    python docker/check_env.py reference         small codebooks and the prompt order equal the stored reference values
    python docker/check_env.py paper-row         a text of a paper run is read back to the bits stored with it (needs a card)
    python docker/check_env.py search [cpu]      the search backends agree with a plain computation and with each other
    python docker/check_env.py order             the workers' results are handed on in the order of their prompts
    python docker/check_env.py outputs [--files-only] DIR ...
                                                 each folder is a complete run of main.py or scripts/re_search.py, and
                                                 every payload in it was found again (--files-only: not the payloads)

Not part of docker/check.sh (slow, or they need the network). Run them when a
package version changes:

    python docker/check_env.py paper-codebook    the paper's n=24, u=200 codebook is rebuilt and has the hash stored with the paper's run
    python docker/check_env.py paper-texts RUN [N]
                                                 the first N (default 50) texts of a stored run folder are tokenized with the
                                                 model's own tokenizer and read back to the stored token ids and bits (needs the
                                                 run folder, a card if the run used one, and access to the model's tokenizer)
    python docker/check_env.py datasets          the paper's datasets load
    python docker/check_env.py record            write docker/fixtures/reference.json

`record` belongs to an environment that is known to be right, never to a new one:
the file it writes is what every later environment is compared with. The values in
the repository were recorded in the environment that also reads the paper's runs
back correctly (torch 2.5.1, numpy 2.2.6, galois 0.4.6).

Why these checks. A watermark can only be read by an environment that draws the
same green lists and builds the same codebook as the one that wrote it. The green
lists come from torch.randperm and the codebooks from numpy's generator, so a new
version of either could silently change both. `paper-row` and `reference` would
then fail.
"""
import hashlib
import json
import os
import platform
import sys
import tempfile

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
os.chdir(REPO)  # the code's cache/ and output/ are relative to the repository root

FIXTURES = os.path.join(REPO, "docker", "fixtures")
REFERENCE = os.path.join(FIXTURES, "reference.json")
PAPER_ROW = os.path.join(FIXTURES, "paper_row.json")

KEY = "25111915"  # the code's default secret key, which the paper's runs used

# Small codebooks whose hashes are stored: (generator, n, u).
# bch at u=100 is cut down from a 127-bit code, at u=127 it is used whole.
CODEBOOKS = (("linear", 10, 127), ("linear", 10, 200), ("rng", 10, 127), ("bch", 10, 127), ("bch", 10, 100))

# Codeword lengths for the search check. The Levenshtein kernels on the card are
# written separately for 1, 2, 3 and more 64-bit blocks; these lengths use one each.
SEARCH_N = 10
SEARCH_SIZES = (60, 127, 180, 200)
SEARCH_QUERIES = 24


def _fixture(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _write_json(path, data):
    """One line per value and every list on one line, so a changed value is one changed line."""
    def text(value, depth):
        if isinstance(value, dict):
            pad = " " * depth
            body = ",\n".join(f"{pad} {json.dumps(k)}: {text(v, depth + 1)}" for k, v in value.items())
            return "{\n" + body + "\n" + pad + "}"
        return json.dumps(value)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text(data, 0) + "\n")


def _draws(tag, count, below):
    """`count` integers in [0, below): the same on every machine and with every package version."""
    out, i = [], 0
    while len(out) < count:
        digest = hashlib.sha256(f"{tag}:{i}".encode()).digest()
        out.extend(int.from_bytes(digest[j:j + 4], "big") % below for j in range(0, 32, 4))
        i += 1
    return out[:count]


def _generator(kind):
    from src.codebooks import BCHCodewordGenerator, LinearCodeGenerator, RNGCodewordGenerator
    return {"linear": LinearCodeGenerator, "rng": RNGCodewordGenerator, "bch": BCHCodewordGenerator}[kind]


def _codebook_hash(packed):
    """The hash main.py writes to config.json as codebook_hash."""
    return hashlib.sha256(np.ascontiguousarray(packed, dtype=np.uint8).tobytes()).hexdigest()


def _codebook_hashes():
    out = {}
    for kind, n, u in CODEBOOKS:
        packed = _generator(kind)(n=n, u=u, secret_key=KEY).generate(workers=1, chunk_rows=None)
        out[f"{kind}_n{n}_u{u}"] = _codebook_hash(packed)
    return out


def _prompt_order():
    from src.utils import get_shuffled_texts
    return [int(text) for text in get_shuffled_texts([str(i) for i in range(50)], 42)]


def _versions():
    from importlib.metadata import PackageNotFoundError, version
    out = {"python": platform.python_version()}
    for name in ("torch", "transformers", "tokenizers", "huggingface_hub", "safetensors", "accelerate", "datasets",
                 "numpy", "scipy", "pandas", "sentencepiece", "protobuf", "faiss-cpu", "numba", "llvmlite", "galois",
                 "triton", "triton-windows", "rapidfuzz", "nltk", "matplotlib", "seaborn", "openai"):
        try:
            out[name] = version(name)
        except PackageNotFoundError:
            pass
    return out


# ---------------------------------------------------------------------------
# search
# ---------------------------------------------------------------------------

def _search_queries(bits, u):
    """Noisy copies of codebook rows.

    Returns (same_length, edited): the first list has bits flipped only, the second
    also has bits removed and inserted, so its queries are shorter than u or as long.
    """
    rows = _draws(f"row-u{u}", SEARCH_QUERIES, bits.shape[0])
    same_length, edited = [], []
    for q, row in enumerate(rows):
        query = bits[row].copy()
        for position in _draws(f"flip-u{u}-q{q}", 3 + q % 12, u):
            query[position] ^= 1
        same_length.append(query.copy())
        query = query.tolist()
        cuts = _draws(f"cut-u{u}-q{q}", 2, u - 2)
        del query[cuts[0]]
        if q % 2:
            query.insert(cuts[1], q % 4 // 2)   # one bit removed, one inserted: length u
        else:
            del query[cuts[1]]                  # two bits removed: length u - 2
        edited.append(np.array(query, dtype=np.uint8))
    return same_length, edited


def _search_distances(device):
    """Nearest-codeword distances of every backend, and of a plain computation, per codeword length.

    device: "cuda" also runs the Triton search, "cpu" leaves it out.
    """
    from rapidfuzz.distance import Levenshtein
    from src.codebooks import (CodebookBase, CodebookHamming, CodebookLevenshtein, CodebookLevenshteinTriton,
                               LinearCodeGenerator)
    out = {}
    # the small codebooks and their indexes are built in a throwaway folder, not in cache/
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        for u in SEARCH_SIZES:
            base = CodebookBase(n=SEARCH_N, u=u, secret_key=KEY, generator_cls=LinearCodeGenerator,
                                cache_dir=folder, workers=1)
            bits = np.unpackbits(base.packed_codes, axis=1, bitorder="big")[:, :u]
            same_length, edited = _search_queries(bits, u)

            as_text = ["".join(map(str, row)) for row in bits.tolist()]
            plain_hamming = [int((bits != query).sum(axis=1).min()) for query in same_length]
            plain_edit = [min(Levenshtein.distance("".join(map(str, query.tolist())), row) for row in as_text)
                          for query in edited]

            hamming = CodebookHamming(base)
            numba = CodebookLevenshtein(base)
            result = {
                "plain_hamming": plain_hamming,
                "plain_levenshtein": plain_edit,
                "faiss": [hamming.find_closest_match(query)[2] for query in same_length],
                "numba": [numba.find_closest_match(query)[2] for query in edited],
            }
            # the batch search is separate compiled code: best match, and the two best matches
            _, _, batch = numba.find_closest_match_batch(edited)
            result["numba_batch"] = [int(d) for d in np.asarray(batch).reshape(-1)]
            _, _, two_best = numba.find_closest_match_batch(edited, top_k=2)
            result["numba_two_best"] = [[int(d) for d in row] for row in np.asarray(two_best)]
            if device == "cuda":
                triton = CodebookLevenshteinTriton(base, device="cuda")
                result["triton"] = [triton.find_closest_match(query)[2] for query in edited]
                _, _, batch = triton.find_closest_match_batch(edited)
                result["triton_batch"] = [int(d) for d in np.asarray(batch).reshape(-1)]
            out[f"u{u}"] = result
    return out


# ---------------------------------------------------------------------------
# the checks
# ---------------------------------------------------------------------------

def card():
    print("python", platform.python_version(), "| torch", torch.__version__, "| built for CUDA", torch.version.cuda)
    assert torch.cuda.is_available(), "torch does not see a card (was the container started with --gpu N?)"
    # the container sees exactly the cards --gpu named, numbered from 0
    n = torch.cuda.device_count()
    print(f"cards visible in this container: {n}")
    for i in range(n):
        cap = torch.cuda.get_device_capability(i)
        mem = torch.cuda.get_device_properties(i).total_memory / 2 ** 30
        print(f"card {i}: {torch.cuda.get_device_name(i)} | {mem:.0f} GB | sm_{cap[0]}{cap[1]}")
        # plain float32: every card can do it, old ones included
        x = torch.randn(1024, 1024, device=f"cuda:{i}")
        y = x @ x
        assert torch.isfinite(y).all(), f"a matrix product on card {i} gave non-finite values"
    print("a matrix product runs on every visible card")


def _lock_differences():
    """Where the installed packages differ from docker/pip-lock.txt ([] if nowhere)."""
    import re
    from importlib.metadata import distributions

    def norm(name):
        return re.sub(r"[-_.]+", "-", name).lower()

    with open(os.path.join(REPO, "docker", "pip-lock.txt"), encoding="utf-8") as f:
        pairs = [line.strip().split("==", 1) for line in f if line.strip() and not line.startswith("#")]
    locked = {norm(name): version for name, version in pairs}
    installed = {norm(dist.metadata["Name"]): dist.version for dist in distributions()}
    # "pip freeze" leaves out pip itself and, depending on its version, a few packaging tools
    for name in ("pip", "setuptools", "wheel", "distribute"):
        if name not in locked:
            installed.pop(name, None)
    return sorted(f"{name}: installed {installed.get(name, 'no')}, lock {locked.get(name, 'no')}"
                  for name in set(locked) | set(installed) if locked.get(name) != installed.get(name))


def _compare_with_lock():
    # The lock describes the image. Elsewhere (a conda environment) other versions are expected.
    if not os.environ.get("LLMWC_IMAGE"):
        print("(not started through docker/run.sh: the packages are not compared with docker/pip-lock.txt)")
        return
    differences = _lock_differences()
    assert not differences, (
        "this image does not hold the versions of docker/pip-lock.txt (rebuild it: docker/build.sh): "
        + "; ".join(differences[:8]))
    print("every installed package has the version docker/pip-lock.txt gives it")


def packages():
    for name, value in _versions().items():
        print(f"{name:16s} {value}")
    _compare_with_lock()
    import src.codebooks, src.llm_watermark, src.model_formatters, src.paths, src.utils  # noqa: F401
    print("the src package imports (Faiss, Numba and Triton included)")


def _loader_keeps_bit_strings():
    """The scripts' loader returns the bit strings of a results file exactly as written.

    The strings here start with zeros: a reader that takes them for numbers drops those.
    """
    from scripts.utils.loading import load_experiment
    rows = [("00000" + "1" * 95, "00" + "10" * 49), ("1" + "0" * 99, "0" + "1" * 99)]
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        with open(os.path.join(folder, "config.json"), "w", encoding="utf-8") as f:
            json.dump({}, f)
        with open(os.path.join(folder, "generations.csv"), "w", encoding="utf-8", newline="") as f:
            f.write("codeword,watermark,decoded_codeword\n")
            f.writelines(f"{sent},{i},{read}\n" for i, (sent, read) in enumerate(rows))
        table = load_experiment(folder)["generations"]
    got = [(str(sent), str(read)) for sent, read in zip(table["codeword"], table["decoded_codeword"])]
    assert got == rows, (
        "the scripts' loader changes the bit strings of a results file (leading zeros lost?): "
        f"lengths read {[(len(a), len(b)) for a, b in got]}, written {[(len(a), len(b)) for a, b in rows]}")
    print("  result files: bit strings that start with zeros are read back unchanged")


def reference():
    stored = _fixture(REFERENCE)
    got = _codebook_hashes()
    for name, value in stored["codebook_sha256"].items():
        assert got.get(name) == value, (
            f"the codebook {name} differs from the stored one: a text watermarked before could not be "
            f"looked up in a codebook built here (hash {got.get(name)}, stored {value})")
        print(f"  codebook {name}: as stored")
    assert _prompt_order() == stored["prompt_order_seed42"], "seed 42 gives another prompt order than stored"
    print("  prompt order for seed 42: as stored")
    _loader_keeps_bit_strings()


def paper_row():
    from src.llm_watermark import LLMWatermarkDecoder
    row = _fixture(PAPER_ROW)
    assert torch.cuda.is_available(), "this check needs a card: the paper's runs drew their green lists on one"
    # The decoder without its tokenizer (the model is gated): the token ids are stored,
    # so only the green lists are needed, and they depend on these values alone.
    decoder = object.__new__(LLMWatermarkDecoder)
    decoder.secret_key = row["secret_key"]
    decoder.green_list_fraction = row["green_fraction"]
    decoder.vocab_size = row["vocab_size"]
    decoder.u = row["u"]
    decoder.device = "cuda"
    bits, _, _ = decoder.decode(row["decoded_token_ids"])
    got = "".join(map(str, bits))
    want = row["decoded_codeword"]
    agreement = sum(a == b for a, b in zip(got, want)) / len(want)
    assert got == want, (
        f"the stored text reads back differently: {agreement:.3f} of the bits agree (about 0.5 means the green "
        f"lists here are unrelated to the paper's, so this environment cannot read the paper's watermarks)")
    print(f"  {row['source']}")
    print(f"  all {len(want)} bits read back as stored")


def _single_search_uses_one_thread():
    """A single Hamming search runs with one Faiss thread and leaves the thread count as it was.

    With more threads Faiss starts a parallel region per codebook block for nothing; on a
    many-core machine shared with other jobs that made one search at n=24 take seconds
    (see CodebookHamming.find_closest_match). A codebook small enough for a check does not
    show the slowdown, so this looks at the thread count in force while the search runs.
    """
    import faiss
    from src.codebooks import CodebookBase, CodebookHamming, LinearCodeGenerator

    class Spy:
        def __init__(self, index):
            self.index, self.threads = index, []

        def search(self, *args):
            self.threads.append(faiss.omp_get_max_threads())
            return self.index.search(*args)

    before = faiss.omp_get_max_threads()
    faiss.omp_set_num_threads(4)
    try:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            base = CodebookBase(n=SEARCH_N, u=100, secret_key=KEY, generator_cls=LinearCodeGenerator,
                                cache_dir=folder, workers=1)
            book = CodebookHamming(base)
            spy = Spy(book.index)
            book.index = spy
            bits, payload = book.get_random_row(1)
            _, found, distance = book.find_closest_match(bits)
        assert (found, distance) == (payload, 0), "a codeword is not found as itself"
        assert spy.threads == [1], f"a single Hamming search ran with {spy.threads} Faiss threads, not with 1"
        assert faiss.omp_get_max_threads() == 4, "a single Hamming search changed the Faiss thread count for good"
    finally:
        faiss.omp_set_num_threads(before)
    print("  a single Hamming search runs in one Faiss thread and leaves the thread count as it was")


def search(device="cuda"):
    stored = _fixture(REFERENCE)["search"]
    got = _search_distances(device)
    for size, result in got.items():
        assert result["faiss"] == result["plain_hamming"], f"{size}: Faiss and a plain Hamming search disagree"
        assert result["numba"] == result["plain_levenshtein"], f"{size}: Numba and rapidfuzz disagree"
        assert result["numba_batch"] == result["numba"], f"{size}: Numba's batch search and its single search disagree"
        assert [pair[0] for pair in result["numba_two_best"]] == result["numba"] and all(
            a <= b for a, b in result["numba_two_best"]), f"{size}: Numba's two best matches are wrong"
        assert result["plain_hamming"] == stored[size]["hamming"], f"{size}: Hamming distances differ from the stored ones"
        assert result["plain_levenshtein"] == stored[size]["levenshtein"], f"{size}: edit distances differ from the stored ones"
        line = f"  {size}: Faiss = plain Hamming, Numba (single and batch) = rapidfuzz"
        if device == "cuda":
            assert result["triton"] == result["numba"], f"{size}: Triton and Numba disagree"
            assert result["triton_batch"] == result["numba"], f"{size}: Triton (batch) and Numba disagree"
            line += " = Triton"
        print(line + f" ({len(result['numba'])} queries each)")
    _single_search_uses_one_thread()


def order():
    """The generation workers' results are handed on by prompt number, whatever order they arrive in."""
    import random
    from src.utils import ResultsInPromptOrder
    rng = random.Random(0)
    held = 0
    for trial in range(200):
        prompts, workers = rng.randint(1, 60), rng.randint(1, 4)
        lost = set(rng.sample(range(prompts), min(prompts, 2))) if trial % 4 == 0 else set()
        # main.py deals the prompts out to its workers in turn; each worker keeps its own order
        lanes = [[i for i in range(prompts) if i % workers == w] for w in range(workers)]
        arrivals = []
        while any(lanes):
            lane = rng.choice([lane for lane in lanes if lane])
            index = lane.pop(0)
            if index not in lost:
                arrivals.append({"prompt_idx": index})
        arrivals += [None] * workers
        stream = iter(arrivals)
        results = ResultsInPromptOrder(lambda: next(stream), workers)
        got = [item["prompt_idx"] for item, _ in results]
        assert got == sorted(set(range(prompts)) - lost), f"trial {trial}: the results came out as {got}"
        held += results.arrived_early
    assert held > 0, "no result ever arrived early, so the test showed nothing"
    print(f"  200 random arrival orders from 1 to 4 workers, some with lost prompts: all handed on in prompt order "
          f"({held} early arrivals held back)")


def outputs(*folders):
    import csv
    files_only = "--files-only" in folders
    folders = [folder for folder in folders if folder != "--files-only"]
    assert folders, "name at least one run folder"
    csv.field_size_limit(10 ** 9)
    for folder in folders:
        for name in ("config.json", "results.txt", "generations.csv"):
            assert os.path.isfile(os.path.join(folder, name)), f"{folder}: {name} is missing"
        with open(os.path.join(folder, "generations.csv"), newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        assert rows, f"{folder}: generations.csv has no rows"
        if "prompt_number" in rows[0]:
            numbers = [int(row["prompt_number"]) for row in rows]
            assert numbers == sorted(set(numbers)), f"{folder}: generations.csv is not in the order of the prompts"
        # the scripts read this file through pandas: it must give them the same bit strings
        from scripts.utils.loading import load_experiment
        table = load_experiment(folder)["generations"]
        for column in ("codeword", "decoded_codeword"):
            assert [str(value) for value in table[column]] == [row[column] for row in rows], (
                f"{folder}: the scripts' loader changes the column {column}")
        config = _fixture(os.path.join(folder, "config.json"))
        matched = sum(row.get("successful_watermark") == "True" for row in rows)
        print(f"  {folder}: {len(rows)} texts, {matched} matched, distance {config['watermark']['distance']}")
        # a text that ended before u tokens is left out of the file, so fewer rows than prompts is normal
        assert files_only or matched == len(rows), (
            f"{folder}: the payload of {len(rows) - matched} text(s) was not found again")


def paper_codebook():
    row = _fixture(PAPER_ROW)
    packed = _generator("linear")(n=row["n"], u=row["u"], secret_key=row["secret_key"]).generate(workers=1)
    got = _codebook_hash(packed)
    assert got == row["codebook_sha256"], f"the paper's codebook is not rebuilt: hash {got}, stored {row['codebook_sha256']}"
    codeword = "".join(map(str, np.unpackbits(packed[row["watermark"]], bitorder="big")[:row["u"]].tolist()))
    assert codeword == row["codeword"], "the codeword of the stored row's payload differs"
    print(f"  n={row['n']}, u={row['u']}: {packed.shape[0]} codewords, hash as stored with the paper's run")


def paper_texts(run_dir, count="50"):
    import csv
    from src.llm_watermark import LLMWatermarkDecoder
    csv.field_size_limit(10 ** 9)
    config = _fixture(os.path.join(run_dir, "config.json"))
    mark = config["watermark"]
    # the two branches store the device in different places
    device = config.get("experiment", {}).get("device") or config.get("model", {}).get("device") or "cuda"
    assert device == "cpu" or torch.cuda.is_available(), f"the run was made on {device}; this check needs a card"
    decoder = LLMWatermarkDecoder(model_name=config["model"]["name"], secret_key=mark["secret_key"], n=mark["n"],
                                  u=mark["u"], green_list_fraction=mark["green_fraction"], device=device)
    with open(os.path.join(run_dir, "generations.csv"), newline="", encoding="utf-8") as f:
        rows = [row for _, row in zip(range(int(count)), csv.DictReader(f))]
    same_ids = same_bits = 0
    for row in rows:
        bits, _, ids = decoder.decode(row["generated_text"])
        same_ids += ids == json.loads(row["decoded_token_ids"])
        same_bits += "".join(map(str, bits)) == row["decoded_codeword"]
    print(f"  {run_dir}")
    print(f"  {config['model']['name']}: vocabulary of {decoder.vocab_size} tokens; of {len(rows)} texts, "
          f"{same_ids} give the stored token ids and {same_bits} the stored bits")
    assert same_ids == same_bits == len(rows), "a stored text is tokenized or read differently here"


def datasets():
    from datasets import load_dataset
    from src import paths
    from src.utils import load_hf_token
    kwargs = {"cache_dir": paths.DATASETS_CACHE_DIR}
    if load_hf_token():
        kwargs["token"] = load_hf_token()
    failed = []
    # HC3 is reported but does not count. It is stored with a loading script:
    # datasets 3.6.0 refuses to run it unless told to trust it, which main.py does not
    # do, and datasets 4 and later do not run such scripts at all. So main.py cannot
    # load HC3 by name in the reference environment or here. Its data stay reachable
    # as a plain file (all.jsonl in the dataset's repository).
    for name, subset, must_load in (("jaroslawjanas/open-generation-data", "default", True),
                                    ("ChristophSchuhmann/essays-with-instructions", "default", True),
                                    ("jaroslawjanas/sar-prompts", None, True),
                                    ("Hello-SimpleAI/HC3", "all", False)):
        try:
            data = load_dataset(name, subset, **kwargs) if subset else load_dataset(name, **kwargs)
            print(f"  {name}: " + "; ".join(f"{split} {len(part)} rows, columns {part.column_names}"
                                            for split, part in data.items()))
        except Exception as error:  # noqa: BLE001 - report every dataset, then fail
            if must_load:
                failed.append(name)
            first_line = str(error).strip().splitlines()[0][:300] if str(error).strip() else ""
            print(f"  {name}: {'FAILED' if must_load else 'does not load (known)'}: {type(error).__name__}: {first_line}")
    assert not failed, f"these datasets do not load: {failed}"


def record(*flags):
    if os.path.exists(REFERENCE) and "--overwrite" not in flags:
        sys.exit(f"{REFERENCE} exists. It is the reference every environment is compared with; "
                 f"to replace it on purpose: record --overwrite")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    distances = _search_distances(device)
    for size, result in distances.items():
        assert result["faiss"] == result["plain_hamming"], f"{size}: Faiss and a plain Hamming search disagree"
        assert result["numba"] == result["plain_levenshtein"], f"{size}: Numba and rapidfuzz disagree"
        if device == "cuda":
            assert result["triton"] == result["numba"] == result["triton_batch"], f"{size}: Triton and Numba disagree"
    data = {
        "about": "Reference values for docker/check_env.py. Written by its record command; see that file.",
        "recorded_with": _versions(),
        "codebook_sha256": _codebook_hashes(),
        "prompt_order_seed42": _prompt_order(),
        "search": {size: {"hamming": result["plain_hamming"], "levenshtein": result["plain_levenshtein"]}
                   for size, result in distances.items()},
    }
    os.makedirs(FIXTURES, exist_ok=True)
    _write_json(REFERENCE, data)
    print(f"wrote {REFERENCE} (search backends compared on {device})")


if __name__ == "__main__":
    checks = {"card": card, "packages": packages, "reference": reference, "paper-row": paper_row, "search": search,
              "order": order, "outputs": outputs, "paper-codebook": paper_codebook, "paper-texts": paper_texts,
              "datasets": datasets, "record": record}
    if len(sys.argv) < 2 or sys.argv[1] not in checks:
        sys.exit(__doc__)
    checks[sys.argv[1]](*sys.argv[2:])
