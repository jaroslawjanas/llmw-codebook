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
    python docker/check_env.py broken-text DIR MAIN_ARGUMENTS ...
                                                 runs main.py with one text that reads back as fewer than u tokens:
                                                 it is kept, not scored, and the run goes on
    python docker/check_env.py attacks DIR AGAIN [OTHER]
                                                 DIR is a complete output of scripts/attack_robustness.py; AGAIN, its saved
                                                 attacks scored a second time with the same decoder, gives the same answers;
                                                 OTHER, scored with another decoder, holds the same attacked texts and bits

    python docker/check_env.py rules [cpu]       the evaluation rules (Wilson, threshold at most the target, outcomes)
                                                 and the runner-up distance of every search back end
    python docker/check_env.py weighted [cpu]    the weighted Levenshtein decoder: the revision plan's example, lambda = 1
                                                 equal to today's decoder distance for distance, and the banded search
                                                 equal to a full table at u = 127 (Numba, and Triton on the card)
    python docker/check_env.py choose DIR        an output of scripts/choose_indel_cost.py agrees with itself
    python docker/check_env.py unwatermarked LONG SHORT
                                                 two runs without a watermark, with other n and u: the shorter one's
                                                 texts and reads are the start of the longer one's
    python docker/check_env.py matchrate DIR     an output of scripts/matchrate_at_fpr.py agrees with itself
    python docker/check_env.py attack-outcomes DIR
                                                 an output of scripts/attack_robustness.py --negatives agrees with itself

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

# (n, u) of the linear codebooks in the README's commands for the paper's results.
PAPER_SIZES = ((16, 127), (20, 127), (24, 127), (16, 200), (20, 200), (24, 200), (32, 127), (32, 200))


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


def _longer_queries(bits, u):
    """Noisy copies of codebook rows with 1 to 9 bits added, as a text reads after words were inserted.

    The search on the card picks its kernel by the number of 64-bit blocks of the query,
    so a query longer than u can need another kernel than the codebook's own length does
    (69 bits against a 60-bit codebook: two blocks, not one).
    """
    rows = _draws(f"long-row-u{u}", SEARCH_QUERIES, bits.shape[0])
    out = []
    for q, row in enumerate(rows):
        query = bits[row].tolist()
        for position in _draws(f"long-flip-u{u}-q{q}", 2 + q % 5, u):
            query[position] ^= 1
        for position in _draws(f"long-add-u{u}-q{q}", 1 + q % 9, u):
            query.insert(position, (position + q) % 2)
        out.append(np.array(query, dtype=np.uint8))
    return out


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
            longer = _longer_queries(bits, u)

            as_text = ["".join(map(str, row)) for row in bits.tolist()]
            plain_hamming = [int((bits != query).sum(axis=1).min()) for query in same_length]
            plain_edit = [min(Levenshtein.distance("".join(map(str, query.tolist())), row) for row in as_text)
                          for query in edited]
            plain_longer = [min(Levenshtein.distance("".join(map(str, query.tolist())), row) for row in as_text)
                            for query in longer]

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
            # queries longer than the codeword: what --length-policy full searches after an insertion
            result["longer_lengths"] = sorted({len(query) for query in longer})
            result["plain_longer"] = plain_longer
            result["numba_longer"] = [numba.find_closest_match(query)[2] for query in longer]
            _, _, batch = numba.find_closest_match_batch(longer)
            result["numba_longer_batch"] = [int(d) for d in np.asarray(batch).reshape(-1)]
            if device == "cuda":
                from scripts.utils import multi_gpu_triton_batch_search
                triton = CodebookLevenshteinTriton(base, device="cuda")
                result["triton"] = [triton.find_closest_match(query)[2] for query in edited]
                _, _, batch = triton.find_closest_match_batch(edited)
                result["triton_batch"] = [int(d) for d in np.asarray(batch).reshape(-1)]
                result["triton_longer"] = [triton.find_closest_match(query)[2] for query in longer]
                _, _, batch = triton.find_closest_match_batch(longer)
                result["triton_longer_batch"] = [int(d) for d in np.asarray(batch).reshape(-1)]
                # the search over several cards deals the queries out in turn and puts the answers
                # back in order; two searches on this one card run that code with mixed lengths
                second = CodebookLevenshteinTriton(base, device="cuda")
                _, _, batch = multi_gpu_triton_batch_search([triton, second], edited + longer)
                result["triton_two_searches"] = [int(d) for d in np.asarray(batch).reshape(-1)]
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


def _linear_matrices_have_full_rank():
    """The generator matrix of a linear codebook has rank n over GF(2), so its 2^n codewords all differ.

    A codebook that comes from the cache is not generated again, so this does not rely on
    generate(): it draws the matrices of the paper's sizes with the paper's key and checks them.
    """
    from src.codebooks import LinearCodeGenerator
    from src.codebooks.generation import gf2_rank
    # over the real numbers these three rows are independent; over GF(2) the third is the XOR of the others
    assert gf2_rank(np.array([[1, 1, 0], [0, 1, 1], [1, 0, 1]], dtype=np.uint8)) == 2, "gf2_rank is not a GF(2) rank"
    for n, u in PAPER_SIZES:
        matrix, draws = LinearCodeGenerator(n=n, u=u, secret_key=KEY).generator_matrix()
        assert matrix.shape == (n, u) and gf2_rank(matrix) == n, f"n={n}, u={u}: the generator matrix has rank below n"
        assert draws == 1, (f"n={n}, u={u}: the matrix was drawn {draws} times; the paper's codebooks came from "
                            f"the first draw, so this would be another codebook")
    print(f"  generator matrices of {len(PAPER_SIZES)} paper sizes: rank n, each from its first draw")
    # n = u, where most first draws fail: the next draw must be taken, and the codewords must differ
    redrawn = 0
    for key in range(30):
        generator = LinearCodeGenerator(n=8, u=8, secret_key=f"rank-check-{key}")
        matrix, draws = generator.generator_matrix()
        assert gf2_rank(matrix) == 8, f"key rank-check-{key}: a matrix of rank below n was accepted"
        if draws > 1 and not redrawn:
            bits = (((np.arange(256)[:, None] >> np.arange(7, -1, -1)[None, :]) & 1) @ matrix) % 2
            assert len({tuple(row) for row in bits.tolist()}) == 256, "a redrawn matrix gives equal codewords"
        redrawn += draws > 1
    assert redrawn, "no key needed a second draw at n = u, so the redraw was not exercised"
    print(f"  at n = u = 8, {redrawn} of 30 keys needed another draw: every final matrix has rank n")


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
    _linear_matrices_have_full_rank()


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
        assert result["numba_longer"] == result["plain_longer"], (
            f"{size}: Numba and rapidfuzz disagree on queries longer than the codeword")
        assert result["numba_longer_batch"] == result["plain_longer"], (
            f"{size}: Numba's batch search and rapidfuzz disagree on queries longer than the codeword")
        line = f"  {size}: Faiss = plain Hamming, Numba (single and batch) = rapidfuzz"
        if device == "cuda":
            assert result["triton"] == result["numba"], f"{size}: Triton and Numba disagree"
            assert result["triton_batch"] == result["numba"], f"{size}: Triton (batch) and Numba disagree"
            assert result["triton_longer"] == result["plain_longer"], (
                f"{size}: Triton and rapidfuzz disagree on queries longer than the codeword")
            assert result["triton_longer_batch"] == result["plain_longer"], (
                f"{size}: Triton (batch) and rapidfuzz disagree on queries longer than the codeword")
            assert result["triton_two_searches"] == result["plain_levenshtein"] + result["plain_longer"], (
                f"{size}: the search shared between two Triton searches returns other distances, or in another order")
            line += " = Triton"
        lengths = result["longer_lengths"]
        print(line + f" ({len(result['numba'])} queries each; also {len(result['plain_longer'])} queries of "
              f"{lengths[0]} to {lengths[-1]} bits)")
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


def sentences():
    """Where a text that goes on after its u tokens may end (src/llm_watermark.py: ends_sentence)."""
    from src.llm_watermark import ends_sentence
    ends = [("I loved it.", " We"), ("Great!", "\n\n"), ("Would I go back?", " Yes"), ('He said "never again."', " So"),
            ("Best tea ever! \U0001F375", " #tea"), ("Well\u2026", " I"), ("It has 4 stars.", " The"), ("Good.", "\n1")]
    goes_on = [("I gave it 4.", "5 stars"), ("Ask Dr.", " Smith"), ("Great for kids, e.g.", " Lego"), ("1.", " First"),
               ("Good\n2.", " Then"), ("I loved it", " and"), ("Really?", " asked my wife"), ("Wow!", "!"), ("J.", " Smith"),
               ("It costs $4.", "99"), ("", " A"), ("So good, ", " We")]
    for text, following in ends:
        assert ends_sentence(text, following), f"no sentence end seen in {text!r} before {following!r}"
    for text, following in goes_on:
        assert not ends_sentence(text, following), f"a sentence end seen in {text!r} before {following!r}"
    print(f"  {len(ends)} sentence ends found, {len(goes_on)} places where a text goes on")


def longer(folder, device="cuda"):
    """Texts of main.py --max-tokens: at least u tokens, a proper end, and the codeword starting over."""
    import csv
    from src.llm_watermark import LLMWatermarkDecoder, ends_sentence
    with open(os.path.join(folder, "config.json"), encoding="utf-8") as f:
        config = json.load(f)
    mark, limit = config["watermark"], config["generation"]["max_tokens"]
    with open(os.path.join(folder, "generations.csv"), encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert rows, f"{folder}: no text of at least {mark['u']} tokens"
    decoder = LLMWatermarkDecoder(config["model"]["name"], mark["secret_key"], mark["n"], mark["u"],
                                  green_list_fraction=mark["green_fraction"], device=device)
    right = {"first": [0, 0], "again": [0, 0]}
    for row in rows:
        ids, text = json.loads(row["generated_token_ids"]), row["generated_text"]
        assert mark["u"] <= len(ids) == int(row["tokens_generated"]) <= limit
        assert row["ended"] in ("sentence", "model", "limit") and (row["ended"] == "limit") == (len(ids) == limit), row["ended"]
        if row["ended"] == "sentence":
            assert ends_sentence(text, " The"), f"prompt {row['prompt_number']} does not end with a sentence: {text[-60:]!r}"
        if config["generation"]["prompt_suffix"]:
            assert config["generation"]["prompt_suffix"] not in row["prompt_text"], "the prompt was saved with the added sentence"
        for i, bit in enumerate(decoder.decode(ids, truncate=False)[0]):
            part = right["first" if i < mark["u"] else "again"]
            part[0] += str(bit) == row["codeword"][i % mark["u"]]
            part[1] += 1
    share = {k: v[0] / max(v[1], 1) for k, v in right.items()}
    assert right["again"][1] and share["again"] > 0.8 and share["first"] > 0.8, f"bits as in the codeword: {right}"
    ended = {k: sum(r["ended"] == k for r in rows) for k in ("sentence", "model", "limit")}
    print(f"  {len(rows)} texts of {min(int(r['tokens_generated']) for r in rows)} to {max(int(r['tokens_generated']) for r in rows)} tokens, "
          f"ended: {ended}; bits as in the codeword: {share['first']:.1%} in its first round, {share['again']:.1%} after it")


def broken_text(folder, *arguments):
    """Run main.py with one text that reads back as fewer than u tokens: it is kept, not scored, and the run goes on.

    Such texts are rare (one in a set of 2,000 stopped a run: it ended in broken characters), so one is made
    here. The first full text loses its second half between the model and the decoder.
    """
    import csv
    import multiprocessing
    import main
    decode = main.LLMWatermarkDecoder.decode
    broken = []

    def lossy(self, generated, *args, **kwargs):
        result = decode(self, generated, *args, **kwargs)
        if broken or len(result[0]) < self.u:
            return result
        broken.append(generated)
        return decode(self, generated[:len(generated) // 2], *args, **kwargs)

    main.LLMWatermarkDecoder.decode = lossy
    multiprocessing.set_start_method("spawn", force=True)  # as main.py does when it is started itself
    sys.argv = ["main.py", *arguments, "--output-dir", folder]
    main.main()
    assert broken, "no text of the run reached u tokens, so this run tested nothing"

    with open(os.path.join(folder, "config.json"), encoding="utf-8") as f:
        config = json.load(f)
    u = config["watermark"]["u"]
    files = {}
    for name in ("generations.csv", "short_generations.csv"):
        with open(os.path.join(folder, name), encoding="utf-8", newline="") as f:
            files[name] = list(csv.DictReader(f))
    scored, short = files.values()
    assert all(len(row["decoded_codeword"]) == u for row in scored), f"{folder}: a scored text without {u} bits"
    lost = [row for row in short if int(row["tokens_generated"]) >= u > len(row["decoded_codeword"])]
    assert [row["generated_text"] for row in lost] == broken, f"{folder}: the broken text is not in short_generations.csv"
    with open(os.path.join(folder, "results.txt"), encoding="utf-8") as f:
        assert "read back as fewer: 1\n" in f.read(), f"{folder}: results.txt does not count the broken text"
    numbers = sorted(int(row["prompt_number"]) for row in scored + short)
    assert numbers == list(range(1, int(config["generation"]["n_prompts"]) + 1)), f"{folder}: prompts {numbers}"
    print(f"  prompt {lost[0]['prompt_number']} was read as {len(lost[0]['decoded_codeword'])} of {u} bits: kept, not scored; "
          f"{len(scored)} texts scored")


def judge():
    """The judge's answers per pair: a text wins only if it wins in both orders."""
    import pandas as pd
    from scripts.llm_judge import _count_verdicts
    # per call: the position of the watermarked text and the answer
    pairs = {"wins both": ("AB", "AB"), "loses both": ("AB", "BA"), "always position A": ("AB", "AA"), "one tie": ("AB", "AC"),
             "two ties": ("AB", "CC"), "no answer": ("AB", "A-")}
    rows = [{"index": i, "turn": t + 1, "watermarked": wm, "not_watermarked": "B" if wm == "A" else "A", "choice": None if c == "-" else c}
            for i, (places, choices) in enumerate(pairs.values()) for t, (wm, c) in enumerate(zip(places, choices))]
    assert _count_verdicts(pd.DataFrame(rows)) == (1, 1, 3, 5, 1), _count_verdicts(pd.DataFrame(rows))
    once = pd.DataFrame([r for r in rows if r["turn"] == 1])
    assert _count_verdicts(once) == (4, 1, 1, 6, 0), _count_verdicts(once)
    print("  six pairs in both orders: 1 won, 1 lost, 3 ties, 1 without an answer; judged once: 4 won, 1 lost, 1 tie")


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
        # A run of main.py (a re_search.py copy has no token columns): the decoder must read
        # the tokens that were generated, and no prompt may be missing from the files.
        if "generated_token_ids" in rows[0] and config["watermark"].get("ti_check") == "token_ids":
            import ast
            changed = sum(ast.literal_eval(row["generated_token_ids"]) != ast.literal_eval(row["decoded_token_ids"])
                          for row in rows)
            with open(os.path.join(folder, "results.txt"), encoding="utf-8") as f:
                summary = f.read()
            unresolved = int(summary.split("could not resolve:")[1].split()[0])
            assert changed <= unresolved, (
                f"{folder}: {changed} text(s) read back as other tokens than were generated, but only "
                f"{unresolved} were reported as unresolved by the TI correction")
            short_path = os.path.join(folder, "short_generations.csv")
            assert os.path.isfile(short_path), f"{folder}: short_generations.csv is missing"
            with open(short_path, newline="", encoding="utf-8") as f:
                short = list(csv.DictReader(f))
            assert all(min(len(row["decoded_codeword"]), int(row["tokens_generated"])) < config["watermark"]["u"]
                       for row in short), f"{folder}: a row of short_generations.csv is not a short text"
            prompts = config["generation"]["n_prompts"]
            assert len(rows) + len(short) == prompts, (
                f"{folder}: {len(rows)} scored and {len(short)} short texts for {prompts} prompts")
            print(f"    tokens read back as generated in {len(rows) - changed} of {len(rows)} texts "
                  f"({unresolved} unresolved); {len(short)} short text(s) kept in short_generations.csv")
        # a text that ended before u tokens is left out of the file, so fewer rows than prompts is normal
        assert files_only or matched == len(rows), (
            f"{folder}: the payload of {len(rows) - matched} text(s) was not found again")


def attacks(first, again, other=None):
    """An output of scripts/attack_robustness.py is complete, and its saved attacks score the same a second time."""
    import csv
    from rapidfuzz.distance import Levenshtein
    csv.field_size_limit(10 ** 9)

    def table(folder, name):
        path = os.path.join(folder, name)
        assert os.path.isfile(path), f"{path} is missing"
        with open(path, newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))

    config = _fixture(os.path.join(first, "attack_config.json"))
    u = config["watermark"]["u"]
    for name in ("results.txt", "baseline.csv"):
        assert os.path.isfile(os.path.join(first, name)), f"{first}: {name} is missing"
    baseline = {row["sample_index"]: row for row in table(first, "baseline.csv")}
    assert baseline, f"{first}: baseline.csv has no rows"
    for name in config["attack"]["attacks"]:
        rows = table(first, f"detail_{name}.csv")
        live = [row for row in rows if row["skipped"] != "True"]
        assert len(rows) == len(baseline) and live, f"{first}: detail_{name}.csv does not cover the texts"
        for row in live:
            bits, original = row["attacked_bits"], baseline[row["sample_index"]]["original_bits"]
            assert set(bits) <= {"0", "1"} and len(bits) == int(row["read_length"]), (
                f"{first}: {name}, text {row['sample_index']}: the saved bits are not the read")
            assert Levenshtein.distance(original, bits) == int(row["bit_edit_distance"]), (
                f"{first}: {name}, text {row['sample_index']}: the bit edit distance is not the one between the "
                f"saved read and the saved original read")
            assert int(row["query_length"]) == min(int(row["read_length"]), u) + int(row["padded_bits"]) or (
                row["length_policy"].startswith("full")), f"{first}: {name}: a query length does not fit its policy"
        # the same decoder a second time: every answer the same
        second = table(again, f"detail_{name}.csv")
        assert [dict(row) for row in second] == [dict(row) for row in rows], (
            f"{name}: scoring the saved attacks again with the same decoder changed a row")
        line = f"  {name}: {len(live)} attacked texts; scored again with the same decoder: every row equal"
        if other:
            third = table(other, f"detail_{name}.csv")
            for column in ("attacked_text", "attacked_bits", "attacked_token_ids", "token_edit_distance", "bit_edit_distance"):
                assert [row[column] for row in third] == [row[column] for row in rows], (
                    f"{name}: scoring with another decoder changed the column {column}")
            policy = _fixture(os.path.join(other, "attack_config.json"))["scoring"]
            line += f"; with {policy['distance']} and policy {policy['policy_name']}: same texts and bits"
        print(line)
    assert table(again, "baseline.csv") == table(first, "baseline.csv"), "the baseline changed when scored again"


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


def rules(device="cuda"):
    """The evaluation rules: Wilson intervals, the threshold rule, the three outcomes, and the runner-up search."""
    from rapidfuzz.distance import Levenshtein
    from scripts.utils.evaluation import (acceptable, false_positives, format_rate, outcomes, paired_difference,
                                          threshold_at_most, wilson_interval)
    from scripts.utils.search import search_with_runner_up
    from src.codebooks import CodebookBase, CodebookHamming, CodebookLevenshtein

    for (k, n), (low, high) in {(195, 200): (94.28, 98.93), (200, 200): (98.12, 100.0), (10, 1000): (0.54, 1.83)}.items():
        a, b = wilson_interval(k, n)
        assert round(a * 100, 2) == low and round(b * 100, 2) == high, f"Wilson {k}/{n}: {a:.5f}, {b:.5f}"
    assert format_rate(0, 0) == "0 / 0 = n/a"
    print("  Wilson intervals: the known values")

    # the threshold: never above the target, and the largest such (whole numbers, many ties, rejected reads)
    rng = np.random.default_rng(0)
    for _ in range(300):
        n = int(rng.integers(1, 300))
        target = float(rng.choice([0.01, 0.05, 0.5]))
        distances = rng.integers(-1, 12, n)
        unique = acceptable(distances, distances + rng.integers(0, 3, n))
        t = threshold_at_most(distances, unique, target)
        rate = lambda value: false_positives(distances, unique, value)[0] / n
        if t.value is None:
            assert rate(None) <= target
        else:
            assert rate(t.value) <= target < rate(t.value + 1), f"threshold {t.value} is not the largest at or below {target}"
    print("  thresholds: at most the target and the largest such (300 random sets of negatives with ties)")

    true = np.array([1, 1, 1, 1, 1])
    found = np.array([1, 2, 1, 1, 9])
    distances = np.array([3, 2, -1, 4, 50])
    runner_up = np.array([5, 4, -1, 4, 60])
    counts = outcomes(true, found, distances, acceptable(distances, runner_up), 10)
    assert counts == {"scored": 5, "correct": 1, "wrong": 1, "rejected": 3, "ties": 1, "not_searched": 1}, counts
    print("  outcomes: a tie and a read that was not searched are rejections; the three add up")

    # two decoders on the same 84 texts, 19 of them right only with the first
    first, second = np.arange(84) < 77, np.arange(84) < 58
    once = paired_difference(first, second, np.arange(84))
    assert (once["only_a"], once["only_b"], round(once["difference"], 4)) == (19, 0, 0.2262), once
    assert 0.12 < once["interval95"][0] < 0.16 and 0.29 < once["interval95"][1] < 0.34, once
    # every text twice under the same prompt says nothing new, so the interval must not shrink
    twice = paired_difference(np.repeat(first, 2), np.repeat(second, 2), np.repeat(np.arange(84), 2))
    assert twice["interval95"] == once["interval95"] and twice["prompts"] == 84, twice
    assert paired_difference(first, first, np.arange(84))["interval95"] == [0.0, 0.0]
    print("  paired differences: the known case; repeated texts of a prompt do not narrow the interval")

    # the runner-up distance of every back end against a plain computation, ties included
    base = CodebookBase(n=SEARCH_N, u=24, secret_key=KEY, generator_cls=_generator("linear"), generator_kwargs={})
    codes = ["".join(map(str, base.get_codeword_by_index(i))) for i in range(2 ** SEARCH_N)]
    queries = [rng.integers(0, 2, int(rng.integers(18, 33)), dtype=np.uint8) for _ in range(40)]
    fixed = [rng.integers(0, 2, 24, dtype=np.uint8) for _ in range(40)]
    text = lambda q: "".join(map(str, q))

    def plain(qs, levenshtein):
        out = []
        for q in qs:
            d = sorted(Levenshtein.distance(text(q), c) if levenshtein else sum(a != b for a, b in zip(text(q), c))
                       for c in codes)
            out.append((d[0], d[1]))
        return out

    def got(result):
        return list(zip(result[1].tolist(), result[2].tolist()))

    expected_h, expected_l = plain(fixed, False), plain(queries, True)
    backends = [("Faiss", CodebookHamming(base), fixed, expected_h, None),
                ("Numba", CodebookLevenshtein(base), queries, expected_l, None)]
    if device == "cuda":
        from src.codebooks import CodebookLevenshteinTriton
        triton = CodebookLevenshteinTriton(base, device="cuda:0")
        backends.append(("Triton", triton, queries, expected_l, None))
        backends.append(("Triton, two searches", triton, queries, expected_l, [triton, triton]))
    for name, codebook, qs, expected, several in backends:
        assert got(search_with_runner_up(qs, codebook, several)) == expected, f"{name}: runner-up distances are wrong"
        single = [codebook.find_closest_match_with_runner_up(q)[2:] for q in qs]
        assert single == expected, f"{name}: the single search's runner-up distances are wrong"
    ties = sum(a == b for a, b in expected_l)
    print(f"  runner-up distances: {', '.join(b[0] for b in backends)} = a plain computation "
          f"(single and batch; {ties} of {len(queries)} Levenshtein queries tie)")


def _weighted_table(read, codes, ind):
    """A plain weighted Levenshtein table (no band) of one read against every codeword, in half-steps."""
    prev = np.tile(np.arange(codes.shape[1] + 1, dtype=np.int64) * ind, (codes.shape[0], 1))
    for i in range(1, len(read) + 1):
        step = np.minimum(prev[:, :-1] + np.where(codes == read[i - 1], 0, 2), prev[:, 1:] + ind)
        cur = np.empty_like(prev)
        cur[:, 0] = i * ind
        for j in range(1, codes.shape[1] + 1):
            cur[:, j] = np.minimum(step[:, j - 1], cur[:, j - 1] + ind)
        prev = cur
    return prev[:, -1]


def weighted(device="cuda"):
    """The weighted Levenshtein decoder: the plan's example, λ = 1 equal to today's decoder, and the band exact."""
    from rapidfuzz.distance import Levenshtein
    from src.codebooks import CodebookBase, CodebookLevenshtein, CodebookWeightedLevenshtein
    from src.codebooks.weighted_levenshtein import indel_half_steps, weighted_distance_pair

    # 1. The revision plan's example (page 4): the read 010101 against A = 101010 and B = 100001.
    bits = lambda text: np.array([int(c) for c in text], dtype=np.uint8)
    for cost, a, b in ((1, 2, 3), (1.5, 3, 3), (2, 4, 3)):
        got = (weighted_distance_pair(bits("010101"), bits("101010"), cost) / 2,
               weighted_distance_pair(bits("010101"), bits("100001"), cost) / 2)
        assert got == (a, b), f"lambda = {cost}: A costs {got[0]} and B {got[1]}; the plan gives {a} and {b}"
    print("  the plan's example: A costs 2, 3 and 4 at lambda = 1, 1.5 and 2, B costs 3")

    backends = [("Numba", lambda base, cost, band: CodebookWeightedLevenshtein(base, cost, band_at_unit_cost=band))]
    if device == "cuda":
        from src.codebooks import CodebookWeightedLevenshteinTriton
        backends.append(("Triton", lambda base, cost, band: CodebookWeightedLevenshteinTriton(
            base, cost, device="cuda:0", band_at_unit_cost=band)))
    rng = np.random.default_rng(11)

    # 2. λ = 1 through the banded table (not the shortcut to the standard search) is today's
    #    decoder: twice the standard distance, for every codeword, and the same search results.
    base = CodebookBase(n=SEARCH_N, u=24, secret_key=KEY, generator_cls=_generator("linear"), generator_kwargs={})
    codes = ["".join(map(str, base.get_codeword_by_index(i))) for i in range(2 ** SEARCH_N)]
    myers = CodebookLevenshtein(base)
    queries = [rng.integers(0, 2, int(rng.integers(18, 33)), dtype=np.uint8) for _ in range(12)]
    for name, make in backends:
        search = make(base, 1, True)
        for q in queries:
            text = "".join(map(str, q))
            expected = np.array([2 * Levenshtein.distance(text, c) for c in codes])
            assert np.array_equal(search.band_distances(q, bound=10 ** 6), expected), (
                f"{name}: at lambda = 1 a distance differs from twice the standard one")
            _, wm, d, r = search.find_closest_match_with_runner_up(q)
            _, _, d1, r1 = myers.find_closest_match_with_runner_up(q)
            assert (d, r) == (2 * d1, 2 * r1) and expected[wm] == d, f"{name}: at lambda = 1 the search differs from Myers'"
    print(f"  lambda = 1 through the band = twice today's decoder for every codeword, and the same search "
          f"({', '.join(b[0] for b in backends)}; {len(queries)} reads of 18 to 32 bits, n={SEARCH_N}, u=24)")

    # 3. At the paper's length the band is narrow: the search must still equal a full table.
    #    Reads: random ones, and codewords with flipped bits, a shift, or another length.
    base = CodebookBase(n=12, u=127, secret_key=KEY, generator_cls=_generator("linear"), generator_kwargs={})
    codes = np.stack([base.get_codeword_by_index(i).astype(np.uint8) for i in range(2 ** 12)])
    reads = []
    for t in range(8):
        if t % 4 == 0:
            reads.append(rng.integers(0, 2, 127, dtype=np.uint8))
            continue
        c = codes[int(rng.integers(0, len(codes)))].copy()
        c[rng.choice(127, 10, replace=False)] ^= 1
        if t % 4 == 2:
            p = int(rng.integers(0, 40))
            c = np.concatenate([c[:p], c[p + 1:], rng.integers(0, 2, 1, dtype=np.uint8)])
        if t % 4 == 3:
            c = c[:120] if t < 4 else np.concatenate([c, rng.integers(0, 2, 6, dtype=np.uint8)])
        reads.append(c)
    widths = []
    for cost in (1, 1.5, 2, 3):
        tables = [_weighted_table(r, codes, indel_half_steps(cost)) for r in reads]
        for name, make in backends:
            search = make(base, cost, True)
            for r, table in zip(reads, tables):
                ordered = np.sort(table)
                _, wm, d, ru = search.find_closest_match_with_runner_up(r)
                assert (d, ru) == (ordered[0], ordered[1]) and table[wm] == d, (
                    f"{name}, lambda = {cost}, a read of {len(r)} bits: found ({d}, {ru}), the full table "
                    f"({ordered[0]}, {ordered[1]})")
                widths.append(search.last_band[1])
    print(f"  the banded search = a full table at u=127 (n=12; lambda = 1, 1.5, 2, 3; {len(reads)} reads of "
          f"120 to 133 bits); the band had {min(widths)} to {max(widths)} of up to 255 diagonals")


def choose(folder):
    """An output of scripts/choose_indel_cost.py agrees with itself."""
    summary = _fixture(os.path.join(folder, "results.json"))
    decoders, results = summary["decoders"], summary["results"]
    assert summary["chosen"]["decoder"] in decoders, "the chosen decoder is not one of the decoders"
    scores = summary["validation_scores"]
    best = max(scores.values(), key=lambda s: s["mean_correct"])["mean_correct"]
    assert summary["chosen"]["mean_correct"] == best, "the chosen weight does not have the best validation share"
    settings = set()
    for name in decoders:
        for setting, entry in results[name].items():
            settings.add(setting)
            for fold in ("validation", "held_out"):
                for label in ("at_threshold", "no_threshold"):
                    c = entry[fold][label]
                    assert c["correct"]["k"] + c["wrong"]["k"] + c["rejected"]["k"] == c["scored"], (
                        f"{name}, {setting}, {fold}, {label}: the three outcomes do not add up")
            fpr = entry["calibration"]["calibration_fpr"]
            assert fpr["k"] <= summary["fpr_target"] * fpr["n"] + 1e-9, f"{name}, {setting}: calibration FPR above the target"
    import pandas as pd
    texts = pd.read_csv(os.path.join(folder, "texts.csv"))
    assert set(texts["decoder"]) == set(decoders) and set(texts["setting"]) == settings, "texts.csv misses a decoder or a setting"
    print(f"  {len(decoders)} decoders x {len(settings)} settings: the outcomes add up, every calibration FPR is at most "
          f"the target, and the chosen weight ({summary['chosen']['indel_cost']:g}) has the best validation share")


def unwatermarked(long_dir, short_dir):
    """Two runs without a watermark, with other n and u: the shorter one's texts and reads are the start of the longer one's."""
    import csv
    csv.field_size_limit(10 ** 9)

    def texts(folder):
        rows = {}
        for name in ("generations.csv", "short_generations.csv"):
            path = os.path.join(folder, name)
            if os.path.isfile(path):
                with open(path, newline="", encoding="utf-8") as f:
                    for row in csv.DictReader(f):
                        rows[int(row["prompt_number"])] = (json.loads(row["generated_token_ids"]), row["decoded_codeword"])
        return rows

    long_cfg = _fixture(os.path.join(long_dir, "config.json"))
    short_cfg = _fixture(os.path.join(short_dir, "config.json"))
    assert long_cfg["watermark"]["bias"] == 0 and short_cfg["watermark"]["bias"] == 0, "both runs must have bias 0"
    assert long_cfg["watermark"]["n"] != short_cfg["watermark"]["n"], "the two runs must differ in n"
    u = short_cfg["watermark"]["u"]
    assert u < long_cfg["watermark"]["u"], "the second run must be the shorter one"
    longer, shorter = texts(long_dir), texts(short_dir)
    assert shorter and set(shorter) <= set(longer), "the runs do not hold the same prompts"
    for number, (tokens, bits) in shorter.items():
        assert tokens == longer[number][0][: len(tokens)], f"prompt {number}: the texts differ although no watermark was added"
        assert bits == longer[number][1][: len(bits)], f"prompt {number}: the first {len(bits)} bits of the reads differ"
    # what the evaluation scripts take from the longer run for this u equals the shorter run's negatives
    from pathlib import Path
    from scripts.utils.negative_generation import generated_negatives
    from src.codebooks import CodebookBase, CodebookHamming
    base = CodebookBase(n=short_cfg["watermark"]["n"], u=u, secret_key=short_cfg["watermark"]["secret_key"],
                        generator_cls=_generator("linear"), generator_kwargs={})
    columns = ["prompt_number", "recovered_watermark", "distance", "runner_up_distance"]
    cut, _ = generated_negatives([Path(long_dir)], u, CodebookHamming(base))
    own, _ = generated_negatives([Path(short_dir)], u, CodebookHamming(base))
    assert cut[columns].reset_index(drop=True).equals(own[columns].reset_index(drop=True)), (
        "the longer run's negatives, cut to the shorter u, differ from the shorter run's")
    print(f"  {len(shorter)} texts: with no watermark, a run with n={short_cfg['watermark']['n']}, u={u} writes the "
          f"start of the texts of a run with n={long_cfg['watermark']['n']}, u={long_cfg['watermark']['u']}, "
          f"and reads the same first bits; as negatives cut to u={u}, the two runs give the same rows")


def matchrate(folder):
    """An output of scripts/matchrate_at_fpr.py is complete and its numbers agree with each other."""
    result = _fixture(os.path.join(folder, "results.json"))
    for name in ("results.txt", "table.png", "histogram.png"):
        assert os.path.isfile(os.path.join(folder, name)), f"{folder}: {name} is missing"
    target = result["parameters"]["target_fpr"]
    sources = {"both": {"generated", "random"}}.get(result["parameters"]["negatives"], {result["parameters"]["negatives"]})
    assert result["models"], f"{folder}: no model"
    for model, entry in result["models"].items():
        assert set(entry["by_source"]) == sources, f"{model}: negative sources {set(entry['by_source'])}"
        for source, item in entry["by_source"].items():
            o = item["outcomes"]
            assert o["correct"]["k"] + o["wrong"]["k"] + o["rejected"]["k"] == o["scored"] == entry["texts"], (
                f"{model}, {source}: the outcomes do not add up to the scored texts")
            cal = item["calibration_fpr"]
            assert cal["n"] > 0 and cal["k"] <= target * cal["n"] + 1e-9, f"{model}, {source}: calibration FPR above the target"
            assert set(item["test_fpr"]) == sources, f"{model}, {source}: the FPR is not given on every test half"
        print(f"  {model}: {entry['texts']} texts; per source, the outcomes add up and the calibration FPR is at most "
              f"{target:.0%}")


def attack_outcomes(folder):
    """The outcomes of scripts/attack_robustness.py with negatives agree with each other."""
    result = _fixture(os.path.join(folder, "results.json"))
    assert result["negatives"], f"{folder}: made without negatives"
    target = result["target_fpr"]
    for name, item in result["settings"].items():
        o = item["outcomes"]
        assert o["correct"]["k"] + o["wrong"]["k"] + o["rejected"]["k"] == o["scored"], f"{name}: the outcomes do not add up"
        cal = item["calibration_fpr"]
        assert cal["n"] > 0 and cal["k"] <= target * cal["n"] + 1e-9, f"{name}: calibration FPR above the target"
        assert "test_fpr" in item, f"{name}: no FPR on the test half"
    print(f"  {', '.join(result['settings'])}: thresholds from attacked texts without a watermark; outcomes add up")


if __name__ == "__main__":
    checks = {"card": card, "packages": packages, "reference": reference, "paper-row": paper_row, "search": search,
              "order": order, "outputs": outputs, "attacks": attacks, "paper-codebook": paper_codebook,
              "paper-texts": paper_texts, "rules": rules, "unwatermarked": unwatermarked,
              "matchrate": matchrate, "attack-outcomes": attack_outcomes, "weighted": weighted, "choose": choose,
              "datasets": datasets, "record": record,
              "sentences": sentences, "longer": longer, "judge": judge,
              "broken-text": broken_text}
    if len(sys.argv) < 2 or sys.argv[1] not in checks:
        sys.exit(__doc__)
    checks[sys.argv[1]](*sys.argv[2:])
