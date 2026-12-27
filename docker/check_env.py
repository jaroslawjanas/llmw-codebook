"""Python side of docker/check.sh: is the environment complete, and does it give the paper's values?

    python docker/check_env.py card              torch sees the cards given to the container and can compute on each
    python docker/check_env.py packages          the packages the code imports are there; prints their versions
    python docker/check_env.py reference         BCH codewords equal the stored ones, and errors are corrected
    python docker/check_env.py paper-row         a text of a paper run is read back to the bits stored with it (needs a card)
    python docker/check_env.py order             the workers' results are handed on in the order of their prompts
    python docker/check_env.py outputs [--files-only] DIR ...
                                                 each folder is a complete run of main.py, and every payload in it
                                                 was recovered (--files-only: not the payloads)
    python docker/check_env.py broken-text DIR MAIN_ARGUMENTS ...
                                                 runs main.py with one text that reads back as fewer than u tokens:
                                                 it is kept, not scored, and the run goes on
    python docker/check_env.py evaluation        the evaluation rules: Wilson intervals, the threshold at most the
                                                 target FPR, the three outcomes (a failed BCH decode is rejected)
    python docker/check_env.py matchrate DIR     the results of scripts/matchrate_at_fpr.py in DIR add up
    python docker/check_env.py attack DIR MATCHRATE_DIR
                                                 the results of scripts/attack_robustness.py in DIR add up, and
                                                 budget 0 gives the outcomes of the match-rate analysis
    python docker/check_env.py auroc DIR         the results of scripts/auroc_bch.py in DIR are complete

Not part of docker/check.sh:

    python docker/check_env.py record            write docker/fixtures/reference.json

`record` belongs to an environment that is known to be right, never to a new one:
the file it writes is what every later environment is compared with. The values in
the repository were recorded in the environment this branch was written for
(torch 2.5.1, transformers 4.51.3, galois 0.4.6), which also reads the paper's
runs back correctly.

Why these checks. A watermark can only be read by an environment that draws the
same green lists and computes the same BCH codewords as the one that wrote it.
The green lists come from torch.randperm and the codewords from galois, so a new
version of either could silently change them. `paper-row` and `reference` would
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

# Payload and codeword lengths whose codewords are stored: (n, u). Between them
# they use a BCH code whole (u = 127), shortened (u = 200), and shortened with
# padding bits added (u = 100).
SHAPES = ((16, 127), (24, 127), (24, 100), (24, 200))
PAYLOADS_PER_SHAPE = 6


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
        out.extend(int.from_bytes(digest[j:j + 8], "big") % below for j in range(0, 32, 8))
        i += 1
    return out[:count]


def _bits(array):
    return "".join(map(str, np.asarray(array, dtype=np.uint8).tolist()))


def _codewords():
    """For every shape: the BCH code the selection picks, and the codewords of a few payloads."""
    from src.bch_codec import BCHCodec
    out = {}
    for n, u in SHAPES:
        codec = BCHCodec(n=n, u=u)
        p = codec.params
        payloads = [0, 1, 2 ** n - 1] + _draws(f"payload-n{n}-u{u}", PAYLOADS_PER_SHAPE - 3, 2 ** n)
        out[f"n{n}_u{u}"] = {
            "code": {"m": p.m, "n0": p.n0, "k": p.k, "t": p.t, "padding": p.padding, "shortening": p.shortening},
            "payloads": payloads,
            "codewords": [_bits(codec.encode_int(payload)) for payload in payloads],
        }
    return out


def _versions():
    from importlib.metadata import PackageNotFoundError, version
    out = {"python": platform.python_version()}
    for name in ("torch", "transformers", "tokenizers", "huggingface_hub", "safetensors", "accelerate", "datasets",
                 "numpy", "scipy", "pandas", "sentencepiece", "protobuf", "faiss-cpu", "numba", "llvmlite", "galois",
                 "rapidfuzz", "matplotlib", "seaborn"):
        try:
            out[name] = version(name)
        except PackageNotFoundError:
            pass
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
    import src.bch_codec, src.bch_params, src.llm_watermark, src.model_formatters, src.paths, src.utils  # noqa: F401
    import scripts.utils.loading, scripts.utils.parallel, scripts.utils.evaluation, scripts.utils.negatives  # noqa: F401
    print("the src and scripts packages import (galois included)")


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


def _decode_is_fast():
    """A decode takes milliseconds, and galois runs in one Numba thread (see src/bch_codec.py).

    With one thread per core, a single decode took 2.9 s on a 16-core machine shared with
    other jobs, against 0.4 ms. The limit here is far above a normal decode on any machine
    and far below that slowdown.
    """
    import time
    import numba
    from src.bch_codec import BCHCodec
    codec = BCHCodec(n=24, u=127)
    word = codec.encode_int(123456)
    codec.decode_int(word)                      # the first call compiles
    times = []
    for _ in range(20):
        start = time.perf_counter()
        codec.decode_int(word)
        times.append(time.perf_counter() - start)
    median = sorted(times)[len(times) // 2]
    assert numba.get_num_threads() == 1, f"galois runs with {numba.get_num_threads()} Numba threads, not with 1"
    assert median < 0.1, f"a BCH decode takes {1000 * median:.0f} ms (a normal one takes about 1 ms)"
    print(f"  a decode takes {1000 * median:.2f} ms, in one Numba thread")


def reference():
    from src.bch_codec import BCHCodec
    stored = _fixture(REFERENCE)["codewords"]
    got = _codewords()
    for shape, want in stored.items():
        assert got[shape]["code"] == want["code"], (
            f"{shape}: another BCH code is selected: {got[shape]['code']}, stored {want['code']}")
        assert got[shape]["codewords"] == want["codewords"], (
            f"{shape}: the codewords differ from the stored ones, so a text watermarked before could not be read here")
        print(f"  {shape}: code {want['code']}, {len(want['codewords'])} codewords as stored")

    # every pattern of up to t wrong bits is corrected: try t of them
    for n, u in SHAPES:
        codec = BCHCodec(n=n, u=u)
        t = codec.params.t
        payload = stored[f"n{n}_u{u}"]["payloads"][-1]
        received = codec.encode_int(payload).copy()
        # only positions the code protects: padding bits carry no information
        protected = u - codec.params.padding
        for position in sorted(set(_draws(f"error-n{n}-u{u}", 4 * t, protected)))[:t]:
            received[position] ^= 1
        recovered, _ = codec.decode_int(received)
        assert recovered == payload, f"n{n}_u{u}: {t} wrong bits were not corrected"
    print("  wrong bits up to each code's limit are corrected")

    # the paper's own text: its payload gives the stored codeword, and the bits read from it decode as stored
    row = _fixture(PAPER_ROW)
    codec = BCHCodec(n=row["n"], u=row["u"])
    assert _bits(codec.encode_int(row["watermark"])) == row["codeword"], "the stored payload gives another codeword"
    recovered, bit_errors = codec.decode_int([int(b) for b in row["decoded_codeword"]])
    assert (recovered, int(bit_errors)) == (row["recovered_watermark"], row["bit_errors"]), (
        f"the stored bits decode to payload {recovered} with {bit_errors} wrong bits; "
        f"stored: {row['recovered_watermark']} with {row['bit_errors']}")
    print(f"  the paper's text: payload {recovered} recovered, {bit_errors} wrong bits corrected, as stored")
    _loader_keeps_bit_strings()
    _decode_is_fast()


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
        print(f"  {folder}: {len(rows)} texts, {matched} recovered, BCH code {config['bch']}")
        # The decoder must read the tokens that were generated, and a text that ended
        # before u tokens must be kept in its own file.
        if config["watermark"].get("ti_check") == "token_ids":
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
            numbers = {int(row["prompt_number"]) for row in rows} | {int(row["prompt_number"]) for row in short}
            assert len(numbers) == len(rows) + len(short), f"{folder}: a prompt is both scored and short"
            print(f"    tokens read back as generated in {len(rows) - changed} of {len(rows)} texts "
                  f"({unresolved} unresolved); {len(short)} short text(s) kept in short_generations.csv")
        # a text that ended before u tokens is left out of the file, so fewer rows than prompts is normal
        assert files_only or matched == len(rows), (
            f"{folder}: the payload of {len(rows) - matched} text(s) was not recovered")


def _fpr(distances, ok, t):
    from scripts.utils.evaluation import accepted
    return accepted(distances, ok, t).sum() / len(distances)


def _threshold_is_largest(distances, ok, target):
    """threshold_at_most gives the largest t whose FPR is <= target: t + 1 is above it."""
    from scripts.utils.evaluation import threshold_at_most
    result = threshold_at_most(distances, ok, target)
    fpr_no_limit = _fpr(distances, ok, None)
    if result.value is None:
        assert fpr_no_limit <= target, (distances, ok, target, result)
    else:
        assert fpr_no_limit > target, (distances, ok, target, result)
        assert _fpr(distances, ok, result.value) <= target, (distances, ok, target, result)
        assert _fpr(distances, ok, result.value + 1) > target, (distances, ok, target, result)
    assert result.accepted == int(round(_fpr(distances, ok, result.value) * len(distances)))
    assert result.total == len(distances)
    return result


def evaluation():
    """The rules of scripts/utils/evaluation.py, and that a failed BCH decode is never accepted."""
    from scripts.utils.evaluation import (calibration_mask, format_rate, outcomes, rate_record,
                                          threshold_at_most, wilson_interval)
    from scripts.utils.negatives import decoded

    # 95% Wilson intervals of known cases
    want = {(195, 200): "195 / 200 = 97.50% [94.28%, 98.93%]",
            (200, 200): "200 / 200 = 100.00% [98.12%, 100.00%]",
            (10, 1000): "10 / 1000 = 1.00% [0.54%, 1.83%]",
            (0, 0): "0 / 0 = n/a"}
    for (k, n), text in want.items():
        assert format_rate(k, n) == text, f"format_rate({k}, {n}) gives {format_rate(k, n)!r}, not {text!r}"
    assert wilson_interval(0, 0) is None and rate_record(0, 0)["wilson95"] is None and rate_record(0, 0)["rate"] is None
    print("  Wilson intervals: " + "; ".join(want.values()))

    # The threshold, on a hand-made set with ties: 10 negatives decode (bit_errors 0..5, four
    # of them at 2), 10 fail (large bit_errors, never accepted)
    distances = np.array([0, 1, 1, 1, 2, 2, 2, 2, 3, 5] + [40] * 10)
    ok = np.array([True] * 10 + [False] * 10)
    for target, expected in ((0.2, 1), (0.25, 1), (0.4, 2), (0.5, None), (0.05, 0), (0.04, -1)):
        result = _threshold_is_largest(distances, ok, target)
        assert result.value == expected, f"target {target}: threshold {result.value}, expected {expected}"
    # a target that is not a whole number of negatives in binary: 0.07 * 100 = 7.000000000000001
    assert threshold_at_most(np.arange(100), np.ones(100, bool), 0.07).value == 6
    assert threshold_at_most(np.arange(100), np.ones(100, bool), 0.29).value == 28
    # random sets with many ties, some reads not acceptable
    rng = np.random.default_rng(0)
    for _ in range(2000):
        size = int(rng.integers(1, 60))
        distances = rng.integers(0, 8, size=size)
        ok = rng.random(size) < rng.random()
        _threshold_is_largest(distances, ok, float(rng.choice([0.01, 0.05, 0.07, 0.1, 0.25, 0.29, 0.5, 0.9])))
    try:
        threshold_at_most(np.array([]), np.array([], bool), 0.01)
        raise AssertionError("a threshold was set without calibration negatives")
    except ValueError:
        pass
    print("  the threshold is the largest whose FPR is at most the target (hand-made ties and 2000 random sets)")

    assert calibration_mask([1, 2, 3, 4, 10, 11]).tolist() == [True, False, True, False, False, True]

    # A failed decode is rejected even when the payload it returns is the right one. Errors
    # in the parity bits only, more than t of them: galois cannot correct the word and
    # returns its first bits as they are, which are the payload.
    from src.bch_codec import BCHCodec
    import galois
    codec = BCHCodec(n=16, u=127)
    t = codec.params.t
    payload, other = 12345, 54321
    clean = codec.encode_int(payload)
    received = clean.copy()
    positions = [codec.params.k + p for p in sorted(set(_draws("parity-errors", 4 * t, 127 - codec.params.k)))[:t + 4]]
    received[positions] ^= 1
    found_failed, errors_failed = codec.decode_int(received)
    _, galois_errors = codec._bch.decode(galois.GF(2)(received), errors=True)
    assert int(galois_errors) == -1, "the test word was corrected; it should be beyond the code's reach"
    assert found_failed == payload and errors_failed > t, (
        f"a failed decode returned payload {found_failed} with {errors_failed} bit errors")
    near = clean.copy()
    near[[3, 50, 90]] ^= 1
    found_near, errors_near = codec.decode_int(near)
    wrong_word = codec.encode_int(other)
    found_wrong, errors_wrong = codec.decode_int(wrong_word)
    true_ids = [payload, payload, payload]
    found_ids = [found_near, found_failed, found_wrong]
    bit_errors = [errors_near, errors_failed, errors_wrong]
    ok = decoded(bit_errors, t)
    assert ok.tolist() == [True, False, True], ok
    for threshold in (None, 40, 3):
        counts = outcomes(true_ids, found_ids, bit_errors, ok, threshold)
        assert (counts["correct"], counts["wrong"], counts["rejected"], counts["decode_failed"]) == (1, 1, 1, 1), counts
        assert counts["correct"] + counts["wrong"] + counts["rejected"] == counts["scored"] == 3
    counts = outcomes(true_ids, found_ids, bit_errors, ok, 2)
    assert (counts["correct"], counts["wrong"], counts["rejected"]) == (0, 1, 2), counts
    print(f"  a word beyond t={t} decodes to its unchanged payload with {errors_failed} bit errors and is "
          f"rejected; outcomes add up to the texts")


def _check_rate(record, text, where):
    from scripts.utils.evaluation import format_rate, wilson_interval
    k, n = record["k"], record["n"]
    assert 0 <= k <= n, (where, record)
    if n:
        assert abs(record["rate"] - k / n) < 1e-12, (where, record)
        low, high = record["wilson95"]
        assert [low, high] == list(wilson_interval(k, n)) and low <= record["rate"] <= high, (where, record)
    else:
        assert record["rate"] is None and record["wilson95"] is None, (where, record)
    if text is not None:
        assert format_rate(k, n) in text, f"{where}: {format_rate(k, n)} is not in results.txt"


def _check_outcome_block(block, scored, text, where):
    parts = [block[name]["k"] for name in ("correct", "wrong", "rejected")]
    assert sum(parts) == block["scored"] == scored, (where, block)
    assert all(block[name]["n"] == scored for name in ("correct", "wrong", "rejected")), (where, block)
    assert block["wrong_among_accepted"]["n"] == parts[0] + parts[1], (where, block)
    assert block["decode_failed"] <= parts[2], (where, block)
    for name in ("correct", "wrong", "rejected", "wrong_among_accepted"):
        _check_rate(block[name], text, f"{where}, {name}")


def matchrate(folder):
    """The results of scripts/matchrate_at_fpr.py add up, and results.txt shows the numbers of results.json."""
    import math
    for name in ("results.txt", "results.json", "table.png", "histogram.png"):
        path = os.path.join(folder, name)
        assert os.path.isfile(path) and os.path.getsize(path) > 0, f"{folder}: {name} is missing or empty"
    doc = _fixture(os.path.join(folder, "results.json"))
    with open(os.path.join(folder, "results.txt"), encoding="utf-8") as f:
        text = f.read()
    target = doc["parameters"]["fpr_target"]
    sources = {"both": {"generated", "random"}}.get(doc["parameters"]["negatives"], {doc["parameters"]["negatives"]})
    assert doc["models"], f"{folder}: no model in results.json"
    for m in doc["models"]:
        where = m["model"]
        assert set(m["thresholds"]) == set(m["negatives"]) == sources, (where, sorted(m["thresholds"]))
        assert m["headline_source"] == ("generated" if "generated" in sources else "random")
        scored = m["texts_scored"]
        assert scored > 0 and (m["distinct_prompts"] is None or m["distinct_prompts"] <= scored), where
        _check_rate(m["bch_decoded"], text, f"{where}, decoded")
        _check_outcome_block(m["without_threshold"], scored, text, f"{where}, without threshold")
        for source, negatives in m["negatives"].items():
            assert negatives["texts"] > 0 and negatives["calibration"] + negatives["test"] == negatives["texts"], negatives
            assert negatives["calibration"] > 0 and negatives["test"] > 0, (where, source, negatives)
        for source, record in m["thresholds"].items():
            cal = record["calibration_fpr"]
            assert cal["n"] == m["negatives"][source]["calibration"], (where, source)
            assert cal["k"] <= math.floor(target * cal["n"] + 1e-9), (where, source, cal)
            if record["threshold"] is None:
                assert cal["k"] == record["calibration_decoded"], (where, source, record)
            _check_rate(cal, text, f"{where}, calibration FPR from {source}")
            for test_source, fpr in record["fpr_test"].items():
                assert fpr["n"] == m["negatives"][test_source]["test"], (where, source, test_source)
                _check_rate(fpr, text, f"{where}, FPR of the {source} threshold on {test_source}")
            _check_outcome_block(record["outcomes"], scored, text, f"{where}, threshold from {source}")
        print(f"  {where}: {scored} texts scored; " + "; ".join(
            f"from {s}: threshold {r['threshold']}, correct {r['outcomes']['correct']['k']}, "
            f"wrong {r['outcomes']['wrong']['k']}, rejected {r['outcomes']['rejected']['k']}, "
            f"FPR {r['fpr_test'][s]['k']}/{r['fpr_test'][s]['n']}" for s, r in m["thresholds"].items()))
    print("  outcomes add up, calibration FPRs are within the target, results.txt shows every rate of results.json")


def attack(folder, matchrate_folder):
    """The results of scripts/attack_robustness.py add up; budget 0 gives the match-rate analysis's outcomes."""
    for name in ("results.txt", "results.json"):
        assert os.path.isfile(os.path.join(folder, name)), f"{folder}: {name} is missing"
    doc = _fixture(os.path.join(folder, "results.json"))
    reference = {m["model"]: m for m in _fixture(os.path.join(matchrate_folder, "results.json"))["models"]}
    for model, r in doc["models"].items():
        assert any(name.endswith("_robustness.png") for name in os.listdir(folder)), f"{folder}: no plot"
        scored = r["texts_scored"]
        for attack_name, budgets in r["attacks"].items():
            for budget, records in budgets.items():
                for source, record in records.items():
                    _check_outcome_block(record["outcomes"], scored, None, f"{model}, {attack_name} {budget}, {source}")
                    if "calibration_fpr" in record:
                        cal = record["calibration_fpr"]
                        assert cal["k"] <= int(doc["parameters"]["fpr_target"] * cal["n"] + 1e-9), (model, record)
            for source, record in budgets["0"].items():
                want = reference[model]["thresholds"][source]
                assert record["threshold"] == want["threshold"], (model, attack_name, source)
                got_counts = [record["outcomes"][k]["k"] for k in ("correct", "wrong", "rejected")]
                want_counts = [want["outcomes"][k]["k"] for k in ("correct", "wrong", "rejected")]
                assert got_counts == want_counts, (
                    f"{model}, {attack_name}: budget 0 gives {got_counts}, the match-rate analysis {want_counts}")
        print(f"  {model}: {scored} texts, {len(r['attacks'])} attacks x {len(r['attacks']['Substitution'])} budgets "
              f"add up; budget 0 equals the match-rate analysis")


def auroc(folder):
    """scripts/auroc_bch.py wrote a curve per source of negatives, from (0, 0) to (1, 1), with its AUROC."""
    import pandas as pd
    for name in ("results.txt", "results.json", "roc_curve.csv", "roc_curve.png"):
        assert os.path.isfile(os.path.join(folder, name)), f"{folder}: {name} is missing"
    doc = _fixture(os.path.join(folder, "results.json"))
    curve = pd.read_csv(os.path.join(folder, "roc_curve.csv"))
    assert list(curve.columns) == ["negatives", "threshold", "fpr", "tpr"], list(curve.columns)
    assert set(curve["negatives"]) == set(doc["sources"]), (set(curve["negatives"]), set(doc["sources"]))
    for source, r in doc["sources"].items():
        part = curve[curve["negatives"] == source]
        fpr, tpr = part["fpr"].to_numpy(), part["tpr"].to_numpy()
        assert (fpr[0], tpr[0]) == (0.0, 0.0) and (fpr[-1], tpr[-1]) == (1.0, 1.0), source
        assert (np.diff(fpr) >= 0).all() and (np.diff(tpr) >= 0).all(), source
        area = float(np.trapezoid(tpr, fpr))
        assert abs(area - r["auroc"]) < 1e-9 and abs(r["auroc"] - r["auroc_mann_whitney"]) < 1e-9, (source, area, r)
        _check_outcome_block(r["operating_point"]["outcomes"], doc["texts_scored"], None, source)
        print(f"  {source} negatives: AUROC {r['auroc']:.4f} (curve of {len(part)} points)")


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
    assert numbers == list(range(1, int(config["dataset"]["n_prompts"]) + 1)), f"{folder}: prompts {numbers}"
    print(f"  prompt {lost[0]['prompt_number']} was read as {len(lost[0]['decoded_codeword'])} of {u} bits: kept, not scored; "
          f"{len(scored)} texts scored")


def record(*flags):
    if os.path.exists(REFERENCE) and "--overwrite" not in flags:
        sys.exit(f"{REFERENCE} exists. It is the reference every environment is compared with; "
                 f"to replace it on purpose: record --overwrite")
    data = {
        "about": "Reference values for docker/check_env.py. Written by its record command; see that file.",
        "recorded_with": _versions(),
        "codewords": _codewords(),
    }
    os.makedirs(FIXTURES, exist_ok=True)
    _write_json(REFERENCE, data)
    print(f"wrote {REFERENCE}")


if __name__ == "__main__":
    checks = {"card": card, "packages": packages, "reference": reference, "paper-row": paper_row,
              "order": order, "outputs": outputs, "evaluation": evaluation, "matchrate": matchrate,
              "attack": attack, "auroc": auroc, "broken-text": broken_text, "record": record}
    if len(sys.argv) < 2 or sys.argv[1] not in checks:
        sys.exit(__doc__)
    checks[sys.argv[1]](*sys.argv[2:])
