import argparse
import hashlib
import random
import numpy as np
import torch
import pandas as pd
import json
import os
import time
from datetime import datetime
from importlib.metadata import version as package_version
from multiprocessing import Process, Queue
from concurrent.futures import ThreadPoolExecutor, as_completed
import src.paths as paths
import src.provenance as provenance
from src.utils import get_shuffled_essays, get_shuffled_texts, load_local_texts, ResultsInPromptOrder
from src.llm_watermark import LLMWatermarkEncoder, LLMWatermarkDecoder
from src.codebooks import CodebookBase, CodebookHamming, CodebookLevenshtein, CodebookLevenshteinTriton, RNGCodewordGenerator, BCHCodewordGenerator, LinearCodeGenerator
from src.codebooks import CodebookWeightedLevenshtein, CodebookWeightedLevenshteinTriton
from src.codebooks.distances import (DISTANCE_HELP, distance_unit, distance_unit_note, indel_cost_of, is_triton,
                                     is_weighted, parse_distance)
from tqdm import tqdm


def gpu_search(base_codebook, distance, device=None):
    """The GPU search of a -triton distance on one card (the first one when device is None)."""
    if is_weighted(distance):
        return CodebookWeightedLevenshteinTriton(base_codebook, indel_cost_of(distance), device=device)
    return CodebookLevenshteinTriton(base_codebook, device=device)


def gpu_generation_worker(watermarker_config, batch_items, results_queue, prompt_suffix=""):
    """
    Producer: generates text for each prompt and puts results in queue.
    Runs in a separate process to allow GPU work to overlap with CPU search.

    Args:
        watermarker_config: Dict with LLMWatermarkEncoder configuration
        batch_items: List of (prompt_idx, prompt, codeword, watermark_identity) tuples
        results_queue: multiprocessing.Queue to put results into
        prompt_suffix: text the model gets after every prompt; the prompt is saved without it
    """
    # Create watermarker in this process (models can't be pickled across processes)
    watermarker = LLMWatermarkEncoder(**watermarker_config)

    for prompt_idx, prompt, codeword, watermark_identity in batch_items:
        try:
            # The sampler draws from torch's global generator. It is seeded here for each
            # prompt, from the run's seed and the prompt's number, so that a text sampled at
            # a temperature above 0 depends on nothing else: not on which worker process or
            # card writes it, nor on the prompts written before it. Greedy generation
            # (temperature 0) draws nothing and is not affected.
            torch.manual_seed(watermarker_config['seed'] + prompt_idx)
            gen_start = time.time()
            result = watermarker.generate_text(
                prompt=f"{prompt.rstrip()} {prompt_suffix}" if prompt_suffix else prompt,
                bit_code=codeword,
            )
            gen_time = time.time() - gen_start
            full_text, generated_text, generated_ids, formatted_prompt, generation_statistics = result

            # Convert tensor to list for pickling across processes
            generated_ids_list = list(generated_ids) if isinstance(generated_ids, list) else generated_ids.tolist()

            results_queue.put({
                'prompt_idx': prompt_idx,
                'prompt': prompt,
                'codeword': codeword,
                'watermark_identity': watermark_identity,
                'full_text': full_text,
                'generated_text': generated_text,
                'generated_ids': generated_ids_list,
                'generation_statistics': generation_statistics,
                'generation_time': gen_time,
                'success': True,
            })
        except Exception as e:
            results_queue.put({
                'prompt_idx': prompt_idx,
                'prompt': prompt,
                'codeword': codeword,
                'watermark_identity': watermark_identity,
                'error': str(e),
                'success': False,
            })
    
    # Signal completion
    results_queue.put(None)


def main():
    parser = argparse.ArgumentParser(description="LLM Text Watermarking based on Lagrange Interpolation")
    parser.add_argument("--model", type=str, default="facebook/opt-125m", help="Model to use")
    parser.add_argument("--green-fraction", type=float, default=0.5, help="Fraction of tokens in green list")
    parser.add_argument("--bias", type=float, default=6.0, help="Bias to add to green/red tokens")
    parser.add_argument("--n", type=int, default=16, help="Size of the code table")
    parser.add_argument("--u", type=int, default=100, help="Size of the codes")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--secret-key", type=str, default="25111915", help="Secret key used for watermarking and codebook generation (string)")
    parser.add_argument("--codeword-generation", type=str, choices=["rng", "bch", "linear"], default="linear", help="Codeword generation strategy for base codebook: 'rng' (random baseline), 'bch' (BCH-based), or 'linear' (random linear code)")
    parser.add_argument("--distance", type=parse_distance, default="hamming", help=DISTANCE_HELP)
    parser.add_argument("--bch-m", type=int, default=None, help="BCH field degree m (n0=2^m-1). If None, auto-select optimal")
    parser.add_argument("--prompt", type=str, help="Custom prompt (uses random essay from dataset if not provided)")
    parser.add_argument("--dataset", type=str, nargs='+',
                        default=["ChristophSchuhmann/essays-with-instructions", "default", "train", "instructions"],
                        help="Text source for prompts. Either a local file (.json or .txt) or a HuggingFace dataset (4 args: '<name>' '<subset>' '<split>' '<column>'). Default: 'ChristophSchuhmann/essays-with-instructions' 'default' 'train' 'instructions'")
    parser.add_argument("--cache-dir", type=str, default=paths.CACHE_DIR, help="Cache directory for models and datasets")
    parser.add_argument("--output-dir", type=str, default=None, help="Write the results to exactly this folder; result files already in it are replaced (default: a new timestamped folder under output/)")
    parser.add_argument("--no-cuda", action="store_true", help="Disable CUDA even if available")
    parser.add_argument("--context-window", type=int, default=1500, help="Maximum number of tokens to use as context for generation (default: 1500)")
    parser.add_argument("--max-tokens", type=int, default=None, help="Let a text go on after its u tokens, the codeword starting over, up to its first sentence end and at most this many tokens (default: u, a text of exactly u tokens)")
    parser.add_argument("--prompt-suffix", type=str, default="", help="Text the model gets after every prompt, such as a wish for the length. The prompt is saved without it")
    parser.add_argument("--temperature", "--temp", type=float, default=0.0, help="Sampling temperature (default: 0.0 = greedy sampling, higher = more random)")
    parser.add_argument("--top-p", type=float, default=1.0, help="Nucleus sampling probability threshold (default: 1.0 = disabled)")
    parser.add_argument("--hash-window", type=int, default=1, help="Number of previous tokens to hash together (default: 1)") 
    parser.add_argument("--n-prompts", type=str, default="1", help="Number of prompts to process, or 'all' for entire dataset (default: 1)")
    parser.add_argument("--verbose", action="store_true", help="Show detailed output and progress information")
    parser.add_argument("--stats", action="store_true", help="Show statistics summary in console (statistics are always saved to file)")
    parser.add_argument("--bypass-tokenization", action="store_true", help="Bypass retokenization and use raw token IDs from generation for decoding")
    parser.add_argument("--skip-ti-correction", action="store_true", help="Skip tokenization inconsistency correction (enabled by default)")
    parser.add_argument("--workers", type=int, default=4, help="Number of worker processes for codebook generation (default: 4)")
    parser.add_argument("--chunk-rows", type=int, default=None, help="Optional override for generation chunk size in rows. If not set, auto policy is used.")
    # If set, run the entire pipeline in the main process (no separate GPU worker / no IPC).
    # Useful for debugging and environments where multiprocessing is problematic or when you want deterministic,
    # step-by-step execution without producer/consumer overlap.
    parser.add_argument("--synch", action="store_true", help="Run synchronously in a single process (disable GPU worker and queue)")
    parser.add_argument("--num-gpus", type=int, default=0, help="Number of GPUs for parallel generation (0 = all available, default: 0)")
    parser.add_argument("--dedicated-search-gpu", action="store_true",
        help="Reserve last GPU for Triton search (requires --distance levenshtein-triton, >= 2 GPUs)")
    parser.add_argument("--delayed-search", action="store_true",
        help="All GPUs generate first, then all search in parallel (requires --distance levenshtein-triton)")

    args = parser.parse_args()
    if args.max_tokens is None:
        args.max_tokens = args.u
    elif args.max_tokens < args.u:
        parser.error(f"--max-tokens ({args.max_tokens}) must be at least --u ({args.u})")

    # Set global cache
    paths.set_cache_dir(args.cache_dir)
    paths.ensure_directories()

    # Initialize random seeds
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    # Determine device and number of GPUs
    if args.no_cuda:
        device = "cpu"
        num_gpus = 0
        print(f"Device: {device} (CUDA disabled by --no-cuda flag)\n")
    else:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda":
            available_gpus = torch.cuda.device_count()
            if args.num_gpus == 0:
                num_gpus = available_gpus
            else:
                if args.num_gpus > available_gpus:
                    print(f"Warning: --num-gpus {args.num_gpus} exceeds available GPUs ({available_gpus}), using {available_gpus}")
                num_gpus = min(args.num_gpus, available_gpus)
            gpu_names = [torch.cuda.get_device_name(i) for i in range(num_gpus)]
            print(f"Device: {device} ({num_gpus} GPU{'s' if num_gpus > 1 else ''}: {', '.join(gpu_names)})\n")
        else:
            num_gpus = 0
            print(f"Device: {device} (CUDA not available, falling back to CPU)\n")

    # Validate --dedicated-search-gpu and --delayed-search flags
    if args.dedicated_search_gpu and args.delayed_search:
        parser.error("--dedicated-search-gpu and --delayed-search are mutually exclusive")
    if args.dedicated_search_gpu:
        if not is_triton(args.distance):
            parser.error("--dedicated-search-gpu requires a GPU search: --distance levenshtein-triton or wlev-<lambda>-triton")
        if num_gpus < 2:
            parser.error(f"--dedicated-search-gpu requires at least 2 GPUs (found {num_gpus})")
        if args.synch:
            parser.error("--dedicated-search-gpu cannot be used with --synch")
    if args.delayed_search:
        if not is_triton(args.distance):
            parser.error("--delayed-search requires a GPU search: --distance levenshtein-triton or wlev-<lambda>-triton")
        if args.synch:
            parser.error("--delayed-search cannot be used with --synch")

    # Compute generation GPU count and search device
    if args.dedicated_search_gpu:
        generation_gpus = num_gpus - 1
        search_device = f"cuda:{num_gpus - 1}"
        print(f"Dedicated search GPU: {search_device} (generation on {generation_gpus} GPU{'s' if generation_gpus > 1 else ''})")
    else:
        generation_gpus = num_gpus
        search_device = None

    print(f"Using secret key: {args.secret_key}\n")

    # Parse --n-prompts: "all" or integer
    if args.n_prompts.lower() == "all":
        n_prompts = None
    else:
        try:
            n_prompts = int(args.n_prompts)
        except ValueError:
            parser.error(f"--n-prompts must be a positive integer or 'all', got '{args.n_prompts}'")
        if n_prompts < 1:
            parser.error(f"--n-prompts must be a positive integer or 'all', got '{args.n_prompts}'")

    # Resolve prompts
    dataset_info = {}       # what identifies the prompts: "revision" (Hub commit) or "sha256" (a file)
    if args.prompt:
        # Single custom prompt
        prompts = [args.prompt]
        dataset_name = ""
        dataset_subset = ""
        dataset_split = ""
        dataset_column = ""
        if args.verbose:
            print(f"\n--- Using Custom Prompt ---")
            print(args.prompt[:200] + "..." if len(args.prompt) > 200 else args.prompt)
            print("---------------------------\n")
    elif len(args.dataset) == 1:
        path = args.dataset[0]
        ext = os.path.splitext(path)[1].lower()
        if ext in (".json", ".txt"):
            texts = load_local_texts(path)
            dataset_info["sha256"] = provenance.file_sha256(path)
            prompts = get_shuffled_texts(texts, args.seed, n_prompts)
            dataset_name = os.path.splitext(os.path.basename(path))[0]
            dataset_subset = ""
            dataset_split = ""
            dataset_column = ""
            if args.verbose:
                print(f"\n--- Prompt from file: {path} ---")
                print(prompts[0][:200] + "..." if len(prompts[0]) > 200 else prompts[0])
                print(f"{'='*60}\n")
        else:
            parser.error(
                f"'{path}' is not a supported file. Use a .json or .txt file, "
                f"or provide 4 arguments for a HuggingFace dataset."
            )
    elif len(args.dataset) == 4:
        dataset_name, dataset_subset, dataset_split, dataset_column = args.dataset
        prompts = get_shuffled_essays(
            dataset_name=dataset_name,
            dataset_subset=dataset_subset,
            dataset_split=dataset_split,
            dataset_column=dataset_column,
            seed=args.seed,
            n_prompts=n_prompts,
            info=dataset_info,
        )
        if args.verbose:
            print(f"\n--- Prompt from {dataset_name}/{dataset_subset} ({dataset_split} split, {dataset_column} column) ---")
            print(prompts[0][:200] + "..." if len(prompts[0]) > 200 else prompts[0])
            print(f"{'='*60}\n")
    else:
        parser.error(
            "--dataset must be a .json/.txt file (1 arg) or a HuggingFace dataset (4 args: name subset split column)."
        )
    
    total_prompts = len(prompts)
    if args.verbose:
        print(f"Generating {args.u} tokens per prompt with watermarking..." if args.max_tokens == args.u else
              f"Generating {args.u} tokens per prompt with watermarking, then on to a sentence end (at most {args.max_tokens})...")
        if args.prompt:
            print(f"Using prompt: custom")
        elif len(args.dataset) == 1:
            print(f"Using file: {args.dataset[0]}")
        else:
            print(f"Using dataset: {dataset_name}")
        print(f"Processing {total_prompts} prompt(s) with model: {args.model}")

    # Create dynamic output directory and file path
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_name_clean = args.model.replace("/", "_")
    dataset_name_clean = dataset_name.replace("/", "_")
    
    output_subdir = f"{model_name_clean}_{dataset_name_clean}_n{args.n}_u{args.u}_c-{args.codeword_generation}_{args.distance}_{timestamp}"
    output_dir = paths.run_dir(args.output_dir, output_subdir, "output")

    # Save experiment configuration as JSON for downstream tooling
    config = {
        "model": {
            "name": args.model,
            # the Hub commit of the model; filled in below, once the tokenizer is loaded
            "revision": None,
            "context_window": args.context_window,
        },
        "dataset": {
            "name": dataset_name,
            "subset": dataset_subset,
            "split": dataset_split,
            "column": dataset_column,
            # the Hub commit of the dataset, or the checksum of a prompt file
            "revision": dataset_info.get("revision"),
            "sha256": dataset_info.get("sha256"),
        },
        "watermark": {
            "n": args.n,
            "u": args.u,
            "secret_key": args.secret_key,
            "green_fraction": args.green_fraction,
            "bias": args.bias,
            "hash_window": args.hash_window,
            "codeword_generation": args.codeword_generation,
            "distance": args.distance,
            # λ of a weighted Levenshtein search (None otherwise), and what one unit of a stored
            # distance is: 0.5 for weighted Levenshtein (half-steps), 1 for the other distances
            "indel_cost": indel_cost_of(args.distance),
            "distance_unit": distance_unit(args.distance),
            "bch_m": args.bch_m,
            "ti_correction": not args.skip_ti_correction,
            # what the TI correction compares after the round trip through text:
            # "token_ids" since 2026-12; runs without this entry compared the token count only.
            # None when the correction is switched off.
            "ti_check": None if args.skip_ti_correction else "token_ids",
        },
        "generation": {
            "temperature": args.temperature,
            "top_p": args.top_p,
            "n_prompts": total_prompts,
            "seed": args.seed,
            # larger than u: the texts go on to their first sentence end after u tokens
            "max_tokens": args.max_tokens,
            "prompt_suffix": args.prompt_suffix,
        },
        "experiment": {
            "timestamp": timestamp,
            "device": device,
            "num_gpus": num_gpus,
            # the cards' names: a text can differ between card types
            "cards": [torch.cuda.get_device_name(i) for i in range(num_gpus)] if device == "cuda" else [],
            "dedicated_search_gpu": args.dedicated_search_gpu,
            "delayed_search": args.delayed_search,
            # The environment that made the results: the image's names and id when
            # started through docker/run.sh (None otherwise), the two packages the
            # generated text depends on most, and a fingerprint of the code
            # (see src/provenance.py; provenance.json in this folder has the command).
            "image": os.environ.get("LLMWC_IMAGE"),
            "versions": {
                "torch": torch.__version__,
                "transformers": package_version("transformers"),
            },
            "code": provenance.code_fingerprint(),
        },
    }
    stats_file = os.path.join(output_dir, "statistics.csv")
    generations_txt_file = os.path.join(output_dir, "generations.txt")
    try:
        with open(generations_txt_file, 'w', encoding='utf-8') as _f:
            _f.write("")
    except Exception as e:
        print(f"Warning: Failed to initialize generations.txt: {e}")
    
    # Initialize per-generation outputs DataFrame (only full-length generations will be recorded)
    # prompt_number is the number generations.txt gives the prompt: 1 for the first prompt
    generations_columns = ["prompt_number", "prompt_text", "codeword", "watermark", "decoded_codeword", "retrieved_watermark", "successful_watermark", "distance", "runner_up_distance", "generated_token_ids", "decoded_token_ids", "generated_text"]
    if args.max_tokens > args.u:
        generations_columns += ["tokens_generated", "ended"]
    generations_df = pd.DataFrame(columns=generations_columns)

    #----------------------------------------#
    #              Watermarking              #
    #----------------------------------------#

    # Watermarker config (passed to GPU worker process)
    watermarker_config = {
        'model_name': args.model,
        'n': args.n,
        'u': args.u,
        'secret_key': args.secret_key,
        'green_list_fraction': args.green_fraction,
        'bias': args.bias,
        'seed': args.seed,
        'device': device,
        'context_window': args.context_window,
        'temperature': args.temperature,
        'max_tokens': args.max_tokens,
        'top_p': args.top_p,
        'hash_window': args.hash_window,
        'verbose': args.verbose and args.synch,
        'ti_correction': not args.skip_ti_correction
    }

    if args.codeword_generation == "rng":
        generator_cls = RNGCodewordGenerator
        generator_kwargs = {}
    elif args.codeword_generation == "linear":
        generator_cls = LinearCodeGenerator
        generator_kwargs = {}
    else:
        generator_cls = BCHCodewordGenerator
        generator_kwargs = {"m": args.bch_m}

    base_codebook = CodebookBase(
        n=args.n,
        u=args.u,
        secret_key=args.secret_key,
        generator_cls=generator_cls,
        generator_kwargs=generator_kwargs,
        workers=args.workers,
        chunk_rows=args.chunk_rows
    )
    codebook_hash = hashlib.sha256(base_codebook.packed_codes.tobytes()).hexdigest()
    config["watermark"]["codebook_hash"] = codebook_hash
    if args.codeword_generation == "linear":
        # Checked here too, because a codebook loaded from the cache is not generated again:
        # rank n means the 2^n codewords are all different (see LinearCodeGenerator).
        _, matrix_draws = base_codebook.generator.generator_matrix()
        config["watermark"]["linear_code"] = {"generator_matrix_rank": args.n, "draws": matrix_draws}
    with open(os.path.join(output_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

    if args.distance == "hamming":
        codebook = CodebookHamming(base_codebook)
    elif is_triton(args.distance):
        if args.delayed_search:
            codebook = None  # Created after generation to save GPU memory
        else:
            codebook = gpu_search(base_codebook, args.distance, search_device if args.dedicated_search_gpu else None)
    elif is_weighted(args.distance):
        codebook = CodebookWeightedLevenshtein(base_codebook, indel_cost_of(args.distance))
    elif args.distance == "levenshtein":
        codebook = CodebookLevenshtein(base_codebook)
    else:
        raise ValueError(f"no search for the distance {args.distance!r}")

    # Create decoder once (shared across all prompts)
    decoder = LLMWatermarkDecoder(
        model_name=args.model,
        secret_key=args.secret_key,
        n=args.n,
        u=args.u,
        green_list_fraction=args.green_fraction,
        seed=args.seed,
        device=device,
        verbose=args.verbose and args.synch  # Disable verbose for decoder in consumer loop
    )
    config["model"]["revision"] = provenance.model_revision(decoder.tokenizer, args.model, paths.MODELS_CACHE_DIR)
    with open(os.path.join(output_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

    # Statistics accumulators
    successful_watermark_recoveries = 0
    successful_search_distances     = []    # For matches (Hamming or Levenshtein)
    nearest_ties                    = 0     # Searches where two IDs were equally near
    full_generation_prompts         = 0     # Count prompts with full codeword-length generation
    properly_encoded_tokens         = 0     # Across full-length generations only
    total_tokens_generated          = 0     # Across full-length generations only
    total_ti_corrections            = 0     # TI correction resamples across all generations
    total_ti_unresolved             = 0     # Texts in which the TI correction found no token that round-trips
    texts_read_back_differently     = 0     # Texts whose tokens, read back from the text, are not the generated ones
    endings                         = {}    # With --max-tokens: how many texts ended at a sentence, by the model, at the limit
    short_generations               = []    # Texts with fewer than u tokens or bits read: saved, not scored
    read_back_short                 = 0     # Those of them that have u tokens but read back as fewer
    codebook_search_times           = []
    queue_wait_times                = []    # Time spent waiting for GPU queue
    generation_times                = []    # Per-prompt generation time (from GPU worker)

    #----------------------------------------#
    #     Prepare Batch Items (Producer)     #
    #----------------------------------------#
    
    # Pre-collect all (prompt_idx, prompt, codeword, watermark_identity) tuples
    row_source = codebook if codebook is not None else base_codebook
    batch_items = []
    for prompt_idx, prompt in enumerate(prompts):
        codeword, watermark_identity = row_source.get_random_row(args.seed + prompt_idx)
        batch_items.append((prompt_idx, prompt, codeword, watermark_identity))
    
    if args.verbose:
        print(f"\nPrepared {len(batch_items)} prompts for generation queue")

    #----------------------------------------#
    #   Start Generation Workers             #
    #----------------------------------------#

    results_queue = Queue()
    gpu_processes = []
    num_active_workers = 0

    if args.synch:
        if args.verbose:
            print("Running generation worker synchronously (--synch)")
        gpu_generation_worker(
            watermarker_config=watermarker_config,
            batch_items=batch_items,
            results_queue=results_queue,
            prompt_suffix=args.prompt_suffix,
        )
        num_active_workers = 1  # synch mode sends one sentinel
    elif num_gpus <= 1:
        # Single GPU worker (original behavior)
        p = Process(
            target=gpu_generation_worker,
            args=(watermarker_config, batch_items, results_queue, args.prompt_suffix),
            daemon=True,
        )
        p.start()
        gpu_processes.append(p)
        num_active_workers = 1
        if args.verbose:
            print("GPU generation worker process started")
    else:
        # Multi-GPU: round-robin distribute prompts across generation workers
        for gpu_id in range(generation_gpus):
            worker_items = [item for i, item in enumerate(batch_items) if i % generation_gpus == gpu_id]
            if not worker_items:
                continue
            worker_config = {**watermarker_config, 'device': f'cuda:{gpu_id}'}
            p = Process(
                target=gpu_generation_worker,
                args=(worker_config, worker_items, results_queue, args.prompt_suffix),
                daemon=True,
            )
            p.start()
            gpu_processes.append(p)
            num_active_workers += 1
        if args.verbose:
            print(f"Started {num_active_workers} GPU generation workers across {generation_gpus} GPUs")

    #----------------------------------------#
    #    Consumer Loop (Main Thread)         #
    #----------------------------------------#
    
    # Progress bar for processing (search + stats)
    processing_progress = tqdm(
        total=total_prompts, 
        desc="Processing", 
        unit="prompt", 
        disable=args.verbose
    )
    
    processed_count = 0
    pending_searches = []  # For --delayed-search: collect decoded queries for batch search

    # The workers' results are taken in the order of their prompts, not of their
    # arrival, so that every file of a run is written in the same order whatever the
    # number of cards (see ResultsInPromptOrder).
    ordered_results = ResultsInPromptOrder(results_queue.get, num_active_workers)
    for item, wait_time in ordered_results:
        queue_wait_times.append(wait_time)

        # Handle generation errors
        if not item['success']:
            print(f"Generation failed for prompt {item['prompt_idx'] + 1}: {item.get('error', 'Unknown error')}")
            processing_progress.update(1)
            processed_count += 1
            continue
        
        prompt_idx = item['prompt_idx']
        prompt = item['prompt']
        codeword = item['codeword']
        watermark_identity = item['watermark_identity']
        generated_ids = item['generated_ids']
        generated_text = item['generated_text']
        generation_statistics = item['generation_statistics']
        gen_time = item.get('generation_time', 0.0)
        generation_times.append(gen_time)
        
        # Verbose output for this prompt
        if args.verbose:
            print(f"\n{'='*60}")
            print(f"\tProcessing Prompt {prompt_idx + 1}/{total_prompts}")
            print(f"{'='*60}")
            print(f"Prompt:\n{prompt[:100] + '...' if len(prompt) > 100 else prompt}\n\n")
            print(f"Generated text:\n{generated_text[:100]+ '...' if len(generated_text) > 100 else generated_text}")
            print(f"{'_'*14}\n")


        # Decode watermark bits from the generated text
        decoded_codeword, decoded_tokens_length, decoded_token_ids = decoder.decode(
            generated_ids if args.bypass_tokenization else generated_text)

        # Skip watermark recovery if fewer than u bits can be used: the text ended before u tokens,
        # or it has u tokens but reads back as fewer. The second happens when the TI correction gave
        # up, for example at a row of broken characters, which come back as other, fewer tokens.
        # The text and what the decoder reads from it are kept in short_generations.csv,
        # so that a later analysis can decide what a text of this kind counts as.
        if len(generated_ids) < args.u or len(decoded_codeword) < args.u:
            read_back_short += int(len(generated_ids) >= args.u)
            if args.verbose:
                print(f"Skipping watermark recovery for prompt {prompt_idx + 1}: generated {len(generated_ids)} tokens, "
                      f"read {len(decoded_codeword)} bits, codeword length {args.u}")
            short_generations.append({
                "prompt_number": prompt_idx + 1,
                "prompt_text": prompt,
                "codeword": ''.join(map(str, codeword)),
                "watermark": int(watermark_identity),
                "tokens_generated": len(generated_ids),
                "decoded_codeword": ''.join(map(str, decoded_codeword)),
                "generated_token_ids": generated_ids,
                "decoded_token_ids": decoded_token_ids,
                "generated_text": generated_text,
            })
            processing_progress.update(1)
            processed_count += 1
            continue
        
        # Count prompts with full generation
        full_generation_prompts += 1
        # Only for texts that may go on after u tokens: their length, and why they ended there
        ending = ({} if args.max_tokens == args.u else
                  {"tokens_generated": len(generated_ids), "ended": generation_statistics["ended"]})
        if ending:
            endings[ending["ended"]] = endings.get(ending["ended"], 0) + 1
        
        if list(decoded_token_ids) != list(generated_ids):
            texts_read_back_differently += 1
        
        # Accumulate properly encoded token stats for full-length generations
        properly_encoded_tokens += generation_statistics.get("properly_encoded_tokens", 0)
        total_tokens_generated += generation_statistics.get("total_tokens_generated", 0)
        total_ti_corrections += generation_statistics.get("ti_correction_count", 0)
        total_ti_unresolved += generation_statistics.get("ti_unresolved", 0)
        
        # Append to generations.txt for full-length generations
        try:
            with open(generations_txt_file, 'a', encoding='utf-8') as gf:
                gf.write(f"-- Prompt {prompt_idx + 1}: --\n")
                gf.write(f"{prompt}\n\n")
                gf.write("-- Generated: --\n")
                gf.write(f"{generated_text}\n")
                gf.write(f"{'_'*14}\n")
        except Exception as e:
            print(f"Warning: Failed to write generations.txt: {e}")
        
        if args.delayed_search:
            if args.verbose:
                print(f"\tGeneration time: {gen_time * 1000:.2f} ms")
                print(f"\tQueue wait: {wait_time * 1000:.2f} ms\n")

            # Collect data for batch search after generation completes
            pending_searches.append({
                'prompt_idx': prompt_idx,
                'prompt_text': prompt,
                'codeword': codeword,
                'watermark_identity': watermark_identity,
                'decoded_codeword': decoded_codeword,
                'generated_ids': generated_ids,
                'decoded_token_ids': decoded_token_ids,
                'generated_text': generated_text,
                'ending': ending,
            })
        else:
            # Real-time search (default or --dedicated-search-gpu)
            search_start = time.time()
            # the runner-up distance shows a tie: two IDs equally near, which the evaluation rejects
            best_codeword_match, retrieved_watermark, search_distance, runner_up_distance = (
                codebook.find_closest_match_with_runner_up(decoded_codeword))
            search_time = time.time() - search_start
            nearest_ties += int(runner_up_distance == search_distance)
            codebook_search_times.append(search_time)

            if args.verbose:
                print(f"\tGeneration time: {gen_time * 1000:.2f} ms")
                print(f"\tQueue wait: {wait_time * 1000:.2f} ms")
                print(f"\tSearch time: {search_time * 1000:.2f} ms\n")

            # Convert to string for easier output
            codeword_str = ''.join(map(str, codeword))
            decoded_codeword_str = ''.join(map(str, decoded_codeword))

            # Check if watermarking was successful
            successful_watermark_flag = bool(retrieved_watermark == watermark_identity)
            if successful_watermark_flag:
                successful_watermark_recoveries += 1
                successful_search_distances.append(search_distance)

            # Record in DataFrame
            generations_df.loc[len(generations_df)] = {
                "prompt_number": prompt_idx + 1,
                "prompt_text": prompt,
                "codeword": codeword_str,
                "watermark": int(watermark_identity),
                "decoded_codeword": decoded_codeword_str,
                "retrieved_watermark": retrieved_watermark,
                "successful_watermark": successful_watermark_flag,
                "distance": search_distance,
                "runner_up_distance": runner_up_distance,
                "generated_token_ids": generated_ids,
                "decoded_token_ids": decoded_token_ids,
                "generated_text": generated_text,
                **ending,
            }

        processing_progress.update(1)
        processed_count += 1
    
    processing_progress.close()
    if num_active_workers > 1:
        print(f"Results that arrived ahead of their turn and were put back in prompt order: "
              f"{ordered_results.arrived_early} of {processed_count}")

    for p in gpu_processes:
        p.join()

    #----------------------------------------#
    #    Delayed Batch Search Phase          #
    #----------------------------------------#

    if args.delayed_search and pending_searches:
        print(f"\nGeneration complete. Starting delayed batch search across {num_gpus} GPUs...")

        # Workers are joined; GPU memory is freed. Create Triton codebook per GPU.
        search_codebooks = []
        for gpu_id in range(num_gpus):
            cb = gpu_search(base_codebook, args.distance, f'cuda:{gpu_id}')
            search_codebooks.append(cb)

        # Distribute queries round-robin across GPUs
        per_gpu_queries = [[] for _ in range(num_gpus)]
        per_gpu_indices = [[] for _ in range(num_gpus)]
        for i, ps in enumerate(pending_searches):
            gpu_id = i % num_gpus
            per_gpu_queries[gpu_id].append(np.asarray(ps['decoded_codeword'], dtype=np.uint8))
            per_gpu_indices[gpu_id].append(i)

        def search_on_gpu(gpu_id):
            """Run batch search on a single GPU. Returns list of (orig_idx, watermark, distance, runner-up distance)."""
            queries = per_gpu_queries[gpu_id]
            indices = per_gpu_indices[gpu_id]
            if not queries:
                return []
            cb = search_codebooks[gpu_id]
            _, watermark_ids, distances = cb.find_closest_match_batch(queries, top_k=2)
            return [(indices[j], int(watermark_ids[j, 0]), int(distances[j, 0]), int(distances[j, 1]))
                    for j in range(len(indices))]

        # Run search in parallel (Triton releases GIL during kernel execution)
        search_start = time.time()
        all_search_results = {}

        with ThreadPoolExecutor(max_workers=num_gpus) as executor:
            futures = {executor.submit(search_on_gpu, gpu_id): gpu_id for gpu_id in range(num_gpus)}
            for future in as_completed(futures):
                gpu_id = futures[future]
                try:
                    for orig_idx, wm, dist, runner_up in future.result():
                        all_search_results[orig_idx] = (wm, dist, runner_up)
                except Exception as e:
                    print(f"Error: Triton search failed on cuda:{gpu_id}: {e}")
                    raise

        total_search_time = time.time() - search_start
        avg_search_per_query = total_search_time / len(pending_searches)
        print(f"Delayed batch search completed in {total_search_time:.2f}s "
              f"({len(pending_searches)} queries across {num_gpus} GPUs, "
              f"{avg_search_per_query * 1000:.1f} ms/query)")

        # Populate statistics and DataFrame from search results
        for i, ps in enumerate(pending_searches):
            if i not in all_search_results:
                continue
            retrieved_watermark, search_distance, runner_up_distance = all_search_results[i]
            nearest_ties += int(runner_up_distance == search_distance)
            codebook_search_times.append(avg_search_per_query)

            codeword_str = ''.join(map(str, ps['codeword']))
            decoded_codeword_str = ''.join(map(str, ps['decoded_codeword']))
            watermark_identity = ps['watermark_identity']

            successful_watermark_flag = bool(retrieved_watermark == watermark_identity)
            if successful_watermark_flag:
                successful_watermark_recoveries += 1
                successful_search_distances.append(search_distance)

            generations_df.loc[len(generations_df)] = {
                "prompt_number": ps['prompt_idx'] + 1,
                "prompt_text": ps['prompt_text'],
                "codeword": codeword_str,
                "watermark": int(watermark_identity),
                "decoded_codeword": decoded_codeword_str,
                "retrieved_watermark": retrieved_watermark,
                "successful_watermark": successful_watermark_flag,
                "distance": search_distance,
                "runner_up_distance": runner_up_distance,
                "generated_token_ids": ps['generated_ids'],
                "decoded_token_ids": ps['decoded_token_ids'],
                "generated_text": ps['generated_text'],
                **ps['ending'],
            }

    #----------------------------------------#
    #           Results Summary              #
    #----------------------------------------#

    # Calculate timing averages once
    avg_generation_time = 1000 * float(np.mean(generation_times)) if generation_times else 0.0
    avg_codebook_search_time = 1000 * float(np.mean(codebook_search_times)) if codebook_search_times else 0.0
    avg_queue_wait_time = 1000 * float(np.mean(queue_wait_times)) if queue_wait_times else 0.0
    total_queue_wait_time_seconds = float(np.sum(queue_wait_times)) if queue_wait_times else 0.0

    # Create results file with parameters and statistics
    results_file = os.path.join(output_dir, "results.txt")
    
    with open(results_file, 'w') as f:
        # Write parameter information at the top
        f.write("=" * 60 + "\n")
        f.write("EXPERIMENT PARAMETERS\n")
        f.write("=" * 60 + "\n")
        f.write(f"Model: {args.model}\n")
        if args.prompt:
            f.write(f"Dataset: custom prompt\n")
        elif len(args.dataset) == 1:
            f.write(f"Dataset: file: {args.dataset[0]}\n")
        else:
            f.write(f"Dataset: {dataset_name}/{dataset_subset} ({dataset_split} split, {dataset_column} column)\n")
        f.write(f"n (code table size): {args.n}\n")
        f.write(f"u (code size): {args.u}\n")
        f.write(f"Number of prompts: {total_prompts}\n")
        f.write(f"Seed: {args.seed}\n")
        f.write(f"Secret key: {args.secret_key}\n")
        f.write(f"Green fraction: {args.green_fraction}\n")
        f.write(f"Bias: {args.bias}\n")
        f.write(f"Temperature: {args.temperature}\n")
        if args.max_tokens > args.u:
            f.write(f"Tokens: {args.u}, then on to a sentence end, at most {args.max_tokens}\n")
        if args.prompt_suffix:
            f.write(f"Added to every prompt: {args.prompt_suffix}\n")
        f.write(f"Device: {device}\n")
        if args.dedicated_search_gpu:
            f.write(f"Search mode: dedicated-search-gpu (search on {search_device})\n")
        elif args.delayed_search:
            f.write(f"Search mode: delayed-search ({num_gpus} GPUs)\n")
        f.write(f"Timestamp: {timestamp}\n")
        f.write("\n")
        
        # Write results
        f.write("=" * 60 + "\n")
        f.write("RESULTS\n")
        f.write("=" * 60 + "\n")
        f.write(f"Total prompts processed: {total_prompts}\n")
        f.write(f"Prompts with full generation: {full_generation_prompts}\n")
        f.write(f"Successful watermark recoveries: {successful_watermark_recoveries} out of {full_generation_prompts}\n")
        f.write(f"Searches with two IDs equally near (a tie; the evaluation scripts count it as rejected): "
                f"{nearest_ties} out of {full_generation_prompts}\n")
        
        if full_generation_prompts > 0:
            success_rate = successful_watermark_recoveries / full_generation_prompts * 100
            f.write(f"Success rate: {success_rate:.2f}%\n")
        
        # Properly encoded tokens summary across full-length generations
        if total_tokens_generated > 0:
            pct_proper = properly_encoded_tokens / total_tokens_generated * 100
        else:
            pct_proper = 0.0
        f.write(f"Properly encoded tokens: {properly_encoded_tokens} / {total_tokens_generated} ({pct_proper:.2f}%)\n")
        f.write(f"TI corrections: {total_ti_corrections}\n")
        f.write(f"Texts with a token the TI correction could not resolve: {total_ti_unresolved}\n")
        f.write(f"Texts read back as other tokens than generated: {texts_read_back_differently} out of {full_generation_prompts}\n")
        f.write(f"Texts shorter than u tokens (in short_generations.csv, not scored): {len(short_generations)}\n")
        f.write(f"  of these, generated with u tokens but read back as fewer: {read_back_short}\n")
        if args.max_tokens > args.u:
            f.write(f"Texts that went on after u tokens (at most {args.max_tokens}): {endings.get('sentence', 0)} to a sentence end, "
                    f"{endings.get('model', 0)} until the model ended them, {endings.get('limit', 0)} to the limit without an end\n")

        f.write("\n")
        
        # Write distance statistics
        if successful_search_distances:
            avg_successful = np.mean(successful_search_distances)
            min_successful = np.min(successful_search_distances)
            max_successful = np.max(successful_search_distances)
            f.write(f"Average {args.distance} distance for successful recoveries: {avg_successful:.2f}\n")
            f.write(f"Min {args.distance} distance for successful recoveries: {int(min_successful)}\n")
            f.write(f"Max {args.distance} distance for successful recoveries: {int(max_successful)}\n")
        else:
            f.write(f"No successful recoveries to calculate {args.distance} distance statistics\n")
        if distance_unit_note(args.distance):
            f.write(distance_unit_note(args.distance) + "\n")

        # Timing statistics
        f.write(f"Average generation time: {avg_generation_time:.2f} ms\n")
        f.write(f"Average search time ({args.distance}): {avg_codebook_search_time:.2f} ms\n")
        f.write(f"Average queue wait time: {avg_queue_wait_time:.2f} ms\n")
        f.write(f"Total queue wait time: {total_queue_wait_time_seconds:.2f} s\n")

    print(f"\bResults saved to: {results_file}")
    print(f"Made {successful_watermark_recoveries} successful watermark recoveries out of {full_generation_prompts}")
    
    # Calculate and display average distances
    if successful_search_distances:
        avg_successful = np.mean(successful_search_distances)
        print(f"Average {args.distance} distance for successful recoveries: {avg_successful:.2f}")
    else:
        print(f"No successful recoveries to calculate average {args.distance} distance")
    
    # Display average timings
    print(f"Average generation time: {avg_generation_time:.2f} ms")
    print(f"Average {args.distance} search time: {avg_codebook_search_time:.2f} ms")
    print(f"Average queue wait time: {avg_queue_wait_time:.2f} ms")

    # Save per-generation outputs (CSV) alongside results.txt
    generations_csv = os.path.join(output_dir, "generations.csv")
    try:
        generations_df.to_csv(generations_csv, index=False)
    except Exception as e:
        print(f"Warning: Failed to save CSV: {e}")

    # Texts that ended before u tokens, in the order of the prompts. Written also when
    # there are none, so that an empty file says "none" and a missing one "older run".
    short_columns = ["prompt_number", "prompt_text", "codeword", "watermark", "tokens_generated",
                     "decoded_codeword", "generated_token_ids", "decoded_token_ids", "generated_text"]
    try:
        pd.DataFrame(short_generations, columns=short_columns).to_csv(
            os.path.join(output_dir, "short_generations.csv"), index=False)
    except Exception as e:
        print(f"Warning: Failed to save short_generations.csv: {e}")

if __name__ == "__main__":
    import multiprocessing as mp
    mp.set_start_method("spawn", force=True)
    main()
