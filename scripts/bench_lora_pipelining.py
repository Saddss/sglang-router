#!/usr/bin/env python
"""
Benchmark LoRA pipelining (overlap loading) end-to-end via `sglang.benchmark.serving`.

For each config we launch a real SGLang server, wait for it to become healthy,
run the standard serving benchmark with LoRA adapter switching, then tear the
server down. We compare:

  (1) baseline   -- overlap loading DISABLED (sequential H2D load -> forward)
  (2) pipelined  -- overlap loading ENABLED  (overlap H2D transfer with compute)

The workload uses `--lora-request-distribution distinct` (round-robin across
adapters) plus `--max-loaded-loras 1` to force an adapter evict+reload on every
request -- the worst case that the overlap-loading optimization targets.

Usage:
    # Both configs (comparison) -- default
    python bench_lora_pipelining.py

    # Only one config
    python bench_lora_pipelining.py --no-pipeline
    python bench_lora_pipelining.py --pipeline

    # Tunables
    python bench_lora_pipelining.py --num-prompts 300 --input-len 512 \
        --output-len 8 --max-concurrency 8
"""

import argparse
import json
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.request

# --- Config ---
BASE_MODEL = "nm-testing/Llama-3.3-70B-Instruct-FP8-dynamic"
LORA_PATH = "/home/ubuntu/llama3_70b_coding_rank32"
NUM_ADAPTERS = 2
MAX_LORA_RANK = 32

HOST = "127.0.0.1"
PORT = 30000
SERVER_LAUNCH_TIMEOUT = 1800  # seconds to wait for the model to load + become healthy

# Defaults for the serving benchmark (overridable via CLI)
DEFAULT_NUM_PROMPTS = 200
DEFAULT_INPUT_LEN = 512
DEFAULT_OUTPUT_LEN = 8
DEFAULT_MAX_CONCURRENCY = 8


def lora_name_args() -> list:
    return [f"lora{i + 1}" for i in range(NUM_ADAPTERS)]


def launch_server(enable_pipelining: bool) -> subprocess.Popen:
    """Launch an SGLang server subprocess with LoRA enabled.

    `--max-loaded-loras 1` guarantees an evict+reload of the adapter on every
    request when combined with `distinct` request distribution, so the overlap
    optimization is actually exercised.
    """
    lora_paths = [f"lora{i + 1}={LORA_PATH}" for i in range(NUM_ADAPTERS)]
    cmd = [
        sys.executable,
        "-m",
        "sglang.launch_server",
        "--model-path", BASE_MODEL,
        "--host", HOST,
        "--port", str(PORT),
        "--tp-size", "1",
        "--mem-fraction-static", "0.95",
        "--enable-lora",
        "--max-loras-per-batch", "1",
        "--max-loaded-loras", "1",
        "--max-lora-rank", str(MAX_LORA_RANK),
        "--lora-paths", *lora_paths,
    ]
    if enable_pipelining:
        cmd.append("--enable-lora-overlap-loading")

    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = "0"

    print(f"\n>>> Launching server: {'PIPELINED' if enable_pipelining else 'BASELINE'}")
    print("    " + " ".join(cmd))
    # New session/process group so we can signal the whole tree on teardown.
    return subprocess.Popen(cmd, env=env, start_new_session=True)


def wait_for_healthy(proc: subprocess.Popen, timeout: int) -> None:
    """Poll /health_generate until the server responds or we time out / crash."""
    url = f"http://{HOST}:{PORT}/health_generate"
    deadline = time.perf_counter() + timeout
    while time.perf_counter() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(
                f"Server process exited early with code {proc.returncode} "
                f"before becoming healthy."
            )
        try:
            with urllib.request.urlopen(url, timeout=5) as resp:
                if resp.status == 200:
                    print("    Server is healthy.")
                    return
        except Exception:
            pass
        time.sleep(2)
    raise TimeoutError(f"Server did not become healthy within {timeout}s.")


def shutdown_server(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    print("    Shutting down server...")
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGINT)
    except ProcessLookupError:
        return
    try:
        proc.wait(timeout=60)
    except subprocess.TimeoutExpired:
        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        proc.wait(timeout=30)
    # Wait for the port to be released so the next launch can bind it.
    _wait_for_port_free(timeout=60)


def _wait_for_port_free(timeout: int) -> None:
    deadline = time.perf_counter() + timeout
    while time.perf_counter() < deadline:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex((HOST, PORT)) != 0:
                return
        time.sleep(1)


def run_bench(label: str, args, out_file: str) -> dict:
    """Run `sglang.benchmark.serving` against the live server and parse results."""
    if os.path.exists(out_file):
        os.remove(out_file)

    cmd = [
        sys.executable,
        "-m",
        "sglang.benchmark.serving",
        "--backend", "sglang",
        "--host", HOST,
        "--port", str(PORT),
        "--dataset-name", "random",
        "--random-input-len", str(args.input_len),
        "--random-output-len", str(args.output_len),
        "--random-range-ratio", "1.0",  # exact lengths, no jitter
        "--num-prompts", str(args.num_prompts),
        "--max-concurrency", str(args.max_concurrency),
        "--lora-name", *lora_name_args(),
        "--lora-request-distribution", "distinct",  # round-robin -> reload every req
        "--output-file", out_file,
    ]

    print(f"\n>>> Running benchmark: {label}")
    print("    " + " ".join(cmd))
    subprocess.run(cmd, check=True)

    # bench_serving appends one JSON line per run to the output file.
    with open(out_file) as f:
        lines = [ln for ln in f if ln.strip()]
    if not lines:
        raise RuntimeError(f"No benchmark results written to {out_file}.")
    result = json.loads(lines[-1])

    print(f"\n{'=' * 60}")
    print(f"  {label}")
    print(f"{'=' * 60}")
    print(f"  Prompts:          {args.num_prompts}")
    print(f"  Input/Output:     {args.input_len} / {args.output_len} tokens")
    print(f"  Max concurrency:  {args.max_concurrency}")
    print(f"  Adapters:         distinct (round-robin, reload every request)")
    _print_metric(result, "median_ttft_ms", "Median TTFT (ms)")
    _print_metric(result, "median_itl_ms", "Median ITL  (ms)")
    _print_metric(result, "median_e2e_latency_ms", "Median E2E  (ms)")
    _print_metric(result, "output_throughput", "Output tok/s")
    _print_metric(result, "request_throughput", "Requests/s")
    print(f"{'=' * 60}\n")

    return result


def _print_metric(result: dict, key: str, label: str) -> None:
    if result.get(key) is not None:
        print(f"  {label:<18}{result[key]:.2f}")


def run_config(enable_pipelining: bool, args, out_file: str) -> dict:
    proc = launch_server(enable_pipelining)
    try:
        wait_for_healthy(proc, SERVER_LAUNCH_TIMEOUT)
        label = (
            "PIPELINED (overlap H2D + compute)"
            if enable_pipelining
            else "BASELINE (sequential load -> forward)"
        )
        return run_bench(label, args, out_file)
    finally:
        shutdown_server(proc)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pipeline", action="store_true", help="Run only pipelined")
    parser.add_argument("--no-pipeline", action="store_true", help="Run only baseline")
    parser.add_argument("--num-prompts", type=int, default=DEFAULT_NUM_PROMPTS)
    parser.add_argument("--input-len", type=int, default=DEFAULT_INPUT_LEN)
    parser.add_argument("--output-len", type=int, default=DEFAULT_OUTPUT_LEN)
    parser.add_argument("--max-concurrency", type=int, default=DEFAULT_MAX_CONCURRENCY)
    args = parser.parse_args()

    run_both = not args.pipeline and not args.no_pipeline
    results = {}

    if args.no_pipeline or run_both:
        results["baseline"] = run_config(
            enable_pipelining=False, args=args, out_file="bench_lora_baseline.jsonl"
        )

    if args.pipeline or run_both:
        results["pipelined"] = run_config(
            enable_pipelining=True, args=args, out_file="bench_lora_pipelined.jsonl"
        )

    if run_both and "baseline" in results and "pipelined" in results:
        _print_comparison(results["baseline"], results["pipelined"])


def _print_comparison(baseline: dict, pipelined: dict) -> None:
    print(f"\n{'*' * 60}")
    print(f"  COMPARISON  (baseline vs pipelined)")
    print(f"{'*' * 60}")
    for key, label, higher_is_better in [
        ("median_ttft_ms", "Median TTFT (ms)", False),
        ("median_e2e_latency_ms", "Median E2E  (ms)", False),
        ("output_throughput", "Output tok/s", True),
        ("request_throughput", "Requests/s", True),
    ]:
        b = baseline.get(key)
        p = pipelined.get(key)
        if b is None or p is None:
            continue
        if higher_is_better:
            delta = (p / b - 1) * 100 if b else 0.0
        else:
            delta = (1 - p / b) * 100 if b else 0.0
        arrow = "better" if delta >= 0 else "WORSE"
        print(f"  {label:<18} {b:>10.2f} -> {p:>10.2f}   ({delta:+.1f}% {arrow})")
    print(f"{'*' * 60}\n")


if __name__ == "__main__":
    main()
