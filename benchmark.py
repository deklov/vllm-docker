#!/usr/bin/env python3
"""
vLLM Performance Benchmark
Tests: TTFT, TPOT, E2E latency, token throughput, request throughput
Concurrency levels: 1, 4, 8, 16
"""

import json
import threading
import time
import statistics
import urllib.request
import urllib.error
import sys
from dataclasses import dataclass, field
from typing import List, Optional

BASE_URL = "http://localhost:11434"
MODEL = "Qwen/Qwen2.5-7B-Instruct-AWQ"

PROMPTS = [
    "Explain the concept of quantum entanglement in simple terms.",
    "What are the key differences between Python and JavaScript?",
    "Describe the water cycle and its importance to Earth's ecosystem.",
    "How does the immune system protect the body from disease?",
    "What caused the fall of the Roman Empire?",
    "Explain how a neural network learns from data.",
    "What are the main principles of object-oriented programming?",
    "Describe the process of photosynthesis step by step.",
    "What is the significance of the Turing test in AI?",
    "How does blockchain technology ensure data integrity?",
]


@dataclass
class RequestResult:
    prompt: str
    ttft: Optional[float] = None      # Time to First Token (seconds)
    e2e_latency: Optional[float] = None  # End-to-end latency (seconds)
    input_tokens: int = 0
    output_tokens: int = 0
    error: Optional[str] = None

    @property
    def tpot(self) -> Optional[float]:
        """Time Per Output Token (seconds/token)"""
        if self.e2e_latency is not None and self.ttft is not None and self.output_tokens > 1:
            return (self.e2e_latency - self.ttft) / (self.output_tokens - 1)
        return None

    @property
    def tokens_per_second(self) -> Optional[float]:
        if self.e2e_latency and self.e2e_latency > 0 and self.output_tokens > 0:
            return self.output_tokens / self.e2e_latency
        return None


def stream_request(prompt: str, max_tokens: int = 256) -> RequestResult:
    result = RequestResult(prompt=prompt)
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
    }
    data = json.dumps(payload).encode()
    req = urllib.request.Request(
        f"{BASE_URL}/v1/chat/completions",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    t_start = time.perf_counter()
    first_token = False
    token_count = 0

    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            for line in resp:
                line = line.decode("utf-8").strip()
                if not line.startswith("data:"):
                    continue
                chunk = line[5:].strip()
                if chunk == "[DONE]":
                    break
                try:
                    obj = json.loads(chunk)
                except json.JSONDecodeError:
                    continue
                delta = obj.get("choices", [{}])[0].get("delta", {})
                content = delta.get("content", "")
                if content:
                    if not first_token:
                        result.ttft = time.perf_counter() - t_start
                        first_token = True
                    token_count += 1
                usage = obj.get("usage")
                if usage:
                    result.input_tokens = usage.get("prompt_tokens", 0)
                    result.output_tokens = usage.get("completion_tokens", token_count)

        result.e2e_latency = time.perf_counter() - t_start
        if result.output_tokens == 0:
            result.output_tokens = token_count

    except urllib.error.URLError as e:
        result.error = str(e)
    except Exception as e:
        result.error = str(e)

    return result


def run_concurrent(prompts: List[str], concurrency: int, max_tokens: int = 256) -> List[RequestResult]:
    results = [None] * len(prompts)
    semaphore = threading.Semaphore(concurrency)

    def worker(idx, prompt):
        with semaphore:
            results[idx] = stream_request(prompt, max_tokens)

    threads = [threading.Thread(target=worker, args=(i, p)) for i, p in enumerate(prompts)]
    t_wall_start = time.perf_counter()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    wall_time = time.perf_counter() - t_wall_start

    return results, wall_time


def print_stats(label: str, values: List[float], unit: str = "s", scale: float = 1000):
    if not values:
        print(f"  {label}: no data")
        return
    scaled = [v * scale for v in values]
    print(f"  {label}:")
    print(f"    mean={statistics.mean(scaled):.1f}{unit}  "
          f"p50={statistics.median(scaled):.1f}{unit}  "
          f"p95={sorted(scaled)[int(len(scaled)*0.95)]:.1f}{unit}  "
          f"p99={sorted(scaled)[int(len(scaled)*0.99)]:.1f}{unit}  "
          f"min={min(scaled):.1f}{unit}  max={max(scaled):.1f}{unit}")


def benchmark_concurrency(concurrency: int, n_requests: int = 20, max_tokens: int = 256):
    print(f"\n{'='*60}")
    print(f"Concurrency: {concurrency}  |  Requests: {n_requests}  |  Max tokens: {max_tokens}")
    print('='*60)

    # Use cycling prompts to fill n_requests
    prompts = [PROMPTS[i % len(PROMPTS)] for i in range(n_requests)]

    results, wall_time = run_concurrent(prompts, concurrency, max_tokens)

    ok = [r for r in results if r and r.error is None and r.ttft is not None]
    errors = [r for r in results if r and r.error is not None]

    if errors:
        print(f"  [!] {len(errors)} request(s) failed:")
        for r in errors[:3]:
            print(f"      {r.error}")

    if not ok:
        print("  No successful results.")
        return

    ttfts = [r.ttft for r in ok]
    e2es = [r.e2e_latency for r in ok]
    tpots = [r.tpot for r in ok if r.tpot is not None]
    tps_list = [r.tokens_per_second for r in ok if r.tokens_per_second is not None]

    total_output_tokens = sum(r.output_tokens for r in ok)
    total_input_tokens = sum(r.input_tokens for r in ok)

    print(f"  Successful: {len(ok)}/{n_requests}")
    print(f"  Wall time: {wall_time:.2f}s")
    print(f"  Request throughput: {len(ok)/wall_time:.2f} req/s")
    print(f"  Token throughput (output): {total_output_tokens/wall_time:.1f} tok/s")
    print(f"  Total tokens: {total_input_tokens} input, {total_output_tokens} output")

    print_stats("TTFT (time to first token)", ttfts, "ms", 1000)
    print_stats("E2E Latency", e2es, "ms", 1000)
    if tpots:
        print_stats("TPOT (time per output token)", tpots, "ms", 1000)
    if tps_list:
        print_stats("Tokens/s per request", tps_list, " tok/s", 1)


def warmup():
    print("Warming up (2 requests)...")
    for _ in range(2):
        r = stream_request("Say hello.", max_tokens=32)
        if r.error:
            print(f"  Warmup error: {r.error}")
            return False
    print("  Warmup done.\n")
    return True


def main():
    print("=" * 60)
    print("vLLM Performance Benchmark")
    print(f"Model: {MODEL}")
    print(f"Endpoint: {BASE_URL}")
    print("=" * 60)

    # Verify connectivity
    try:
        urllib.request.urlopen(f"{BASE_URL}/health", timeout=5)
    except Exception as e:
        print(f"ERROR: Cannot reach vLLM at {BASE_URL}: {e}")
        sys.exit(1)

    if not warmup():
        print("Warmup failed, aborting.")
        sys.exit(1)

    # Benchmark suite
    configs = [
        # (concurrency, n_requests, max_tokens, label)
        (1,  10, 256, "Baseline latency (concurrency=1, 256 tok)"),
        (4,  20, 256, "Medium load (concurrency=4, 256 tok)"),
        (8,  32, 256, "High load (concurrency=8, 256 tok)"),
        (16, 48, 256, "Peak load (concurrency=16, 256 tok)"),
        (1,  5, 1024, "Long output latency (concurrency=1, 1024 tok)"),
        (4,  16, 1024, "Long output throughput (concurrency=4, 1024 tok)"),
    ]

    for concurrency, n_req, max_tok, label in configs:
        print(f"\n>>> {label}")
        benchmark_concurrency(concurrency, n_req, max_tok)

    print(f"\n{'='*60}")
    print("Benchmark complete.")


if __name__ == "__main__":
    main()
