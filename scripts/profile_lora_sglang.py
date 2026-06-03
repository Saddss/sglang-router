#! python
import os

os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import torch
from sglang import Engine

prompts = [
    "What" * 1,
]

lora_path_1 = "/home/ubuntu/llama3_70b_coding_rank32"
lora_path_2 = "/home/ubuntu/llama3_70b_coding_rank32"
max_num_seqs = 5

# Set to False for baseline profiling without LoRA
use_lora = True


def main():
    if use_lora:
        engine = Engine(
            model_path="nm-testing/Llama-3.3-70B-Instruct-FP8-dynamic",
            tp_size=1,
            max_running_requests=max_num_seqs,
            mem_fraction_static=0.95,
            enable_lora=True,
            max_loras_per_batch=1,
            max_loaded_loras=1,
            max_lora_rank=32,
            lora_paths=["lora1=" + lora_path_1, "lora2=" + lora_path_2],
            enable_lora_overlap_loading=True,
        )
    else:
        engine = Engine(
            model_path="nm-testing/Llama-3.3-70B-Instruct-FP8-dynamic",
            tp_size=1,
            max_running_requests=max_num_seqs,
        )

    # Sampling params
    sampling_params = {"temperature": 0.0, "ignore_eos": True, "max_new_tokens": 5}

    # Warmup: pin weights + capture CUDA graphs for both adapters
    # lora1 (pins sliced weights, captures decode graph)
    engine.generate(
        prompt=prompts[:max_num_seqs],
        sampling_params=sampling_params,
        lora_path=["lora1"] * len(prompts[:max_num_seqs]),
    )
    # lora2 (evicts lora1, pins sliced weights, captures decode graph)
    engine.generate(
        prompt=prompts[:max_num_seqs],
        sampling_params=sampling_params,
        lora_path=["lora2"] * len(prompts[:max_num_seqs]),
    )
    # Switch back to lora1 so CUDA graph replay path is also warmed
    engine.generate(
        prompt=prompts[:max_num_seqs],
        sampling_params=sampling_params,
        lora_path=["lora1"] * len(prompts[:max_num_seqs]),
    )
    # One more switch to lora2 so both directions are fully warmed
    engine.generate(
        prompt=prompts[:max_num_seqs],
        sampling_params=sampling_params,
        lora_path=["lora2"] * len(prompts[:max_num_seqs]),
    )

    # Profile: clean overlap — no cudaHostAlloc, no graph capture
    torch.cuda.cudart().cudaProfilerStart()
    if use_lora:
        # lora2 is on GPU → evict lora2, pipelined load of lora1 (already pinned)
        engine.generate(
            prompt=prompts[:max_num_seqs],
            sampling_params=sampling_params,
            lora_path=["lora1"] * len(prompts[:max_num_seqs]),
        )
        # lora1 is on GPU → evict lora1, pipelined load of lora2 (already pinned)
        engine.generate(
            prompt=prompts[:max_num_seqs],
            sampling_params=sampling_params,
            lora_path=["lora2"] * len(prompts[:max_num_seqs]),
        )
    else:
        engine.generate(prompt=prompts[:max_num_seqs], sampling_params=sampling_params)
    torch.cuda.cudart().cudaProfilerStop()

    engine.shutdown()


if __name__ == "__main__":
    main()
