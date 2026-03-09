"""Quick benchmark to test actual training speeds."""

import torch
import torch.nn as nn
from torch.amp import autocast
import time
import numpy as np

# Setup
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True

print("=" * 60)
print("BENCHMARK TEST")
print("=" * 60)

# Check GPUs
n_gpus = torch.cuda.device_count()
print(f"\nFound {n_gpus} GPUs:")
for i in range(n_gpus):
    props = torch.cuda.get_device_properties(i)
    free_mem = props.total_memory - torch.cuda.memory_reserved(i)
    print(f"  GPU {i}: {props.name} ({props.total_memory / 1e9:.1f} GB total)")

# Use the GPU with more memory
gpu_mems = [torch.cuda.get_device_properties(i).total_memory for i in range(n_gpus)]
best_gpu = gpu_mems.index(max(gpu_mems))
device = torch.device(f'cuda:{best_gpu}')
print(f"\nUsing GPU {best_gpu}: {torch.cuda.get_device_name(best_gpu)}")

# Import model
from model_optimized import StockPatternModelOptimized, count_parameters
from config import ModelConfig

config = ModelConfig()
model = StockPatternModelOptimized(config, use_checkpointing=True)
model = model.to(device)

# Skip compile for now (5060 Ti has some issues with torch.compile)
print("\nSkipping torch.compile (RTX 50-series compatibility)")
print(f"Parameters: {count_parameters(model):,}")

# Test different batch sizes
use_bf16 = torch.cuda.is_bf16_supported()
dtype = torch.bfloat16 if use_bf16 else torch.float16
print(f"Using {'bfloat16' if use_bf16 else 'float16'}")

batch_sizes = [64, 128, 256, 384, 512, 640, 768, 896, 1024]
results = []

print("\n" + "=" * 60)
print("BATCH SIZE BENCHMARK")
print("=" * 60)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
scaler = torch.amp.GradScaler('cuda', enabled=not use_bf16)

for bs in batch_sizes:
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    try:
        model.train()
        optimizer.zero_grad(set_to_none=True)

        # Warmup
        for _ in range(3):
            x = torch.randn(bs, 5, 60, 32, device=device)
            y = torch.randint(0, 3, (bs,), device=device)

            with autocast('cuda', dtype=dtype):
                logits, conf = model(x)
                loss = criterion(logits, y)

            if use_bf16:
                loss.backward()
                optimizer.step()
            else:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            optimizer.zero_grad(set_to_none=True)

        torch.cuda.synchronize(device)

        # Benchmark
        times = []
        for _ in range(10):
            x = torch.randn(bs, 5, 60, 32, device=device)
            y = torch.randint(0, 3, (bs,), device=device)

            start = time.perf_counter()

            with autocast('cuda', dtype=dtype):
                logits, conf = model(x)
                loss = criterion(logits, y)

            if use_bf16:
                loss.backward()
                optimizer.step()
            else:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            optimizer.zero_grad(set_to_none=True)

            torch.cuda.synchronize(device)

            times.append(time.perf_counter() - start)

        avg_time = np.mean(times) * 1000
        samples_per_sec = bs / np.mean(times)
        mem_gb = torch.cuda.max_memory_allocated(device) / 1e9

        results.append({
            'batch_size': bs,
            'time_ms': avg_time,
            'samples_per_sec': samples_per_sec,
            'memory_gb': mem_gb,
        })

        print(f"Batch {bs:4d}: {avg_time:6.1f}ms | {samples_per_sec:6.0f} samples/s | {mem_gb:.1f} GB VRAM [OK]")

    except RuntimeError as e:
        if "out of memory" in str(e):
            print(f"Batch {bs:4d}: OOM [FAIL]")
            torch.cuda.empty_cache()
            break
        raise

# Summary
print("\n" + "=" * 60)
print("SUMMARY")
print("=" * 60)

if results:
    best = max(results, key=lambda x: x['samples_per_sec'])
    print(f"\n** Best throughput: {best['samples_per_sec']:.0f} samples/sec at batch size {best['batch_size']}")
    print(f"  Memory usage: {best['memory_gb']:.1f} GB")

    # Recommend 85% of max batch for safety
    safe_batch = int(best['batch_size'] * 0.85)
    safe_batch = (safe_batch // 64) * 64  # Round to 64
    safe_batch = max(64, safe_batch)

    # Estimate training time
    total_samples = 40_000_000  # 40M samples

    seconds_per_epoch = total_samples / best['samples_per_sec']
    hours_per_epoch = seconds_per_epoch / 3600

    print(f"\nEstimated training time (40M samples):")
    print(f"  Per epoch: {hours_per_epoch:.1f} hours")
    print(f"  10 epochs: {hours_per_epoch * 10:.1f} hours ({hours_per_epoch * 10 / 24:.1f} days)")
    print(f"  20 epochs: {hours_per_epoch * 20:.1f} hours ({hours_per_epoch * 20 / 24:.1f} days)")

    print(f"\nRecommended command:")
    print(f"  python train_production.py --batch-size {safe_batch} --epochs 20")

# Multi-GPU estimate
if n_gpus > 1 and results:
    print(f"\n" + "=" * 60)
    print("MULTI-GPU ESTIMATE (both GPUs)")
    print("=" * 60)
    # Conservative 1.5x speedup with 2 GPUs (different sizes = less scaling)
    multi_gpu_speedup = 1.5
    multi_samples_per_sec = best['samples_per_sec'] * multi_gpu_speedup
    multi_hours_per_epoch = (total_samples / multi_samples_per_sec) / 3600
    print(f"  Estimated throughput: ~{multi_samples_per_sec:.0f} samples/sec")
    print(f"  Per epoch: ~{multi_hours_per_epoch:.1f} hours")
    print(f"  20 epochs: ~{multi_hours_per_epoch * 20:.1f} hours ({multi_hours_per_epoch * 20 / 24:.1f} days)")
    print(f"\nMulti-GPU command:")
    print(f"  python train_production.py --multi-gpu --batch-size {safe_batch} --grad-accum 2 --epochs 20")

print("\n" + "=" * 60)
