"""Quick test to verify the full training pipeline works."""

import torch
import time
import sys

# Force UTF-8 output
sys.stdout.reconfigure(encoding='utf-8', errors='replace')

print("=" * 60)
print("PIPELINE TEST")
print("=" * 60)

# 1. Test data loading
print("\n[1/4] Testing data loader...")
from config import Config
from data_loader_fast import FastStockDataset

config = Config()
config.training.batch_size = 256

# Load just 2024 data for quick test
print("  Loading parquet (2024 data only)...")
start = time.time()

dataset = FastStockDataset(
    parquet_path=str(config.data.parquet_path),
    config=config,
    years=[2024],
    is_training=True,
)

print(f"  Loaded {len(dataset):,} samples in {time.time() - start:.1f}s")

# 2. Test a batch
print("\n[2/4] Testing batch loading...")
from torch.utils.data import DataLoader

loader = DataLoader(dataset, batch_size=256, shuffle=True, num_workers=0)
images, labels = next(iter(loader))

print(f"  Batch shape: {images.shape}")
print(f"  Labels: {labels[:10].tolist()}")
print(f"  Label distribution: DOWN={int((labels==0).sum())}, FLAT={int((labels==1).sum())}, UP={int((labels==2).sum())}")

# 3. Test model forward pass
print("\n[3/4] Testing model forward pass...")
from model_optimized import StockPatternModelOptimized

# Use GPU with most memory
n_gpus = torch.cuda.device_count()
gpu_mems = [torch.cuda.get_device_properties(i).total_memory for i in range(n_gpus)]
device = torch.device(f'cuda:{gpu_mems.index(max(gpu_mems))}')
print(f"  Using: {torch.cuda.get_device_name(device)}")

model = StockPatternModelOptimized(config.model, use_checkpointing=True)
model = model.to(device)

images = images.to(device)
with torch.amp.autocast('cuda', dtype=torch.bfloat16):
    logits, confidence = model(images)

print(f"  Output logits: {logits.shape}")
print(f"  Confidence: {confidence.shape}")
print(f"  Sample predictions: {logits.argmax(dim=1)[:10].tolist()}")
print(f"  Sample confidence: {confidence[:10].squeeze().tolist()}")

# 4. Test backward pass
print("\n[4/4] Testing backward pass...")
criterion = torch.nn.CrossEntropyLoss()
labels = labels.to(device)

with torch.amp.autocast('cuda', dtype=torch.bfloat16):
    loss = criterion(logits, labels)

loss.backward()
print(f"  Loss: {loss.item():.4f}")
print(f"  Gradients computed successfully!")

# Memory check
mem_used = torch.cuda.max_memory_allocated(device) / 1e9
print(f"  GPU memory used: {mem_used:.1f} GB")

print("\n" + "=" * 60)
print("ALL TESTS PASSED!")
print("=" * 60)

# Show estimated training time
print(f"\nDataset size: {len(dataset):,} samples (2024 only)")
print(f"Full dataset estimate: ~40M samples (2017-2024)")
print(f"\nYou're ready to train!")
print(f"  Quick test:  python train_production.py --epochs 3 --batch-size 512")
print(f"  Full train:  python train_production.py --epochs 20 --batch-size 768")
