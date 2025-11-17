import torch
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"GPU: {torch.cuda.get_device_name(0)}")
print(f"PyTorch CUDA version: {torch.version.cuda}")
print(f"Driver CUDA version: {torch.cuda.get_device_capability(0)}")