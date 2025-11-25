"""
Device utilities for CUDA detection and configuration.
"""

import torch


def get_device() -> str:
    """
    Get the best available device (CUDA if available, else CPU).

    Returns:
        Device string: "cuda" if CUDA is available, "cpu" otherwise.
    """
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def print_device_info() -> None:
    """Print information about available devices."""
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    
    if torch.cuda.is_available():
        print(f"CUDA version: {torch.version.cuda}")
        print(f"GPU device: {torch.cuda.get_device_name(0)}")
        print(f"GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
    else:
        print("Using CPU (CUDA not available)")
