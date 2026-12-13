def resolve_device(setting: str) -> str:
    """'auto' uses CUDA when PyTorch can see a GPU, otherwise the CPU. GPU is optional."""
    import torch

    if setting == "cpu":
        return "cpu"
    available = torch.cuda.is_available()
    if setting == "cuda" and not available:
        raise RuntimeError("ML_DEVICE=cuda but no CUDA GPU is available. Use auto or cpu.")
    return "cuda" if available else "cpu"
