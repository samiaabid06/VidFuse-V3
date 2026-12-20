def resolve_device(setting: str) -> str:
    """'auto' uses CUDA when PyTorch can see a GPU, otherwise the CPU. GPU is optional."""
    import torch

    if setting == "cpu":
        return "cpu"
    available = torch.cuda.is_available()
    if setting == "cuda" and not available:
        raise RuntimeError("ML_DEVICE=cuda but no CUDA GPU is available. Use auto or cpu.")
    return "cuda" if available else "cpu"


def free_gpu_memory() -> None:
    """Release cached GPU memory after a model has been dropped, so the next model (CLIP,
    Whisper, the text model) does not have to share a small GPU with the previous one."""
    import gc

    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:  # never let clean-up hide the real result
        pass
