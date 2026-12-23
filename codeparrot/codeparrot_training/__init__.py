"""Deterministic CodeParrot training pipeline."""


# Host-side supervision/reporting uses only the standard library. Import the
# tensor/data dependencies lazily while preserving the original public names.
def __getattr__(name):
    import importlib

    modules = {
        "MemmapTokenDataset": "data",
        "next_token_loss": "loss",
        "DeterministicDistributedSampler": "sampler",
    }
    if name not in modules:
        raise AttributeError(name)
    value = getattr(importlib.import_module(f".{modules[name]}", __name__), name)
    globals()[name] = value
    return value


__all__ = [
    "DeterministicDistributedSampler",
    "MemmapTokenDataset",
    "next_token_loss",
]
