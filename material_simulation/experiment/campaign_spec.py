"""Frozen design for the 50-epoch, eight-task optimizer campaign."""
DATASETS = {
    "matbench_log_gvrh": {"samples": 10987, "cutoff": 6.0, "max_neighbors": 12, "unit": "log10(GPa)"},
    "matbench_mp_e_form": {"samples": 132752, "cutoff": 10.0, "max_neighbors": 16, "unit": "eV/atom"},
    "matbench_mp_gap": {"samples": 106113, "cutoff": 10.0, "max_neighbors": 16, "unit": "eV"},
    "matbench_log_kvrh": {"samples": 10987, "cutoff": 6.0, "max_neighbors": 12, "unit": "log10(GPa)"},
    "matbench_perovskites": {"samples": 18928, "cutoff": 6.0, "max_neighbors": 12, "unit": "eV/unit cell"},
    "matbench_dielectric": {"samples": 4764, "cutoff": 6.0, "max_neighbors": 12, "unit": "refractive index n"},
    "matbench_phonons": {"samples": 1265, "cutoff": 6.0, "max_neighbors": 12, "unit": "cm^-1"},
    "matbench_jdft2d": {"samples": 636, "cutoff": 6.0, "max_neighbors": 12, "unit": "meV/atom"},
}
OPTIMIZERS = ["adamw", "nadamw", "nag", "sgdm"]
SEEDS = list(range(20260903, 20260913))
BASE = {"lr": 0.01, "batch_size": 128, "momentum": 0.9, "beta1": 0.9,
        "beta2": 0.999, "weight_decay": 1e-5}
SWEEPS = {
    "lr": [1e-4, 3e-4, 1e-3, 3e-3, 0.01, 0.03, 0.1, 0.3],
    "batch_size": [32, 64, 128, 256, 512],
    "momentum_or_beta1": [0.0, 0.5, 0.9, 0.95, 0.98, 0.99],
    "weight_decay": [0.0, 1e-6, 1e-5, 1e-4, 1e-3],
}
COMMON = {"epochs": 50, "scheduler": "cosine", "warmup_ratio": 0.05,
          "min_lr_ratio": 0.05, "hidden_dim": 64, "num_layers": 3,
          "dropout": 0.0, "val_fraction": 0.10, "split_seed": 20260903,
          "num_workers": 2, "precision": "bf16", "grad_clip": 0.0, "patience": 0}
