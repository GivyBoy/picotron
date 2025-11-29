import math
from dataclasses import dataclass

from torch.optim import AdamW, SGD
from torch.optim.lr_scheduler import LambdaLR


@dataclass
class StepTrainConfig:
    max_steps: int

    # optimizer
    optimizer_type: str = "adamw"  # "adamw", "sgd", "lion", etc.
    lr: float = 3e-4
    weight_decay: float = 0.01
    betas: tuple[float, float] = (0.9, 0.95)
    momentum: float = 0.9  # if you ever use SGD

    # scheduler
    scheduler_type: str = "cosine"  # "cosine", "linear", "none"
    warmup_steps: int = 2_000

    # training mechanics
    grad_accum_steps: int = 1
    max_grad_norm: float = 1.0
    log_interval: int = 100
    eval_interval: int | None = None
    ckpt_interval: int | None = 10_000
    ckpt_dir: str = "checkpoints"
    batch_size: int = 16


def create_optimizer(model, cfg: StepTrainConfig):
    params = model.parameters()

    opt_type = cfg.optimizer_type.lower()

    if opt_type == "adamw":
        return AdamW(params, lr=cfg.lr, betas=cfg.betas, weight_decay=cfg.weight_decay)
    elif opt_type == "sgd":
        return SGD(params, lr=cfg.lr, momentum=cfg.momentum, weight_decay=cfg.weight_decay)
    else:
        raise ValueError(f"unknown optimizer_type={cfg.optimizer_type}")


def create_scheduler(optimizer, cfg: StepTrainConfig):
    sched_type = cfg.scheduler_type.lower()

    if sched_type == "none":
        return None
    total_steps = cfg.max_steps
    warmup = cfg.warmup_steps

    if sched_type == "cosine":

        def lr_lambda(step):
            if step < warmup:
                return float(step) / float(max(1, warmup))
            progress = float(step - warmup) / float(max(1, total_steps - warmup))
            progress = min(max(progress, 0.0), 1.0)
            return 0.5 * (1.0 + math.cos(math.pi * progress))

    elif sched_type == "linear":

        def lr_lambda(step):
            if step < warmup:
                return float(step) / float(max(1, warmup))
            progress = float(step - warmup) / float(max(1, total_steps - warmup))
            progress = min(max(progress, 0.0), 1.0)
            return 1 - progress

    else:
        raise ValueError(f"unknown scheduler_type={cfg.scheduler_type}")

    return LambdaLR(optimizer, lr_lambda=lr_lambda)
