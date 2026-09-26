"""Training configuration: every option with its default, and the command-line loader.

    python -m deter.train configs/113m.yaml [more.yaml ...] [key=value ...]

YAML files are merged in the order given, then `key=value` overrides are applied (dotted keys for
the suppression block, e.g. suppression.c=3). Unknown keys are an error. Strings may refer to
other keys, e.g. `${data_root}/fineweb_edu/raw`.
"""
from dataclasses import dataclass, field

from omegaconf import OmegaConf

LOSSES = ("ga", "truncated_ga", "maxent", "unilogit", "palu", "distill")


@dataclass
class SuppressionConfig:
    """Suppression steps interleaved with pretraining (Algorithm 1 of the paper)."""

    enabled: bool = False
    forget_path: str = ""              # forget set D_F: a directory with train.bin
    start: int = 0                     # t_start (see deter/suppression.py for the exact schedule)
    interval: int = 50                 # P: one round every P pretraining steps
    steps: int = 1                     # S: suppression steps per round
    c: float = 1.0                     # suppression learning rate = c x the scheduled pretraining rate
    # Forget loss L_F: ga (gradient ascent), truncated_ga, maxent (maximum entropy), unilogit,
    # palu (PALU's local loss), distill (reverse KL to a teacher).
    loss: str = "ga"
    # all: every token of the forget batch; flagged: the tokens whose score in train_filter.bin is
    # at least mask_threshold (the token mask m).
    token_mask: str = "all"
    mask_threshold: float | None = None
    batch_size: int = 160              # sequences per suppression step (forget batch and retain batch)
    # Sequences per forward pass. L_F is averaged within each micro-batch, then over micro-batches, so
    # with token_mask=flagged this also sets how the documents are weighted.
    micro_batch: int = 8
    optimizer: str = "separate"        # separate: own moment estimates; shared: the pretraining optimizer's
    weight_decay: float | None = None  # weight decay of the suppression steps (None = the pretraining weight_decay)
    top_k: int = 0                     # distill: KL over the teacher's top-k tokens (0 = all); palu: K
    teacher: str | None = None         # distill: checkpoint of a fixed teacher; None = the model's past self
    teacher_step: int | None = None    # distill, past self: snapshot at the first step >= this (None = start)
    teacher_refresh: int = 0           # distill, past self: take a new snapshot every N steps (0 = never)
    retain_weight: float = 0.0         # weight of KL(model before the round || model) on a retain batch
    retain_path: str = ""              # corpus of the retain batches
    retain_top_k: int = 1024           # that KL is taken over the pre-round model's top-k tokens


@dataclass
class TrainConfig:
    # run
    out_dir: str = "out"
    run_name: str = "run"              # checkpoints are <out_dir>/<run_name>_step<N>.pt
    seed: int = 1337
    # Checkpoint to start from (None = random initialization): its weights, step, data streams and
    # optimizer, whose settings must then match the config's.
    init_from: str | None = None
    init_weights_only: bool = False    # take only the weights from init_from (adversarial fine-tuning)
    eval_only: bool = False            # evaluate init_from once and exit
    data_root: str = "data"            # referred to as ${data_root} in the configs
    runs_root: str = "runs"            # referred to as ${runs_root} in the configs

    # model
    n_layer: int = 10
    n_head: int = 10
    n_embd: int = 640
    block_size: int = 2048
    mup_base_width: int = 512          # width at which the learning rates were tuned (muP)

    # optimization
    optimizer: str = "muon"            # muon (hidden matrices; AdamW for the rest) | adamw
    learning_rate: float = 3e-3        # hidden matrices (every parameter with adamw)
    embed_learning_rate: float = 3e-3  # muon only: tied embedding
    scalar_learning_rate: float = 3e-3  # muon only: normalization gains
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    batch_size: int = 16               # sequences per micro-batch
    gradient_accumulation_steps: int = 10
    max_iters: int = 7000              # stop after this many steps
    lr_schedule: str = "cosine"        # cosine: warmup, then cosine decay to min_lr; constant: warmup, then flat
    warmup_iters: int = 700
    lr_decay_iters: int = 7000
    min_lr: float = 3e-4

    # data
    data_path: str = ""                # pretraining corpus: a directory with train.bin
    data_range_end: int = 0            # sample windows from the first N tokens only (0 = everywhere)
    data_without_replacement: bool = False  # one pass over non-overlapping windows (fine-tuning attack)
    # Token filtering: tokens whose score in train_filter.bin is at least this value are replaced by
    # <|hidden|> and excluded from the loss. None = off.
    token_filter_threshold: float | None = None

    # evaluation: mean loss on fixed samples of eval_iters x eval_batch_size windows per corpus
    eval_interval: int = 250
    eval_iters: int = 200
    eval_batch_size: int = 2
    eval_path: str = ""                # "val": validation split of the pretraining distribution (default data_path)
    eval_forget_path: str = ""         # "forget": held-out forget-set documents
    eval_pool_dir: str = ""            # every subdirectory with a val.bin is one more corpus
    eval_pools: dict[str, str] = field(default_factory=dict)  # name -> directory with val.bin
    target_pool: str | None = None     # stop once an evaluation finds this corpus's loss ...
    target_loss: float | None = None   # ... at or below this value (after that step's update)

    # checkpoints (and one at the final step)
    save_checkpoints: bool = True
    checkpoint_interval: int = 500     # save every N steps (0 = final checkpoint only)
    checkpoint_dense_interval: int = 0  # also save every N steps ...
    checkpoint_dense_until: int = 0    # ... up to this step

    # logging
    log_interval: int = 50
    wandb_log: bool = False
    wandb_project: str = "deter"

    # system
    device: str = "cuda"
    dtype: str = "bfloat16"            # bfloat16 | float32
    compile: bool = True
    backend: str = "nccl"

    suppression: SuppressionConfig = field(default_factory=SuppressionConfig)


def load_config(args: list[str]) -> TrainConfig:
    """Merge YAML files and key=value overrides into a validated TrainConfig."""
    files = [a for a in args if "=" not in a]
    overrides = [a for a in args if "=" in a]
    if not files:
        raise SystemExit("usage: python -m deter.train <config.yaml> [<overlay.yaml> ...] [key=value ...]")
    merged = OmegaConf.structured(TrainConfig)
    for path in files:
        merged = OmegaConf.merge(merged, OmegaConf.load(path))
    merged = OmegaConf.merge(merged, OmegaConf.from_dotlist(overrides))
    cfg = OmegaConf.to_object(merged)
    validate(cfg)
    return cfg


def validate(cfg: TrainConfig) -> None:
    def check(ok: bool, message: str) -> None:
        if not ok:
            raise ValueError(message)

    check(cfg.optimizer in ("muon", "adamw"), f"optimizer must be muon or adamw, got {cfg.optimizer!r}")
    check(cfg.lr_schedule in ("cosine", "constant"), f"lr_schedule must be cosine or constant, got {cfg.lr_schedule!r}")
    check(cfg.dtype in ("bfloat16", "float32"), f"dtype must be bfloat16 or float32, got {cfg.dtype!r}")
    check(cfg.grad_clip > 0, "grad_clip must be positive")
    check(not cfg.init_weights_only or cfg.init_from, "init_weights_only needs init_from")
    check(not cfg.eval_only or cfg.init_from, "eval_only needs init_from")
    check((cfg.target_pool is None) == (cfg.target_loss is None), "set both target_pool and target_loss, or neither")
    check(cfg.target_pool is None or cfg.eval_interval > 0, "target_pool is checked at evaluations: set eval_interval")

    s = cfg.suppression
    if not s.enabled:
        return
    check(bool(s.forget_path), "suppression.forget_path is not set")
    check(s.interval > 0 and s.steps > 0, "suppression.interval and suppression.steps must be positive")
    check(s.loss in LOSSES, f"suppression.loss must be one of {LOSSES}, got {s.loss!r}")
    check(s.token_mask in ("all", "flagged"), f"suppression.token_mask must be all or flagged, got {s.token_mask!r}")
    check(s.weight_decay is None or s.weight_decay >= 0, "suppression.weight_decay must be >= 0")
    check(s.token_mask == "all" or s.mask_threshold is not None,
          "suppression.token_mask=flagged needs suppression.mask_threshold")
    check(s.optimizer in ("separate", "shared"),
          f"suppression.optimizer must be separate or shared, got {s.optimizer!r}")
    # ga, truncated_ga, maxent and unilogit are defined on the full vocabulary; palu needs its K.
    if s.loss == "palu":
        check(s.top_k > 0, "suppression.loss=palu needs suppression.top_k > 0 (PALU's K)")
    elif s.loss != "distill":
        check(s.top_k == 0, f"suppression.loss={s.loss} is defined on the full vocabulary: set top_k=0")
    if s.loss != "distill":
        check(s.teacher is None and s.teacher_step is None and s.teacher_refresh == 0,
              "suppression.teacher, teacher_step and teacher_refresh apply to loss=distill only")
    check(s.teacher is None or (s.teacher_step is None and s.teacher_refresh == 0),
          "teacher_step and teacher_refresh apply to the past-self teacher only")
    if s.retain_weight > 0:
        # The reference is the model before the round, so the retain KL is zero at the round's first step.
        check(s.steps >= 2, "suppression.retain_weight > 0 needs suppression.steps >= 2")
        check(bool(s.retain_path), "suppression.retain_weight > 0 needs suppression.retain_path")
        check(s.retain_top_k > 0, "suppression.retain_top_k must be positive")
