"""Run python -m pretraining.train from the project root. Add --resume to continue."""

import argparse
import json
import math
import os
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from rich.console import Console

from models.qwen3 import Qwen3Config, Qwen3ForCausalLM
from pretraining.data import TokenStream
from pretraining.plot import plot_metrics


def learning_rate(step: int, total_steps: int, opt) -> float:
    if step <= opt.warmup_steps:
        return opt.peak_lr * step / opt.warmup_steps

    decay_steps = total_steps - opt.warmup_steps
    progress = (step - opt.warmup_steps) / decay_steps
    cosine = 0.5 * (1 + math.cos(math.pi * progress))
    return opt.min_lr + (opt.peak_lr - opt.min_lr) * cosine


def batch_loss(model, inputs, targets):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(inputs)
        return F.cross_entropy(logits.flatten(0, 1), targets.flatten())


def train_step(model, optimizer, train, step, cfg):
    optimizer.zero_grad(set_to_none=True)
    grad_accum = cfg.training.grad_accum
    first_batch = (step - 1) * grad_accum
    total_loss = torch.zeros((), device="cuda")

    for index in range(first_batch, first_batch + grad_accum):
        loss = batch_loss(model, *train.batch(index)) / grad_accum
        loss.backward()
        total_loss += loss.detach()

    grad_norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(), cfg.optimizer.max_grad_norm
    )
    optimizer.step()
    return total_loss, grad_norm


@torch.no_grad()
def evaluate(model, val, batches):
    """Use the same evenly spaced validation batches at every evaluation."""
    model.eval()
    count = min(batches, len(val))
    indices = [i * len(val) // count for i in range(count)]
    losses = [batch_loss(model, *val.batch(i)) for i in indices]
    model.train()
    return torch.stack(losses).mean().item()


def flops_per_token(model):
    """Estimate forward and backward work for projections and dense attention."""
    config = model.config
    parameters = sum(p.numel() for p in model.parameters())
    query_width = config.num_attention_heads * config.head_dim
    attention = config.num_hidden_layers * query_width * config.max_position_embeddings
    return 6 * parameters + 12 * attention


def save_checkpoint(model, optimizer, step, plan, checkpoint, log_path):
    state = {
        "step": step,
        "plan": plan,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "cuda_rng": torch.cuda.get_rng_state(),
        "log_bytes": log_path.stat().st_size,
    }
    temporary = checkpoint.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(checkpoint)


def restore_checkpoint(model, optimizer, plan, checkpoint, log_path):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    assert state["plan"] == plan
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    torch.cuda.set_rng_state(state["cuda_rng"])

    # Drop steps logged after the last successful checkpoint.
    with log_path.open("r+b") as log:
        assert log_path.stat().st_size >= state["log_bytes"]
        log.truncate(state["log_bytes"])
    return state["step"]


def print_progress(console, metrics, total_steps):
    step = metrics["step"]
    width = len(str(total_steps))
    fields = [
        f"[cyan]step {step:>{width}}/{total_steps}[/]",
        f"[green]loss {metrics['train_loss']:.4f}[/]",
        f"lr {metrics['learning_rate']:.2e}",
        f"norm {metrics['gradient_norm']:5.2f}",
        f"{metrics['tokens_per_second'] / 1000:6.1f}k tok/s",
        f"MFU {metrics['mfu']:5.1%}",
    ]
    if "val_loss" in metrics:
        fields.append(f"[yellow]val {metrics['val_loss']:.4f}[/]")
    console.print(" [dim]|[/] ".join(fields), highlight=False, soft_wrap=True)


def main(resume: bool, device: str | None = None):
    root = Path(__file__).resolve().parents[1]
    cfg = OmegaConf.load(root / "pretraining/configs/small.yaml")
    opt = cfg.optimizer
    logging = cfg.logging

    data = root / cfg.data.output
    run = root / logging.output
    checkpoint = run / "latest.pt"
    log_path = run / "metrics.jsonl"

    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    if device is not None:
        cfg.hardware.device = device
    torch.cuda.set_device(cfg.hardware.device)
    torch.manual_seed(cfg.training.seed)
    config = Qwen3Config(**OmegaConf.load(root / cfg.model))
    seq_len = config.max_position_embeddings

    batch_size = cfg.training.batch_size
    grad_accum = cfg.training.grad_accum
    train = TokenStream(data / "train.bin", batch_size, seq_len)
    val = TokenStream(data / "val.bin", batch_size, seq_len)
    metadata = json.loads((data / "metadata.json").read_text())
    tokens_per_step = train.batch_tokens * grad_accum
    budget = min(metadata["train_target"], len(train.tokens) - 1)
    total_steps = budget // tokens_per_step
    assert total_steps > 0 and len(val) > 0

    model = Qwen3ForCausalLM(config).cuda()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=opt.peak_lr,
        betas=tuple(opt.betas),
        weight_decay=opt.weight_decay,
    )
    flops = flops_per_token(model)
    peak_flops = cfg.hardware.peak_tflops * 1e12

    run.mkdir(parents=True, exist_ok=True)
    plan = {
        "config": vars(config),
        "data": metadata,
        "batch_size": batch_size,
        "grad_accum": grad_accum,
        "total_steps": total_steps,
        "schedule": (opt.warmup_steps, opt.peak_lr, opt.min_lr),
    }
    start = 0
    if resume:
        start = restore_checkpoint(model, optimizer, plan, checkpoint, log_path)
    else:
        assert not checkpoint.exists(), "Use --resume or choose a new run directory."
        log_path.touch(exist_ok=False)

    snapshot = run / "config.yaml"
    if not resume or not snapshot.exists():
        experiment = OmegaConf.to_container(cfg, resolve=True)
        experiment["model_config"] = vars(config)
        OmegaConf.save(experiment, snapshot)

    console = Console()
    model.train()
    for step in range(start + 1, total_steps + 1):
        lr = learning_rate(step, total_steps, opt)
        for group in optimizer.param_groups:
            group["lr"] = lr

        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        started = time.perf_counter()
        loss, grad_norm = train_step(model, optimizer, train, step, cfg)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        tokens_per_second = tokens_per_step / elapsed

        metrics = {
            "step": step,
            "tokens": step * tokens_per_step,
            "train_loss": loss.item(),
            "learning_rate": lr,
            "gradient_norm": grad_norm.item(),
            "tokens_per_second": tokens_per_second,
            "step_time_ms": elapsed * 1000,
            "mfu": flops * tokens_per_second / peak_flops,
            "peak_memory_gb": torch.cuda.max_memory_allocated() / 1024**3,
        }
        if step % logging.eval_interval == 0 or step == total_steps:
            metrics["val_loss"] = evaluate(model, val, logging.eval_batches)

        with log_path.open("a") as log:
            log.write(json.dumps(metrics) + "\n")

        if step % logging.log_interval == 0 or "val_loss" in metrics:
            print_progress(console, metrics, total_steps)

        if step % logging.save_interval == 0 or step == total_steps:
            save_checkpoint(model, optimizer, step, plan, checkpoint, log_path)

        if step % logging.plot_interval == 0 or step == total_steps:
            plot_metrics(run)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--device", help="Override hardware.device, e.g. cuda:0")
    main(**vars(parser.parse_args()))
