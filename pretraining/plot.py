"""Render training curves from the run's JSONL history."""

import json
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from omegaconf import OmegaConf


def plot_metrics(run: Path):
    figures = run / "figures"
    figures.mkdir(exist_ok=True)
    config = OmegaConf.load(run / "config.yaml")
    with (run / "metrics.jsonl").open() as log:
        records = [json.loads(line) for line in log if line.strip()]

    steps = np.array([row["step"] for row in records])
    tokens_per_step = records[-1]["tokens"] / steps[-1]
    validation = [row for row in records if "val_loss" in row]

    loss = ("train_loss", "Cross-entropy loss")
    optimization = [
        ("learning_rate", "Learning rate"),
        ("gradient_norm", "Gradient norm"),
    ]
    performance = [
        ("tokens_per_second", "Tokens / second"),
        ("mfu", "MFU (%)"),
        ("step_time_ms", "Step time (ms)"),
        ("peak_memory_gb", "Peak GPU memory (GiB)"),
    ]
    overview = [loss, *optimization, *performance, ("tokens", "Tokens seen")]
    layouts = {
        "loss": (1, 1, [loss]),
        "optimization": (1, 2, optimization),
        "performance": (2, 2, performance),
        "overview": (4, 2, overview),
    }

    for name, (rows, cols, panels) in layouts.items():
        width = 9 if cols == 1 else 12
        fig = Figure(figsize=(width, 3.8 * rows), layout="constrained")
        FigureCanvasAgg(fig)
        axes = fig.subplots(rows, cols, squeeze=False)

        for ax, (key, title) in zip(axes.flat, panels):
            values = np.array([row[key] for row in records], dtype=float)
            if key == "mfu":
                values *= 100

            if key in ("train_loss", "gradient_norm"):
                ax.plot(steps, values, color="#a5c8ef", lw=1, alpha=0.7)
                # Exponential moving average, initialized at the first observation.
                for i in range(1, len(values)):
                    values[i] = 0.95 * values[i - 1] + 0.05 * values[i]

            ax.plot(steps, values, color="#2364ae", lw=1.7, label="Train (EMA)")
            ax.set_title(title, loc="left", weight="bold", pad=10)
            ax.set_xlabel("Training step")
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(color="#e5eaf0", linewidth=0.7)
            ax.set_axisbelow(True)
            ax.margins(x=0.015)

            if key == "gradient_norm":
                limit = config.optimizer.max_grad_norm
                ax.axhline(limit, color="#c65b22", ls="--", lw=1, label="Clip")
                ax.legend(frameon=False)

            if key == "train_loss":
                if validation:
                    ax.plot(
                        [row["step"] for row in validation],
                        [row["val_loss"] for row in validation],
                        "o-", color="#db702a", ms=4, label="Validation",
                    )
                ax.legend(frameon=False)
                scale = tokens_per_step / 1e6
                top = ax.secondary_xaxis("top", functions=(
                    lambda x: x * scale, lambda x: x / scale
                ))
                top.set_xlabel("Tokens seen (millions)")

        temporary = figures / f"{name}.tmp"
        fig.savefig(temporary, format="png", dpi=200)
        temporary.replace(figures / f"{name}.png")
        fig.clear()
