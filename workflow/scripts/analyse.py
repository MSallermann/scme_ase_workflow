"""Summarize production data with block errors and diagnostic plots."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl


def main(properties_file, metadata_file, summary_file, plot_file, block_size):
    frame = pl.read_csv(properties_file)
    # Step zero is the handoff snapshot, not an additional production sample.
    frame = frame.filter(pl.col("nsteps") > 0)
    if frame.is_empty() or not np.isfinite(frame.to_numpy()).all():
        raise ValueError("Production data must contain finite samples after step zero")
    if block_size < 1:
        raise ValueError("block_size must be positive")
    metadata = json.loads(Path(metadata_file).read_text())
    summary = {
        k: metadata[k]
        for k in (
            "sample",
            "model",
            "ensemble",
            "temperature_K",
            "pressure_bar",
            "seed",
            "integrator",
        )
    }
    summary.update(n_samples=len(frame), block_size=block_size)
    columns = ["density_g_cm3", "pressure_bar", "temperature", "potential_energy"]
    fig, axes = plt.subplots(4, 1, figsize=(9, 10), sharex=True)
    for column, ax in zip(columns, axes):
        values = frame[column].to_numpy()
        n_blocks = len(values) // block_size
        blocks = (
            values[: n_blocks * block_size].reshape(n_blocks, block_size).mean(axis=1)
        )
        summary[column + "_mean"] = float(values.mean())
        # Null is explicit when the trajectory cannot support an error estimate.
        summary[column + "_sem"] = (
            float(blocks.std(ddof=1) / np.sqrt(n_blocks)) if n_blocks >= 2 else None
        )
        summary["n_blocks"] = n_blocks
        ax.plot(frame["time_ps"].to_numpy(), values, alpha=0.4, linewidth=0.5)
        ax.plot(
            frame["time_ps"].to_numpy(),
            np.cumsum(values) / np.arange(1, len(values) + 1),
            label="running mean",
        )
        ax.set_ylabel(column)
    axes[0].legend()
    axes[-1].set_xlabel("Production time [ps]")
    fig.tight_layout()
    Path(summary_file).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_file, dpi=150)
    plt.close(fig)
    Path(summary_file).write_text(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    from snakemake.script import snakemake

    main(
        snakemake.input.properties,
        snakemake.input.metadata,
        snakemake.output.summary,
        snakemake.output.plot,
        snakemake.params.block_size,
    )
