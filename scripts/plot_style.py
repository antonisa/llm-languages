#!/usr/bin/env python3
"""Shared plotting style for llm-languages analysis figures."""

from __future__ import annotations

from typing import Any


def apply_repo_plot_style(plt_module: Any) -> None:
    """Apply the repo-wide plotting style with seaborn when available."""
    try:
        import seaborn as sns
    except ImportError:  # pragma: no cover
        sns = None

    if sns is not None:
        sns.set(font_scale=1.4)
        sns.set_theme(style="whitegrid")
        sns.set_context("paper", rc={"font.size": 20, "axes.titlesize": 20, "axes.labelsize": 20})
    else:
        plt_module.style.use("default")
        plt_module.rcParams.update(
            {
                "figure.facecolor": "white",
                "axes.facecolor": "white",
                "axes.labelsize": 20,
                "axes.titlesize": 20,
                "font.size": 20,
            }
        )

    plt_module.rcParams["hatch.linewidth"] = 0.1
