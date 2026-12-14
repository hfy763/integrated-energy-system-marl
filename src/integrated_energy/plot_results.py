"""Generate the complete MAPPO experiment figure set from one training run."""

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from .config.parameters import CITY_CONFIG

EPISODE_SAMPLE_INTERVAL = 20
UPDATE_SAMPLE_INTERVAL = 5
ROLLING_WINDOW = 50
FIGURE_DPI = 320

COLORS = (
    "#1F77B4",
    "#D65F28",
    "#2A8C6A",
    "#7A5AA6",
    "#B84A62",
    "#8C6D31",
    "#4C78A8",
    "#E09F3E",
    "#5F9E6E",
)

FIGURE_INDEX: list[dict[str, Any]] = []


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as csv_file:
        return list(csv.DictReader(csv_file))


def _number(value: str | float | int) -> float:
    return float(value)


def _integer(value: str | float | int) -> int:
    return int(float(value))


def _pretty_name(value: str) -> str:
    return value.replace("_", " ")


def _agent_label(row: dict[str, str]) -> str:
    return row["building"] if row["building"] else row["community"]


def _sample_last_in_interval(
    rows: list[dict[str, str]],
    x_field: str,
    interval: int,
) -> list[dict[str, str]]:
    ordered = sorted(rows, key=lambda row: _integer(row[x_field]))
    last_by_bucket = {}
    for row in ordered:
        x_value = _integer(row[x_field])
        bucket = (x_value - 1) // interval
        last_by_bucket[bucket] = row
    return [last_by_bucket[bucket] for bucket in sorted(last_by_bucket)]


def _trailing_mean(values: np.ndarray, window: int) -> np.ndarray:
    cumulative = np.cumsum(np.insert(values, 0, 0.0))
    result = np.empty_like(values, dtype=float)
    for index in range(values.size):
        start = max(0, index - window + 1)
        result[index] = (cumulative[index + 1] - cumulative[start]) / (
            index - start + 1
        )
    return result


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 8.5,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linewidth": 0.7,
            "lines.linewidth": 1.8,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def _style_axis(
    axis: plt.Axes,
    *,
    title: str,
    xlabel: str,
    ylabel: str,
) -> None:
    axis.set_title(title)
    axis.set_xlabel(xlabel)
    axis.set_ylabel(ylabel)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)


def _save_figure(
    figure: plt.Figure,
    output_directory: Path,
    relative_path: str,
    *,
    title: str,
    data_sources: tuple[str, ...],
    x_label: str,
    y_label: str,
    description: str,
) -> None:
    path = output_directory / relative_path
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close(figure)
    FIGURE_INDEX.append(
        {
            "file": Path(relative_path).as_posix(),
            "title": title,
            "data_sources": list(data_sources),
            "x_label": x_label,
            "y_label": y_label,
            "description": description,
        }
    )


def _agent_style(agent_ids: list[str]) -> dict[str, tuple[str, int]]:
    return {
        agent_id: (COLORS[index % len(COLORS)], index)
        for index, agent_id in enumerate(agent_ids)
    }


def _plot_sampled_and_rolling(
    axis: plt.Axes,
    x_values: np.ndarray,
    y_values: np.ndarray,
    *,
    color: str,
    label: str,
) -> None:
    sampled = _sample_last_in_interval(
        [
            {"x": str(x_value), "y": str(y_value)}
            for x_value, y_value in zip(x_values, y_values)
        ],
        "x",
        EPISODE_SAMPLE_INTERVAL,
    )
    sampled_x = np.array([_integer(row["x"]) for row in sampled])
    sampled_y = np.array([_number(row["y"]) for row in sampled])
    rolling = _trailing_mean(y_values, ROLLING_WINDOW)
    axis.plot(
        sampled_x,
        sampled_y,
        color=color,
        linestyle="--",
        linewidth=1.2,
        alpha=0.65,
        label=f"{label} sampled",
    )
    axis.plot(
        x_values,
        rolling,
        color=color,
        linewidth=2.2,
        label=f"{label} {ROLLING_WINDOW}-episode mean",
    )


def _plot_episode_cost(
    episodes: list[dict[str, str]],
    field: str,
    output_directory: Path,
    relative_path: str,
    *,
    title: str,
    description: str,
) -> None:
    ordered = sorted(episodes, key=lambda row: _integer(row["episode"]))
    x_values = np.array([_integer(row["episode"]) for row in ordered])
    y_values = np.array([_number(row[field]) for row in ordered])

    figure, axis = plt.subplots(figsize=(13.2, 6.2), constrained_layout=True)
    _plot_sampled_and_rolling(
        axis,
        x_values,
        y_values,
        color=COLORS[0],
        label=title,
    )
    _style_axis(
        axis,
        title=title,
        xlabel="Training episode",
        ylabel="Cumulative weighted cost (dimensionless)",
    )
    axis.set_xlim(1, x_values[-1])
    axis.legend(loc="best", ncols=2)
    _save_figure(
        figure,
        output_directory,
        relative_path,
        title=title,
        data_sources=("logs/episodes.csv",),
        x_label="Training episode",
        y_label="Cumulative weighted cost (dimensionless)",
        description=description,
    )


def _plot_training_group_costs(
    episodes: list[dict[str, str]],
    output_directory: Path,
) -> None:
    ordered = sorted(episodes, key=lambda row: _integer(row["episode"]))
    x_values = np.array([_integer(row["episode"]) for row in ordered])
    building = np.array([_number(row["building_total_cost"]) for row in ordered])
    community = np.array([_number(row["community_total_cost"]) for row in ordered])

    figure, axis = plt.subplots(figsize=(13.2, 6.5), constrained_layout=True)
    _plot_sampled_and_rolling(
        axis,
        x_values,
        building,
        color=COLORS[0],
        label="Building group",
    )
    _plot_sampled_and_rolling(
        axis,
        x_values,
        community,
        color=COLORS[1],
        label="Community group",
    )
    _style_axis(
        axis,
        title="Building and Community Group Training Cost",
        xlabel="Training episode",
        ylabel="Cumulative weighted cost (dimensionless)",
    )
    axis.set_xlim(1, x_values[-1])
    axis.legend(loc="best", ncols=2)
    _save_figure(
        figure,
        output_directory,
        "training/02_group_training_cost.png",
        title="Building and Community Group Training Cost",
        data_sources=("logs/episodes.csv",),
        x_label="Training episode",
        y_label="Cumulative weighted cost (dimensionless)",
        description=(
            "Compares building-group and community-group cumulative costs over "
            "training. Dashed markers are the final episode in each 20-episode "
            "display segment; solid lines are trailing 50-episode means of all "
            "raw episodes."
        ),
    )


def _plot_cost_components(
    episodes: list[dict[str, str]],
    *,
    scope: str,
    fields: tuple[tuple[str, str], ...],
    output_directory: Path,
    relative_path: str,
) -> None:
    ordered = sorted(episodes, key=lambda row: _integer(row["episode"]))
    sampled = _sample_last_in_interval(
        ordered,
        "episode",
        EPISODE_SAMPLE_INTERVAL,
    )
    x_values = np.array([_integer(row["episode"]) for row in sampled])
    rows = (len(fields) + 2) // 3
    figure, axes = plt.subplots(
        rows,
        3,
        figsize=(14.0, 3.6 * rows),
        constrained_layout=True,
        squeeze=False,
    )
    for axis, (field, label) in zip(axes.flat, fields):
        y_values = np.array([_number(row[f"{scope}_{field}"]) for row in sampled])
        axis.plot(
            x_values,
            y_values,
            color=COLORS[0],
        )
        _style_axis(
            axis,
            title=label,
            xlabel="Training episode",
            ylabel="Weighted cost (dimensionless)",
        )
        axis.set_xlim(1, x_values[-1])
    for axis in axes.flat[len(fields) :]:
        axis.set_visible(False)

    title = f"{scope.title()} Group Cost Components"
    _save_figure(
        figure,
        output_directory,
        relative_path,
        title=title,
        data_sources=("logs/episodes.csv",),
        x_label="Training episode",
        y_label="Weighted cost (dimensionless)",
        description=(
            f"Shows each available {scope}-group weighted cost component on a "
            "separate axis. Only the last episode of each 20-episode display "
            "segment is sampled."
        ),
    )


def _agent_training_series(
    rows: list[dict[str, str]],
    scope: str,
) -> tuple[np.ndarray, list[str], dict[str, np.ndarray], dict[str, str]]:
    ordered = sorted(rows, key=lambda row: (_integer(row["episode"]), row["agent_id"]))
    episodes = np.array(
        sorted({_integer(row["episode"]) for row in ordered}),
        dtype=int,
    )
    scope_rows = [row for row in ordered if row["scope"] == scope]
    agent_ids = list(dict.fromkeys(row["agent_id"] for row in scope_rows))
    labels = {
        agent_id: _pretty_name(
            next(row for row in scope_rows if row["agent_id"] == agent_id)["building"]
            or next(row for row in scope_rows if row["agent_id"] == agent_id)[
                "community"
            ]
        )
        for agent_id in agent_ids
    }
    values_by_key = {
        (row["agent_id"], _integer(row["episode"])): _number(row["total_cost"])
        for row in scope_rows
    }
    series = {
        agent_id: np.array(
            [values_by_key[(agent_id, int(episode))] for episode in episodes]
        )
        for agent_id in agent_ids
    }
    return episodes, agent_ids, series, labels


def _plot_agent_training_cost(
    rows: list[dict[str, str]],
    *,
    scope: str,
    output_directory: Path,
    relative_path: str,
) -> None:
    episodes, agent_ids, series, labels = _agent_training_series(rows, scope)
    styles = _agent_style(agent_ids)
    sampled_indices = [
        int(np.flatnonzero(episodes == _integer(sample["episode"]))[0])
        for sample in _sample_last_in_interval(
            [{"episode": str(episode)} for episode in episodes],
            "episode",
            EPISODE_SAMPLE_INTERVAL,
        )
    ]

    figure, axis = plt.subplots(figsize=(13.2, 6.7), constrained_layout=True)
    legend_handles = []
    for agent_id in agent_ids:
        color, _ = styles[agent_id]
        values = series[agent_id]
        axis.plot(
            episodes[sampled_indices],
            values[sampled_indices],
            color=color,
            linestyle="--",
            linewidth=1.0,
            alpha=0.55,
        )
        axis.plot(
            episodes,
            _trailing_mean(values, ROLLING_WINDOW),
            color=color,
            linewidth=2.1,
        )
        legend_handles.append(Line2D([0], [0], color=color, label=labels[agent_id]))

    _style_axis(
        axis,
        title=f"{scope.title()} Agent Training Cost",
        xlabel="Training episode",
        ylabel="Cumulative weighted cost (dimensionless)",
    )
    axis.set_xlim(1, episodes[-1])
    axis.legend(
        handles=legend_handles,
        loc="upper right",
        ncols=2,
        title="Solid: 50-episode mean; dashed: sampled raw",
    )
    _save_figure(
        figure,
        output_directory,
        relative_path,
        title=f"{scope.title()} Agent Training Cost",
        data_sources=("logs/episode_agent_costs.csv",),
        x_label="Training episode",
        y_label="Cumulative weighted cost (dimensionless)",
        description=(
            "Shows each actual agent's own cumulative training cost. Agent "
            "costs are read from the recorded reward breakdown and are not "
            "allocated from the system total."
        ),
    )


def _plot_update_pair(
    updates: list[dict[str, str]],
    *,
    fields: tuple[tuple[str, str], ...],
    output_directory: Path,
    relative_path: str,
    title: str,
    y_label: str,
    description: str,
) -> None:
    ordered = sorted(updates, key=lambda row: _integer(row["update"]))
    sampled = _sample_last_in_interval(
        ordered,
        "update",
        UPDATE_SAMPLE_INTERVAL,
    )
    x_values = np.array([_integer(row["update"]) for row in sampled])
    figure, axes = plt.subplots(
        2,
        1,
        figsize=(13.2, 8.0),
        constrained_layout=True,
    )
    for axis, (field, panel_title) in zip(axes, fields):
        y_values = np.array([_number(row[field]) for row in sampled])
        axis.plot(
            x_values,
            y_values,
            color=COLORS[0],
        )
        axis.axhline(0.0, color="#777777", linewidth=0.8, linestyle=":")
        _style_axis(
            axis,
            title=panel_title,
            xlabel="PPO update",
            ylabel=y_label,
        )
        axis.set_xlim(1, max(2, int(x_values[-1])))
    _save_figure(
        figure,
        output_directory,
        relative_path,
        title=title,
        data_sources=("logs/updates.csv",),
        x_label="PPO update",
        y_label=y_label,
        description=description,
    )


def _plot_update_diagnostics(
    updates: list[dict[str, str]],
    output_directory: Path,
) -> None:
    ordered = sorted(updates, key=lambda row: _integer(row["update"]))
    sampled = _sample_last_in_interval(
        ordered,
        "update",
        UPDATE_SAMPLE_INTERVAL,
    )
    x_values = np.array([_integer(row["update"]) for row in sampled])

    figure, axis = plt.subplots(
        figsize=(13.2, 4.5),
        constrained_layout=True,
    )
    axis.plot(
        x_values,
        [_number(row["building_continuous_entropy"]) for row in sampled],
        color=COLORS[0],
        label="Building actors",
    )
    axis.plot(
        x_values,
        [_number(row["community_continuous_entropy"]) for row in sampled],
        color=COLORS[1],
        label="Community actors",
    )
    _style_axis(
        axis,
        title="Continuous action entropy",
        xlabel="PPO update",
        ylabel="Entropy",
    )
    axis.set_xlim(1, max(2, int(x_values[-1])))
    axis.legend(loc="best")
    _save_figure(
        figure,
        output_directory,
        "training/09_ppo_entropy.png",
        title="PPO Action Entropy",
        data_sources=("logs/updates.csv",),
        x_label="PPO update",
        y_label="Entropy",
        description=(
            "Shows continuous action entropy for building and community actors "
            "using every fifth PPO update."
        ),
    )

    figure, axes = plt.subplots(
        2,
        1,
        figsize=(13.2, 8.2),
        constrained_layout=True,
    )
    diagnostic_fields = (
        (
            "building_approximate_kl",
            "community_approximate_kl",
            "Approximate KL divergence",
            "Approximate KL",
        ),
        (
            "building_clip_fraction",
            "community_clip_fraction",
            "Policy clip fraction",
            "Clip fraction",
        ),
    )
    for axis, (building_field, community_field, title_text, ylabel) in zip(
        axes,
        diagnostic_fields,
    ):
        axis.plot(
            x_values,
            [_number(row[building_field]) for row in sampled],
            color=COLORS[0],
            label="Building actors",
        )
        axis.plot(
            x_values,
            [_number(row[community_field]) for row in sampled],
            color=COLORS[1],
            label="Community actors",
        )
        _style_axis(
            axis,
            title=title_text,
            xlabel="PPO update",
            ylabel=ylabel,
        )
        axis.set_xlim(1, max(2, int(x_values[-1])))
        axis.legend(loc="best")
    _save_figure(
        figure,
        output_directory,
        "training/10_ppo_kl_and_clip.png",
        title="PPO KL and Clip Diagnostics",
        data_sources=("logs/updates.csv",),
        x_label="PPO update",
        y_label="Dimensionless",
        description=(
            "Shows approximate KL divergence and clip fraction for building "
            "and community actors using every fifth PPO update."
        ),
    )


def _generate_training_plots(run_directory: Path, plot_directory: Path) -> None:
    episodes = _read_csv(run_directory / "logs" / "episodes.csv")
    agent_costs = _read_csv(run_directory / "logs" / "episode_agent_costs.csv")
    updates = _read_csv(run_directory / "logs" / "updates.csv")

    _plot_episode_cost(
        episodes,
        "all_agent_total_cost",
        plot_directory,
        "training/01_system_total_cost.png",
        title="System Total Training Cost",
        description=(
            "Shows the system's cumulative weighted cost per episode. Dashed "
            "markers use the final episode of each 20-episode segment; the "
            "solid line is the trailing 50-episode mean of all raw episodes."
        ),
    )
    _plot_training_group_costs(episodes, plot_directory)
    _plot_cost_components(
        episodes,
        scope="building",
        fields=(
            ("electricity_cost", "Grid import share"),
            ("dhw_unmet_cost", "DHW unmet"),
            ("dhw_excess_cost", "DHW excess"),
            ("comfort_cost", "Comfort"),
        ),
        output_directory=plot_directory,
        relative_path="training/03_building_cost_components.png",
    )
    _plot_cost_components(
        episodes,
        scope="community",
        fields=(
            ("electricity_cost", "Grid import share"),
            ("dhw_unmet_cost", "DHW unmet"),
            ("dhw_excess_cost", "DHW excess"),
        ),
        output_directory=plot_directory,
        relative_path="training/04_community_cost_components.png",
    )
    _plot_agent_training_cost(
        agent_costs,
        scope="building",
        output_directory=plot_directory,
        relative_path="agent_costs/05_building_agent_training_cost.png",
    )
    _plot_agent_training_cost(
        agent_costs,
        scope="community",
        output_directory=plot_directory,
        relative_path="agent_costs/06_community_agent_training_cost.png",
    )
    _plot_update_pair(
        updates,
        fields=(
            ("building_actor_loss", "Building actor loss"),
            ("community_actor_loss", "Community actor loss"),
        ),
        output_directory=plot_directory,
        relative_path="training/07_actor_loss.png",
        title="Actor Training Loss",
        y_label="PPO actor loss",
        description=(
            "Shows building and community actor losses using every fifth PPO "
            "update. The metrics retain the original PPO loss definition."
        ),
    )
    _plot_update_pair(
        updates,
        fields=(
            ("building_critic_mse", "Building critic MSE"),
            ("community_critic_mse", "Community critic MSE"),
        ),
        output_directory=plot_directory,
        relative_path="training/08_critic_mse.png",
        title="Centralized Critic MSE",
        y_label="Critic MSE",
        description=(
            "Shows building and community centralized-critic MSE on separate "
            "axes so their different numerical scales are not forced together."
        ),
    )
    _plot_update_diagnostics(updates, plot_directory)


def _evaluation_agent_ids(
    rows: list[dict[str, str]],
    scope: str,
) -> list[str]:
    return list(dict.fromkeys(row["agent_id"] for row in rows if row["scope"] == scope))


def _evaluation_labels(rows: list[dict[str, str]]) -> dict[str, str]:
    metadata = {}
    for row in rows:
        metadata.setdefault(row["agent_id"], row)
    return {
        agent_id: _pretty_name(_agent_label(row)) for agent_id, row in metadata.items()
    }


def _evaluation_matrix(
    rows: list[dict[str, str]],
    field: str,
    scope: str | None = None,
) -> tuple[np.ndarray, list[str], np.ndarray]:
    selected = rows if scope is None else [row for row in rows if row["scope"] == scope]
    steps = np.array(
        sorted({_integer(row["step_index"]) for row in selected}),
        dtype=int,
    )
    agent_ids = list(dict.fromkeys(row["agent_id"] for row in selected))
    lookup = {
        (row["agent_id"], _integer(row["step_index"])): _number(row[field])
        for row in selected
    }
    matrix = np.array(
        [[lookup[(agent_id, int(step))] for step in steps] for agent_id in agent_ids]
    )
    return steps, agent_ids, matrix


def _agent_metadata(rows: list[dict[str, str]]) -> dict[str, dict[str, str]]:
    metadata = {}
    for row in rows:
        metadata.setdefault(row["agent_id"], row)
    return metadata


def _plot_evaluation_agent_totals(
    rows: list[dict[str, str]],
    output_directory: Path,
) -> None:
    metadata = _agent_metadata(rows)
    agent_ids = list(metadata)
    totals = [
        sum(_number(row["total_cost"]) for row in rows if row["agent_id"] == agent_id)
        for agent_id in agent_ids
    ]
    labels = [_pretty_name(_agent_label(metadata[agent_id])) for agent_id in agent_ids]
    colors = [
        COLORS[0] if metadata[agent_id]["scope"] == "building" else COLORS[1]
        for agent_id in agent_ids
    ]

    figure, axis = plt.subplots(figsize=(12.5, 7.0), constrained_layout=True)
    positions = np.arange(len(agent_ids))
    axis.barh(positions, totals, color=colors, alpha=0.9)
    axis.set_yticks(positions, labels)
    axis.invert_yaxis()
    _style_axis(
        axis,
        title="168-Hour Cumulative Cost by Agent",
        xlabel="Cumulative weighted cost (dimensionless)",
        ylabel="Agent",
    )
    axis.legend(
        handles=(
            Patch(color=COLORS[0], label="Building agents"),
            Patch(color=COLORS[1], label="Community agents"),
        ),
        loc="lower right",
    )
    for position, total in zip(positions, totals):
        axis.text(total, position, f" {total:,.1f}", va="center")
    _save_figure(
        figure,
        output_directory,
        "evaluation/11_agent_total_cost.png",
        title="168-Hour Cumulative Cost by Agent",
        data_sources=("evaluation/evaluation_agents.csv",),
        x_label="Cumulative weighted cost (dimensionless)",
        y_label="Agent",
        description=(
            "Compares the actual 168-hour cumulative total cost of six building "
            "agents and three community agents. No cost components are added "
            "again because total_cost is already the recorded agent total."
        ),
    )


def _plot_evaluation_hourly_cost(
    rows: list[dict[str, str]],
    *,
    scope: str,
    output_directory: Path,
    relative_path: str,
) -> None:
    steps, agent_ids, matrix = _evaluation_matrix(rows, "total_cost", scope)
    labels = _evaluation_labels(rows)
    styles = _agent_style(agent_ids)
    figure, axis = plt.subplots(figsize=(13.2, 6.2), constrained_layout=True)
    for values, agent_id in zip(matrix, agent_ids):
        color, _ = styles[agent_id]
        axis.plot(steps, values, color=color, label=labels[agent_id])
    _style_axis(
        axis,
        title=f"{scope.title()} Agent Hourly Cost",
        xlabel="Evaluation hour",
        ylabel="Hourly weighted cost (dimensionless)",
    )
    axis.set_xlim(1, steps[-1])
    axis.legend(loc="best", ncols=2)
    _save_figure(
        figure,
        output_directory,
        relative_path,
        title=f"{scope.title()} Agent Hourly Cost",
        data_sources=("evaluation/evaluation_agents.csv",),
        x_label="Evaluation hour",
        y_label="Hourly weighted cost (dimensionless)",
        description=(
            f"Shows each actual {scope} agent's hourly cost in the fixed "
            "168-hour deterministic evaluation."
        ),
    )


def _plot_grid_import(
    city_rows: list[dict[str, str]],
    summary: dict[str, Any],
    output_directory: Path,
) -> None:
    ordered = sorted(city_rows, key=lambda row: _integer(row["step_index"]))
    steps = np.array([_integer(row["step_index"]) for row in ordered])
    power = np.array([_number(row["grid_import_power_kw"]) for row in ordered])
    reference_power = _number(ordered[0]["grid_import_reference_power_kw"])
    peak_step = _integer(summary["grid_import_peak_step"])
    peak_power = _number(summary["grid_import_peak_power_kw"])

    figure, axis = plt.subplots(figsize=(13.2, 6.0), constrained_layout=True)
    axis.plot(
        steps,
        power,
        color=COLORS[2],
        linewidth=2.0,
        label="Grid import power",
    )
    axis.axhline(
        reference_power,
        color=COLORS[1],
        linestyle="--",
        linewidth=1.4,
        label=f"{reference_power:g} kW normalization reference",
    )
    axis.axvline(
        peak_step,
        color=COLORS[4],
        linestyle=":",
        linewidth=1.4,
        label="Peak import hour",
    )
    axis.annotate(
        f"{peak_power:.1f} kW at h {peak_step}",
        (peak_step, peak_power),
        xytext=(8, 10),
        textcoords="offset points",
        fontsize=8.5,
    )
    _style_axis(
        axis,
        title="City Grid Import Power",
        xlabel="Evaluation hour",
        ylabel="Grid import power (kW_e)",
    )
    axis.set_xlim(1, steps[-1])
    axis.set_ylim(bottom=0.0)
    axis.legend(loc="best")
    _save_figure(
        figure,
        output_directory,
        "evaluation/14_grid_import_power.png",
        title="City Grid Import Power",
        data_sources=(
            "evaluation/evaluation_city.csv",
            "evaluation/evaluation_summary.json",
        ),
        x_label="Evaluation hour",
        y_label="Grid import power (kW_e)",
        description=(
            "Shows city-boundary grid import power, the fixed reward "
            "normalization reference, and the peak import point. The reference "
            "is not an electrical supply limit."
        ),
    )


def _step_sum(
    rows: list[dict[str, str]],
    field: str,
    *,
    scope: str,
) -> tuple[np.ndarray, np.ndarray]:
    selected = [row for row in rows if row["scope"] == scope]
    steps = np.array(
        sorted({_integer(row["step_index"]) for row in selected}),
        dtype=int,
    )
    totals = np.array(
        [
            sum(
                _number(row[field])
                for row in selected
                if _integer(row["step_index"]) == int(step)
            )
            for step in steps
        ]
    )
    return steps, totals


def _agent_hourly_series(
    rows: list[dict[str, str]],
    *,
    scope: str,
    field: str,
) -> tuple[np.ndarray, list[str], dict[str, np.ndarray], dict[str, str]]:
    metadata = _agent_metadata(rows)
    agent_ids = _evaluation_agent_ids(rows, scope)
    steps = np.array(
        sorted({_integer(row["step_index"]) for row in rows if row["scope"] == scope}),
        dtype=int,
    )
    lookup = {
        (row["agent_id"], _integer(row["step_index"])): _number(row[field])
        for row in rows
        if row["scope"] == scope
    }
    series = {
        agent_id: np.array([lookup[(agent_id, int(step))] for step in steps])
        for agent_id in agent_ids
    }
    labels = {
        agent_id: _pretty_name(_agent_label(metadata[agent_id]))
        for agent_id in agent_ids
    }
    return steps, agent_ids, series, labels


def _plot_building_controllable_power(
    rows: list[dict[str, str]],
    output_directory: Path,
) -> None:
    steps, agent_ids, hvac, labels = _agent_hourly_series(
        rows,
        scope="building",
        field="hvac_electric_power_kw_e",
    )
    _, _, tank, _ = _agent_hourly_series(
        rows,
        scope="building",
        field="thermal_storage_electric_power_kw_e",
    )
    styles = _agent_style(agent_ids)
    figure, axes = plt.subplots(
        2,
        3,
        figsize=(15.0, 8.2),
        constrained_layout=True,
        sharex=True,
    )
    for axis, agent_id in zip(axes.flat, agent_ids):
        color, _ = styles[agent_id]
        total = hvac[agent_id] + tank[agent_id]
        axis.plot(steps, hvac[agent_id], color=color, label="HVAC")
        axis.plot(
            steps,
            tank[agent_id],
            color=color,
            linestyle="--",
            label="DHW tank heater",
        )
        axis.plot(
            steps,
            total,
            color="#333333",
            linestyle=":",
            label="Building total",
        )
        _style_axis(
            axis,
            title=labels[agent_id],
            xlabel="Evaluation hour",
            ylabel="Power (kW_e)",
        )
        axis.set_xlim(1, steps[-1])
        axis.set_ylim(bottom=0.0)
    axes.flat[0].legend(loc="best")
    _save_figure(
        figure,
        output_directory,
        "evaluation/15_building_controllable_power.png",
        title="Building Controllable Electric Power",
        data_sources=("evaluation/evaluation_agents.csv",),
        x_label="Evaluation hour",
        y_label="Electric power (kW_e)",
        description=(
            "Shows HVAC and DHW tank-heater electric power for all six building "
            "agents. Battery charge and discharge are excluded."
        ),
    )


def _plot_community_controllable_power(
    rows: list[dict[str, str]],
    output_directory: Path,
) -> None:
    steps, agent_ids, tank, labels = _agent_hourly_series(
        rows,
        scope="community",
        field="thermal_storage_electric_power_kw_e",
    )
    styles = _agent_style(agent_ids)
    figure, axes = plt.subplots(
        1,
        3,
        figsize=(15.0, 4.8),
        constrained_layout=True,
        sharex=True,
        sharey=True,
    )
    for axis, agent_id in zip(axes, agent_ids):
        color, _ = styles[agent_id]
        axis.plot(steps, tank[agent_id], color=color, label="Public tank heater")
        _style_axis(
            axis,
            title=labels[agent_id],
            xlabel="Evaluation hour",
            ylabel="Power (kW_e)",
        )
        axis.set_xlim(1, steps[-1])
        axis.set_ylim(bottom=0.0)
    _save_figure(
        figure,
        output_directory,
        "evaluation/16_community_controllable_power.png",
        title="Community Public Controllable Electric Power",
        data_sources=("evaluation/evaluation_agents.csv",),
        x_label="Evaluation hour",
        y_label="Electric power (kW_e)",
        description=(
            "Shows public DHW tank-heater electric power for the three "
            "community agents. Battery exchange is excluded."
        ),
    )


def _plot_system_controllable_power(
    rows: list[dict[str, str]],
    output_directory: Path,
) -> None:
    steps = np.array(
        sorted({_integer(row["step_index"]) for row in rows}),
        dtype=int,
    )
    building = np.array(
        [
            sum(
                _number(row["hvac_electric_power_kw_e"])
                + _number(row["thermal_storage_electric_power_kw_e"])
                for row in rows
                if row["scope"] == "building"
                and _integer(row["step_index"]) == int(step)
            )
            for step in steps
        ]
    )
    community = np.array(
        [
            sum(
                _number(row["thermal_storage_electric_power_kw_e"])
                for row in rows
                if row["scope"] == "community"
                and _integer(row["step_index"]) == int(step)
            )
            for step in steps
        ]
    )

    figure, axis = plt.subplots(figsize=(13.2, 6.0), constrained_layout=True)
    axis.plot(steps, building, color=COLORS[0], label="Building group")
    axis.plot(steps, community, color=COLORS[1], label="Community group")
    axis.plot(
        steps,
        building + community,
        color="#333333",
        linewidth=2.2,
        label="System total",
    )
    _style_axis(
        axis,
        title="Aggregate Controllable Electric Power",
        xlabel="Evaluation hour",
        ylabel="Electric power (kW_e)",
    )
    axis.set_xlim(1, steps[-1])
    axis.set_ylim(bottom=0.0)
    axis.legend(loc="best")
    _save_figure(
        figure,
        output_directory,
        "evaluation/17_system_controllable_power.png",
        title="Aggregate Controllable Electric Power",
        data_sources=("evaluation/evaluation_agents.csv",),
        x_label="Evaluation hour",
        y_label="Electric power (kW_e)",
        description=(
            "Aggregates building HVAC and tank-heater power, community public "
            "tank-heater power, and the system controllable total. Battery "
            "charge and discharge are not included."
        ),
    )


def _comfort_limits() -> tuple[float, float]:
    lower = min(
        building["temperature_min"]
        for community in CITY_CONFIG["communities"].values()
        for building in community["buildings"].values()
    )
    upper = max(
        building["temperature_max"]
        for community in CITY_CONFIG["communities"].values()
        for building in community["buildings"].values()
    )
    return float(lower), float(upper)


def _plot_indoor_temperature(
    rows: list[dict[str, str]],
    output_directory: Path,
) -> None:
    steps, agent_ids, matrix = _evaluation_matrix(
        rows,
        "indoor_temperature_deg_c",
        "building",
    )
    labels = _evaluation_labels(rows)
    styles = _agent_style(agent_ids)
    lower, upper = _comfort_limits()
    figure, axis = plt.subplots(figsize=(13.2, 6.2), constrained_layout=True)
    axis.axhspan(lower, upper, color="#D6E9D6", alpha=0.55, label="Comfort band")
    for values, agent_id in zip(matrix, agent_ids):
        color, _ = styles[agent_id]
        axis.plot(steps, values, color=color, label=labels[agent_id])
    _style_axis(
        axis,
        title="Building Indoor Temperature",
        xlabel="Evaluation hour",
        ylabel="Indoor temperature (°C)",
    )
    axis.set_xlim(1, steps[-1])
    axis.legend(loc="best", ncols=2)
    _save_figure(
        figure,
        output_directory,
        "evaluation/18_indoor_temperature.png",
        title="Building Indoor Temperature",
        data_sources=("evaluation/evaluation_agents.csv",),
        x_label="Evaluation hour",
        y_label="Indoor temperature (°C)",
        description=(
            f"Shows hourly indoor temperature for six buildings. The shaded "
            f"comfort interval is {lower:g}–{upper:g} °C; the separate heatmap "
            "shows excursion hours."
        ),
    )


def _plot_comfort_heatmap(
    rows: list[dict[str, str]],
    output_directory: Path,
) -> None:
    steps, agent_ids, below = _evaluation_matrix(
        rows,
        "comfort_below_flag",
        "building",
    )
    _, _, above = _evaluation_matrix(rows, "comfort_above_flag", "building")
    labels = _evaluation_labels(rows)
    status = below.astype(int) * -1 + above.astype(int)
    cmap = ListedColormap(("#2A6F97", "#F7F7F7", "#B84A4A"))
    norm = BoundaryNorm((-1.5, -0.5, 0.5, 1.5), cmap.N)
    figure, axis = plt.subplots(figsize=(14.0, 4.9), constrained_layout=True)
    image = axis.imshow(
        status,
        aspect="auto",
        interpolation="nearest",
        cmap=cmap,
        norm=norm,
        extent=(steps[0] - 0.5, steps[-1] + 0.5, len(agent_ids) - 0.5, -0.5),
    )
    axis.set_yticks(
        range(len(agent_ids)),
        [labels[agent_id] for agent_id in agent_ids],
    )
    _style_axis(
        axis,
        title="Building Comfort Excursion Heatmap",
        xlabel="Evaluation hour",
        ylabel="Building",
    )
    colorbar = figure.colorbar(image, ax=axis, ticks=(-1, 0, 1), pad=0.01)
    colorbar.ax.set_yticklabels(("Below comfort", "Within comfort", "Above comfort"))
    _save_figure(
        figure,
        output_directory,
        "evaluation/19_comfort_excursion_heatmap.png",
        title="Building Comfort Excursion Heatmap",
        data_sources=("evaluation/evaluation_agents.csv",),
        x_label="Evaluation hour",
        y_label="Building",
        description=(
            "Shows below-comfort, within-comfort, and above-comfort states for "
            "each building and evaluation hour."
        ),
    )


def _plot_dhw_by_scope(
    rows: list[dict[str, str]],
    *,
    scope: str,
    output_directory: Path,
    relative_path: str,
) -> None:
    demand_steps, agent_ids, demand, labels = _agent_hourly_series(
        rows,
        scope=scope,
        field="dhw_demand_kwh_th",
    )
    _, _, supply, _ = _agent_hourly_series(
        rows,
        scope=scope,
        field="dhw_total_supply_kwh_th",
    )
    _, _, unmet, _ = _agent_hourly_series(
        rows,
        scope=scope,
        field="dhw_unmet_kwh_th",
    )
    styles = _agent_style(agent_ids)
    columns = 3
    row_count = (len(agent_ids) + columns - 1) // columns
    figure, axes = plt.subplots(
        row_count,
        columns,
        figsize=(15.0, 3.7 * row_count),
        constrained_layout=True,
        sharex=True,
        squeeze=False,
    )
    for axis, agent_id in zip(axes.flat, agent_ids):
        color, _ = styles[agent_id]
        axis.plot(
            demand_steps,
            demand[agent_id],
            color=color,
            linewidth=2.0,
            label="Demand",
        )
        axis.plot(
            demand_steps,
            supply[agent_id],
            color=COLORS[2],
            linestyle="--",
            label="Total supply",
        )
        axis.fill_between(
            demand_steps,
            0.0,
            unmet[agent_id],
            color=COLORS[4],
            alpha=0.25,
            label="Unmet demand",
        )
        _style_axis(
            axis,
            title=labels[agent_id],
            xlabel="Evaluation hour",
            ylabel="DHW energy (kWh_th/h)",
        )
        axis.set_xlim(1, demand_steps[-1])
        axis.set_ylim(bottom=0.0)
    axes.flat[0].legend(loc="best")
    for axis in axes.flat[len(agent_ids) :]:
        axis.set_visible(False)
    _save_figure(
        figure,
        output_directory,
        relative_path,
        title=f"{scope.title()} Domestic Hot Water Balance",
        data_sources=("evaluation/evaluation_agents.csv",),
        x_label="Evaluation hour",
        y_label="DHW energy per hour (kWh_th/h)",
        description=(
            f"Shows demand, total actual supply, and unmet demand for each "
            f"{scope} agent. Total supply already includes local and community "
            "supply and is not summed again."
        ),
    )


def _plot_pv_and_curtailment(
    rows: list[dict[str, str]],
    city_rows: list[dict[str, str]],
    output_directory: Path,
) -> None:
    building_steps, building_pv = _step_sum(
        rows,
        "pv_generation_kw",
        scope="building",
    )
    _, community_pv = _step_sum(
        rows,
        "pv_generation_kw",
        scope="community",
    )
    ordered_city = sorted(city_rows, key=lambda row: _integer(row["step_index"]))
    city_steps = np.array(
        [_integer(row["step_index"]) for row in ordered_city],
        dtype=int,
    )
    curtailment = np.array(
        [_number(row["curtailed_export_power_kw"]) for row in ordered_city]
    )

    figure, axes = plt.subplots(
        2,
        1,
        figsize=(13.2, 8.0),
        constrained_layout=True,
        sharex=True,
    )
    axes[0].plot(
        building_steps,
        building_pv,
        color=COLORS[0],
        label="Building PV",
    )
    axes[0].plot(
        building_steps,
        community_pv,
        color=COLORS[1],
        label="Community public PV",
    )
    axes[0].plot(
        building_steps,
        building_pv + community_pv,
        color="#333333",
        linewidth=2.2,
        label="System PV",
    )
    _style_axis(
        axes[0],
        title="Photovoltaic Generation",
        xlabel="Evaluation hour",
        ylabel="PV power (kW_e)",
    )
    axes[0].set_ylim(bottom=0.0)
    axes[0].legend(loc="best")

    axes[1].plot(
        city_steps,
        curtailment,
        color=COLORS[4],
        label="Curtailed export",
    )
    axes[1].fill_between(
        city_steps,
        0.0,
        curtailment,
        color=COLORS[4],
        alpha=0.25,
    )
    _style_axis(
        axes[1],
        title="City Curtailed Export Power",
        xlabel="Evaluation hour",
        ylabel="Curtailment power (kW_e)",
    )
    axes[1].set_ylim(bottom=0.0)
    axes[1].set_xlim(1, city_steps[-1])
    axes[1].legend(loc="best")
    _save_figure(
        figure,
        output_directory,
        "evaluation/22_pv_generation_and_curtailment.png",
        title="Photovoltaic Generation and Curtailed Export",
        data_sources=(
            "evaluation/evaluation_agents.csv",
            "evaluation/evaluation_city.csv",
        ),
        x_label="Evaluation hour",
        y_label="Electric power (kW_e)",
        description=(
            "Separates building PV, community public PV, system PV, and city "
            "curtailed export."
        ),
    )


def _plot_storage_series(
    rows: list[dict[str, str]],
    *,
    scope: str,
    field: str,
    output_directory: Path,
    relative_path: str,
    title: str,
    y_label: str,
    description: str,
) -> None:
    steps, agent_ids, matrix = _evaluation_matrix(rows, field, scope)
    labels = _evaluation_labels(rows)
    styles = _agent_style(agent_ids)
    figure, axis = plt.subplots(figsize=(13.2, 6.1), constrained_layout=True)
    for values, agent_id in zip(matrix, agent_ids):
        color, _ = styles[agent_id]
        axis.plot(steps, values, color=color, label=labels[agent_id])
    _style_axis(
        axis,
        title=title,
        xlabel="Evaluation hour",
        ylabel=y_label,
    )
    axis.set_xlim(1, steps[-1])
    axis.legend(loc="best", ncols=2)
    _save_figure(
        figure,
        output_directory,
        relative_path,
        title=title,
        data_sources=("evaluation/evaluation_agents.csv",),
        x_label="Evaluation hour",
        y_label=y_label,
        description=description,
    )


def _plot_tank_power(
    rows: list[dict[str, str]],
    *,
    scope: str,
    output_directory: Path,
    relative_path: str,
) -> None:
    steps, agent_ids, charge, labels = _agent_hourly_series(
        rows,
        scope=scope,
        field="tank_charge_power_kw_th",
    )
    _, _, discharge, _ = _agent_hourly_series(
        rows,
        scope=scope,
        field="tank_discharge_power_kw_th",
    )
    styles = _agent_style(agent_ids)
    columns = 3
    row_count = (len(agent_ids) + columns - 1) // columns
    figure, axes = plt.subplots(
        row_count,
        columns,
        figsize=(15.0, 3.8 * row_count),
        constrained_layout=True,
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    for axis, agent_id in zip(axes.flat, agent_ids):
        color, _ = styles[agent_id]
        axis.plot(
            steps,
            charge[agent_id],
            color=color,
            label="Charge",
        )
        axis.plot(
            steps,
            discharge[agent_id],
            color=COLORS[4],
            linestyle="--",
            label="Discharge",
        )
        _style_axis(
            axis,
            title=labels[agent_id],
            xlabel="Evaluation hour",
            ylabel="Thermal power (kW_th)",
        )
        axis.set_xlim(1, steps[-1])
        axis.set_ylim(bottom=0.0)
    axes.flat[0].legend(loc="best")
    for axis in axes.flat[len(agent_ids) :]:
        axis.set_visible(False)
    _save_figure(
        figure,
        output_directory,
        relative_path,
        title=f"{scope.title()} Thermal Storage Charge and Discharge",
        data_sources=("evaluation/evaluation_agents.csv",),
        x_label="Evaluation hour",
        y_label="Thermal power (kW_th)",
        description=(
            f"Shows actual charge and discharge thermal power for each {scope} "
            "thermal storage tank."
        ),
    )


def _plot_energy_statistics(
    rows: list[dict[str, str]],
    city_rows: list[dict[str, str]],
    summary: dict[str, Any],
    output_directory: Path,
) -> None:
    dt_hours = _number(summary["dt_hours"])
    electrical = {
        "Grid import": sum(_number(row["grid_import_energy_kwh"]) for row in city_rows),
        "PV generation": sum(_number(row["pv_generation_kwh"]) for row in rows),
        "Controllable equipment": sum(
            _number(row["controllable_electric_energy_kwh"]) for row in rows
        ),
        "Battery charge": sum(_number(row["battery_charge_power_kw"]) for row in rows)
        * dt_hours,
        "Battery discharge": sum(
            _number(row["battery_discharge_power_kw"]) for row in rows
        )
        * dt_hours,
        "Curtailed export": sum(
            _number(row["curtailed_energy_kwh"]) for row in city_rows
        ),
    }
    thermal = {
        "DHW demand": sum(_number(row["dhw_demand_kwh_th"]) for row in rows),
        "DHW total supply": sum(
            _number(row["dhw_total_supply_kwh_th"]) for row in rows
        ),
        "DHW unmet": sum(_number(row["dhw_unmet_kwh_th"]) for row in rows),
        "Tank charge": sum(_number(row["tank_charge_power_kw_th"]) for row in rows)
        * dt_hours,
        "Tank discharge": sum(
            _number(row["tank_discharge_power_kw_th"]) for row in rows
        )
        * dt_hours,
    }

    figure, axes = plt.subplots(
        1,
        2,
        figsize=(15.0, 6.8),
        constrained_layout=True,
    )
    for axis, values, color, title, unit in (
        (axes[0], electrical, COLORS[0], "Electrical quantities", "kWh_e"),
        (axes[1], thermal, COLORS[1], "Thermal quantities", "kWh_th"),
    ):
        positions = np.arange(len(values))
        axis.barh(positions, list(values.values()), color=color, alpha=0.85)
        axis.set_yticks(positions, list(values))
        axis.invert_yaxis()
        _style_axis(
            axis,
            title=title,
            xlabel=f"168-hour energy ({unit})",
            ylabel="Quantity",
        )
        for position, value in zip(positions, values.values()):
            axis.text(value, position, f" {value:,.1f}", va="center", fontsize=8.5)
    _save_figure(
        figure,
        output_directory,
        "evaluation/31_energy_statistics.png",
        title="Electrical and Thermal Energy Statistics",
        data_sources=(
            "evaluation/evaluation_agents.csv",
            "evaluation/evaluation_city.csv",
            "evaluation/evaluation_summary.json",
        ),
        x_label="168-hour energy (kWh_e or kWh_th)",
        y_label="Quantity",
        description=(
            "Reports electrical and thermal quantities on separate axes. "
            "Battery charge/discharge and tank charge/discharge are transfer "
            "quantities and are not presented as a physically additive balance."
        ),
    )


def _generate_evaluation_plots(run_directory: Path, plot_directory: Path) -> None:
    evaluation_directory = run_directory / "evaluation"
    agent_rows = _read_csv(evaluation_directory / "evaluation_agents.csv")
    city_rows = _read_csv(evaluation_directory / "evaluation_city.csv")
    summary = json.loads(
        (evaluation_directory / "evaluation_summary.json").read_text(encoding="utf-8")
    )

    _plot_evaluation_agent_totals(agent_rows, plot_directory)
    _plot_evaluation_hourly_cost(
        agent_rows,
        scope="building",
        output_directory=plot_directory,
        relative_path="evaluation/12_building_agent_hourly_cost.png",
    )
    _plot_evaluation_hourly_cost(
        agent_rows,
        scope="community",
        output_directory=plot_directory,
        relative_path="evaluation/13_community_agent_hourly_cost.png",
    )
    _plot_grid_import(city_rows, summary, plot_directory)
    _plot_building_controllable_power(agent_rows, plot_directory)
    _plot_community_controllable_power(agent_rows, plot_directory)
    _plot_system_controllable_power(agent_rows, plot_directory)
    _plot_indoor_temperature(agent_rows, plot_directory)
    _plot_comfort_heatmap(agent_rows, plot_directory)
    _plot_dhw_by_scope(
        agent_rows,
        scope="building",
        output_directory=plot_directory,
        relative_path="evaluation/20_building_dhw_balance.png",
    )
    _plot_dhw_by_scope(
        agent_rows,
        scope="community",
        output_directory=plot_directory,
        relative_path="evaluation/21_community_dhw_balance.png",
    )
    _plot_pv_and_curtailment(agent_rows, city_rows, plot_directory)
    _plot_storage_series(
        agent_rows,
        scope="building",
        field="battery_soc_fraction",
        output_directory=plot_directory,
        relative_path="evaluation/23_building_battery_soc.png",
        title="Building Battery SOC",
        y_label="Battery SOC (fraction)",
        description="Shows hourly state of charge for all six building batteries.",
    )
    _plot_storage_series(
        agent_rows,
        scope="community",
        field="battery_soc_fraction",
        output_directory=plot_directory,
        relative_path="evaluation/24_community_battery_soc.png",
        title="Community Public Battery SOC",
        y_label="Battery SOC (fraction)",
        description="Shows hourly state of charge for the three community public batteries.",
    )
    _plot_storage_series(
        agent_rows,
        scope="building",
        field="tank_energy_ratio",
        output_directory=plot_directory,
        relative_path="evaluation/25_building_tank_energy_ratio.png",
        title="Building Thermal Storage Energy Ratio",
        y_label="Tank energy ratio (fraction)",
        description="Shows hourly usable thermal storage ratio for six building tanks.",
    )
    _plot_storage_series(
        agent_rows,
        scope="community",
        field="tank_energy_ratio",
        output_directory=plot_directory,
        relative_path="evaluation/26_community_tank_energy_ratio.png",
        title="Community Thermal Storage Energy Ratio",
        y_label="Tank energy ratio (fraction)",
        description="Shows hourly usable thermal storage ratio for the three public tanks.",
    )
    _plot_storage_series(
        agent_rows,
        scope="building",
        field="tank_temperature_deg_c",
        output_directory=plot_directory,
        relative_path="evaluation/27_building_tank_temperature.png",
        title="Building Thermal Storage Temperature",
        y_label="Tank temperature (°C)",
        description="Shows hourly temperature for six building thermal storage tanks.",
    )
    _plot_storage_series(
        agent_rows,
        scope="community",
        field="tank_temperature_deg_c",
        output_directory=plot_directory,
        relative_path="evaluation/28_community_tank_temperature.png",
        title="Community Thermal Storage Temperature",
        y_label="Tank temperature (°C)",
        description="Shows hourly temperature for the three public thermal storage tanks.",
    )
    _plot_tank_power(
        agent_rows,
        scope="building",
        output_directory=plot_directory,
        relative_path="evaluation/29_building_tank_power.png",
    )
    _plot_tank_power(
        agent_rows,
        scope="community",
        output_directory=plot_directory,
        relative_path="evaluation/30_community_tank_power.png",
    )
    _plot_energy_statistics(agent_rows, city_rows, summary, plot_directory)
    _write_checkpoint_header(run_directory, summary, plot_directory)


def _write_checkpoint_header(
    run_directory: Path,
    summary: dict[str, Any],
    plot_directory: Path,
) -> None:
    metadata = {
        "run_directory": str(run_directory.resolve()),
        "run_id": summary["run_id"],
        "checkpoint_episode": summary["checkpoint_episode"],
        "evaluation_seed": summary["evaluation_seed"],
        "evaluation_start_index": summary["evaluation_start_index"],
        "evaluation_steps": summary["evaluation_steps"],
        "evaluation_start_timestamp": summary["evaluation_start_timestamp"],
        "evaluation_end_timestamp": summary["evaluation_end_timestamp"],
    }
    (plot_directory / "run_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _write_figure_index(run_directory: Path, plot_directory: Path) -> None:
    index_path = plot_directory / "index.json"
    index_path.write_text(
        json.dumps(
            {
                "run_directory": str(run_directory.resolve()),
                "generated_at": datetime.now()
                .astimezone()
                .isoformat(timespec="seconds"),
                "figures": FIGURE_INDEX,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    lines = [
        "# MAPPO Experiment Figure Index",
        "",
        f"- Run directory: `{run_directory.resolve()}`",
        f"- Figure count: {len(FIGURE_INDEX)}",
        f"- Generated at: {datetime.now().astimezone().isoformat(timespec='seconds')}",
        "",
        "All figures use raw data saved by the completed MAPPO run. Training "
        "episode figures sample the final episode in each 20-episode display "
        "segment and calculate the 50-episode trailing mean from every raw "
        "episode. Update diagnostics use the final PPO update in each "
        "5-update display segment.",
        "",
        "| File | Title | Data source | X axis | Y axis | Purpose |",
        "|---|---|---|---|---|---|",
    ]
    for item in FIGURE_INDEX:
        sources = ", ".join(f"`{source}`" for source in item["data_sources"])
        lines.append(
            f"| `{item['file']}` | {item['title']} | {sources} | "
            f"{item['x_label']} | {item['y_label']} | {item['description']} |"
        )
    (plot_directory / "index.md").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )


def generate_all_plots(
    run_directory: str | Path,
    plot_directory: str | Path | None = None,
) -> list[dict[str, Any]]:
    run_path = Path(run_directory).resolve()
    plot_path = (
        run_path / "plots" if plot_directory is None else Path(plot_directory).resolve()
    )
    plot_path.mkdir(parents=True, exist_ok=True)
    FIGURE_INDEX.clear()
    _configure_style()
    _generate_training_plots(run_path, plot_path)
    _generate_evaluation_plots(run_path, plot_path)
    _write_figure_index(run_path, plot_path)
    return list(FIGURE_INDEX)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate all MAPPO training and evaluation figures."
    )
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--plot-dir")
    arguments = parser.parse_args()
    figures = generate_all_plots(arguments.run_dir, arguments.plot_dir)
    print(f"Generated {len(figures)} figures")
    plot_directory = (
        Path(arguments.run_dir).resolve() / "plots"
        if arguments.plot_dir is None
        else Path(arguments.plot_dir).resolve()
    )
    print(f"Figure index: {plot_directory / 'index.md'}")


if __name__ == "__main__":
    main()
