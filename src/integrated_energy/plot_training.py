"""Generate static MAPPO training figures from a run's CSV logs."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


EPISODES_PER_RECORD = 8
TRAINING_FIGURE_FILES = (
    "01_rewards.png",
    "02_all_agent_cost.png",
    "03_cost_components.png",
    "04_dhw_metrics.png",
    "05_grid_metrics.png",
    "06_battery_actions.png",
    "07_actor_losses.png",
    "08_critic_mse.png",
    "09_ppo_diagnostics.png",
)


def _read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as csv_file:
        return list(csv.DictReader(csv_file))


def _values(rows: list[dict[str, str]], field: str) -> list[float]:
    return [float(row[field]) for row in rows]


def _batch_means(values: list[float], batch_size: int) -> list[float]:
    means = []
    for start in range(0, len(values), batch_size):
        chunk = values[start : start + batch_size]
        means.append(sum(chunk) / len(chunk))
    return means


def _plot_episode_series(
    ax,
    rows: list[dict[str, str]],
    fields: tuple[tuple[str, str], ...],
    *,
    ylabel: str,
) -> None:
    record_count = len(
        _batch_means(_values(rows, "building_reward_total"), EPISODES_PER_RECORD)
    )
    batches = list(range(1, record_count + 1))
    for field, label in fields:
        ax.plot(
            batches,
            _batch_means(_values(rows, field), EPISODES_PER_RECORD),
            marker="o",
            markersize=3,
            linewidth=1.5,
            alpha=0.9,
            label=label,
        )
    ax.set_xlabel(f"Training batch ({EPISODES_PER_RECORD} episodes)")
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3)
    ax.legend()


def _save_figure(fig, output_directory: Path, file_name: str) -> None:
    fig.tight_layout()
    fig.savefig(output_directory / file_name, dpi=180)
    plt.close(fig)


def generate_training_figures(
    run_directory: str | Path,
    output_directory: str | Path | None = None,
) -> list[Path]:
    run_directory = Path(run_directory)
    output_directory = (
        run_directory / "figures"
        if output_directory is None
        else Path(output_directory)
    )
    output_directory.mkdir(parents=True, exist_ok=True)
    for old_figure in output_directory.glob("*.png"):
        old_figure.unlink()

    episodes = _read_rows(run_directory / "logs" / "episodes.csv")
    updates = _read_rows(run_directory / "logs" / "updates.csv")
    generated = []

    fig, ax = plt.subplots(figsize=(11, 5))
    _plot_episode_series(
        ax,
        episodes,
        (
            ("building_reward_total", "Building reward"),
            ("community_reward_total", "Community reward"),
        ),
        ylabel="Episode reward",
    )
    ax.set_title("MAPPO Agent Rewards")
    _save_figure(fig, output_directory, "01_rewards.png")
    generated.append(output_directory / "01_rewards.png")

    fig, ax = plt.subplots(figsize=(11, 5))
    _plot_episode_series(
        ax,
        episodes,
        (("all_agent_total_cost", "All-agent cost"),),
        ylabel="Cost",
    )
    ax.set_title("MAPPO All-Agent Training Cost")
    _save_figure(fig, output_directory, "02_all_agent_cost.png")
    generated.append(output_directory / "02_all_agent_cost.png")

    fig, ax = plt.subplots(figsize=(11, 5))
    _plot_episode_series(
        ax,
        episodes,
        (
            ("building_electricity_cost", "Grid import share"),
            ("building_dhw_unmet_cost", "DHW unmet"),
            ("building_dhw_excess_cost", "DHW excess"),
            ("building_comfort_cost", "Comfort"),
        ),
        ylabel="Cost",
    )
    ax.set_title("Building Cost Components")
    _save_figure(fig, output_directory, "03_cost_components.png")
    generated.append(output_directory / "03_cost_components.png")

    fig, ax = plt.subplots(figsize=(11, 5))
    _plot_episode_series(
        ax,
        episodes,
        (
            ("dhw_demand_kwh_th", "DHW demand"),
            ("dhw_supplied_kwh_th", "DHW supplied"),
            ("dhw_unmet_kwh_th", "DHW unmet"),
            ("dhw_excess_kwh_th", "DHW excess"),
        ),
        ylabel="Energy (kWh_th)",
    )
    ax.set_title("Domestic Hot Water Metrics")
    _save_figure(fig, output_directory, "04_dhw_metrics.png")
    generated.append(output_directory / "04_dhw_metrics.png")

    fig, ax = plt.subplots(figsize=(11, 5))
    _plot_episode_series(
        ax,
        episodes,
        (
            ("grid_import_kwh", "Grid import"),
        ),
        ylabel="Energy (kWh)",
    )
    ax.set_title("Grid Energy Metrics")
    _save_figure(fig, output_directory, "05_grid_metrics.png")
    generated.append(output_directory / "05_grid_metrics.png")

    fig, ax = plt.subplots(figsize=(11, 5))
    _plot_episode_series(
        ax,
        episodes,
        (
            ("building_battery_action_mean", "Building mean"),
            ("building_battery_action_std", "Building std"),
            ("community_battery_action_mean", "Community mean"),
            ("community_battery_action_std", "Community std"),
        ),
        ylabel="Continuous battery action",
    )
    ax.set_title("Battery Continuous Actions")
    _save_figure(fig, output_directory, "06_battery_actions.png")
    generated.append(output_directory / "06_battery_actions.png")

    update_numbers = [int(row["update"]) for row in updates]
    fig, ax = plt.subplots(figsize=(10, 5))
    for field, label in (
        ("building_actor_loss", "Building actor"),
        ("community_actor_loss", "Community actor"),
    ):
        ax.plot(update_numbers, _values(updates, field), marker="o", label=label)
    ax.set_xlabel("PPO update")
    ax.set_ylabel("Actor loss")
    ax.set_title("Actor Losses")
    ax.grid(True, alpha=0.3)
    ax.legend()
    _save_figure(fig, output_directory, "07_actor_losses.png")
    generated.append(output_directory / "07_actor_losses.png")

    fig, ax = plt.subplots(figsize=(10, 5))
    for field, label in (
        ("building_critic_mse", "Building critic"),
        ("community_critic_mse", "Community critic"),
    ):
        ax.plot(update_numbers, _values(updates, field), marker="o", label=label)
    ax.set_xlabel("PPO update")
    ax.set_ylabel("MSE")
    ax.set_title("Critic Training Error")
    ax.grid(True, alpha=0.3)
    ax.legend()
    _save_figure(fig, output_directory, "08_critic_mse.png")
    generated.append(output_directory / "08_critic_mse.png")

    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    for field, label in (
        ("building_approximate_kl", "Building"),
        ("community_approximate_kl", "Community"),
    ):
        axes[0].plot(update_numbers, _values(updates, field), marker="o", label=label)
    axes[0].set_ylabel("Approximate KL")
    axes[0].set_title("PPO KL")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()
    for field, label in (
        ("building_clip_fraction", "Building"),
        ("community_clip_fraction", "Community"),
    ):
        axes[1].plot(update_numbers, _values(updates, field), marker="o", label=label)
    axes[1].set_xlabel("PPO update")
    axes[1].set_ylabel("Clip fraction")
    axes[1].set_title("PPO Clip Fraction")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()
    _save_figure(fig, output_directory, "09_ppo_diagnostics.png")
    generated.append(output_directory / "09_ppo_diagnostics.png")

    return generated


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate PNG figures from MAPPO training CSV logs."
    )
    parser.add_argument("run_directory")
    parser.add_argument("--output-dir")
    arguments = parser.parse_args()
    generated = generate_training_figures(
        arguments.run_directory,
        arguments.output_dir,
    )
    for path in generated:
        print(path)


if __name__ == "__main__":
    main()
