"""Command-line entry point for MAPPO training and checkpoint resume."""

import argparse
from pathlib import Path

from .marl.checkpoint import load_checkpoint
from .marl.data import MAPPODataSet
from .marl.trainer import MAPPOTrainer, TrainingConfig


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the MAPPO scheduler")
    parser.add_argument("--data", default="data")
    parser.add_argument("--resume")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--total-episodes", type=int, default=2000)
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default=None,
    )
    parser.add_argument("--output-root", default="outputs")
    arguments = parser.parse_args()

    dataset = MAPPODataSet.from_csv_directory(arguments.data)
    if arguments.resume is not None:
        resume_path = Path(arguments.resume)
        checkpoint = load_checkpoint(resume_path)
        config = TrainingConfig.from_dict(checkpoint["training_config"])
        run_directory = resume_path.parent.parent
    else:
        config = TrainingConfig(
            data_path=arguments.data,
            seed=arguments.seed,
            total_episodes=arguments.total_episodes,
            output_root=arguments.output_root,
        )
        run_directory = None
    if arguments.device is not None:
        config = TrainingConfig(
            **{
                **config.to_dict(),
                "device": arguments.device,
            }
        )
    trainer = MAPPOTrainer(
        dataset,
        config,
        run_directory=run_directory,
        resume_checkpoint=arguments.resume,
    )
    trainer.train()


if __name__ == "__main__":
    main()
