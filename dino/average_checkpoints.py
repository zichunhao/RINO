"""Average the per-epoch checkpoints of a finished pretraining run (SWA).

``dino_train.py`` does this at the end of training when ``training.swa.enable`` is true.
Use this script for runs trained without it, or for another range of epochs. It also works
for ``jetclr_train.py`` runs.

Usage:
    python dino/average_checkpoints.py -c configs/dino/rino.yaml --first-epoch 30 --last-epoch 99
    # -> experiments/rino/checkpoints/model_checkpoint_swa.pt
"""

import argparse

import yaml

from utils.logger import LOGGER
from utils.swa import save_averaged_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "-c", "--config", type=str, required=True, help="Pretraining config of the run"
    )
    parser.add_argument("--first-epoch", type=int, required=True)
    parser.add_argument(
        "--last-epoch", type=int, required=True, help="Included in the average"
    )
    args = parser.parse_args()
    if args.first_epoch > args.last_epoch:
        parser.error("--first-epoch must not be larger than --last-epoch")

    with open(args.config) as f:
        config = yaml.safe_load(f)
    path = save_averaged_checkpoint(config, args.first_epoch, args.last_epoch)
    LOGGER.info(
        f"Average of epochs {args.first_epoch}-{args.last_epoch} saved to {path}"
    )


if __name__ == "__main__":
    main()
