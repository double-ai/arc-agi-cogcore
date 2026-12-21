import argparse
import importlib
import json
import sys
from pathlib import Path

import torch

from arc.decode import Model
from arc.solve import pass_at_2, solve


def load_model(directory: Path, device: torch.device) -> Model:
    sys.path.insert(0, str(directory))
    return importlib.import_module("model").load(directory, device)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("tasks", type=Path)
    parser.add_argument("--views", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    arguments = parser.parse_args()
    device = torch.device(arguments.device)
    tasks = {path.stem: json.loads(path.read_text()) for path in sorted(arguments.tasks.glob("*.json"))}
    attempts = solve(load_model(arguments.model, device), tasks, device, arguments.views, arguments.batch_size)
    print(f"pass@2: {100 * pass_at_2(tasks, attempts):.2f}% of {len(tasks)} tasks")


if __name__ == "__main__":
    main()
