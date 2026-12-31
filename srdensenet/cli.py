# Copyright Larry. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 (the "License");
#   you may not use this file except in compliance with the License.
#   You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
import argparse
import json
import os
from pathlib import Path

from .utils.files import MODEL_NAME, WEIGHTS, download_weights


def main(argv: list[str] | None = None) -> None:
    """Parse commands without importing PyTorch or TensorBoard for help.

    Args:
        argv (list[str] | None, optional): Command arguments without the executable. Defaults to the process arguments.
    """
    parser = argparse.ArgumentParser(prog="srdensenet", description="Image super-resolution with SRDenseNet in PyTorch")
    commands = parser.add_subparsers(dest="task", required=True)
    download = commands.add_parser("download", help="Download and verify pretrained models")
    download.add_argument("model", choices=[MODEL_NAME, "all"], help="Pretrained model name")
    training = commands.add_parser("train", help="Train or resume a model")
    evaluation = commands.add_parser("evaluate", help="Score paired LR and GT images")
    prediction = commands.add_parser("predict", help="Upscale a file or image directory")
    for command in (training, evaluation, prediction):
        command.add_argument("--device", default="auto", help="auto, cpu or a CUDA device such as cuda:0")
    for command in (training, evaluation):
        command.add_argument("--config", type=Path, default=Path("srdensenet-x4"), help="Built-in recipe name or YAML path")
    training.add_argument("--output", type=Path, default=Path("results/train"), help="Root for new run directories")
    start = training.add_mutually_exclusive_group()
    start.add_argument("--resume", type=Path, help="Continue a run from last.pt")
    start.add_argument("--initial-weights", type=Path, help="Start a new run from pretrained weights")
    for command in (evaluation, prediction):
        command.add_argument("--weights", type=Path, default=WEIGHTS, help="Model weights (default: srdensenet-x4.pt)")
    evaluation.add_argument("--datasets", nargs="+", help="Benchmark names, Hub IDs or local Parquet snapshots")
    evaluation.add_argument(
        "--paper", action="store_true", default=None, help="Generate aligned pairs and quantize predictions for integer scales too"
    )
    evaluation.add_argument("--output", type=Path, help="Save the predictions used for evaluation")
    prediction.add_argument("--input", type=Path, required=True, help="Source file or directory")
    prediction.add_argument("--output", type=Path, required=True, help="Destination file or directory")
    prediction.add_argument("--batch-size", type=int, default=1, help="Maximum folder batch size")
    prediction.add_argument("--tile-size", type=int, help="LR tile size")
    prediction.add_argument("--tile-overlap", type=int, help="LR context per edge (default: receptive-field radius)")
    args = parser.parse_args(argv)
    if args.task == "download":
        for model in (MODEL_NAME,) if args.model == "all" else (args.model,):
            print(download_weights(model))
    elif args.task == "train":
        from .engine.trainer import train

        run = train(args.config, device=args.device, output=args.output, resume=args.resume, initial_weights=args.initial_weights)
        if int(os.environ.get("RANK", "0")) == 0:
            print(run)
    elif args.task == "evaluate":
        from .engine.evaluator import evaluate

        scores = evaluate(
            args.config,
            weights=args.weights,
            device=args.device,
            output=args.output,
            datasets=args.datasets,
            paper=args.paper,
        )
        print(json.dumps(scores, indent=2))
    else:
        from .engine.predictor import Predictor

        predictor = Predictor(
            args.weights,
            args.device,
            batch_size=args.batch_size,
            tile_size=args.tile_size,
            tile_overlap=args.tile_overlap,
        )
        predictor.predict(args.input, args.output)
        print(args.output)
