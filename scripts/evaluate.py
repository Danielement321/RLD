"""Run an Ouro evaluation task using the checkpoint's automatic inference mode."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import os

import torch


BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "4"))


# Few-shot examples and whether the task uses generation.
TASKS = {
    "arc_challenge": (25, False),
    "coqa": (0, True),
    "gsm8k_cot_zeroshot": (0, True),
    "hellaswag": (10, False),
    "ifeval": (0, True),
    "minerva_math500": (4, True),
    "mmlu": (0, False),
    "triviaqa": (5, True),
    "winogrande": (5, False),
    "xquad_en": (0, True),
}


def checkpoint_args(checkpoint, base_model):
    directory = Path(checkpoint)
    adapter_config = directory / "adapter_config.json"
    if base_model is not None or adapter_config.is_file():
        if base_model is None:
            base_model = json.loads(adapter_config.read_text(encoding="utf-8")).get("base_model_name_or_path")
            if not base_model or (Path(base_model).is_absolute() and not Path(base_model).is_dir()):
                raise ValueError("Provide the base checkpoint with --base-model")
        options = [f"pretrained={base_model}", f"peft={checkpoint}"]
        if (directory / "tokenizer_config.json").is_file():
            options.append(f"tokenizer={checkpoint}")
        return options
    return [f"pretrained={checkpoint}"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True, choices=TASKS)
    parser.add_argument("--model", required=True, help="Full checkpoint or LoRA adapter")
    parser.add_argument("--base-model", help="Base checkpoint for a LoRA adapter")
    parser.add_argument("--engine", choices=("auto", "hf", "ouro_fast"), default="auto")
    parser.add_argument(
        "--steps", type=int, default=16,
        help="Number of recurrent steps to run, using the final step for output",
    )
    parser.add_argument(
        "--batch-size", type=int, default=BATCH_SIZE,
        help="Batch size per evaluation worker (default: %(default)s)",
    )
    parser.add_argument("--num-fewshot", type=int)
    parser.add_argument("--limit", type=float)
    parser.add_argument("--max-gen-toks", type=int)
    parser.add_argument("--gen-kwargs", default="do_sample=False")
    parser.add_argument("--graph-max-capacity", type=int, default=2048)
    parser.add_argument("--main-process-port", type=int, default=29509)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--output-path", default="logs")
    parser.add_argument("--no-log-samples", action="store_true")
    parser.add_argument("--model-arg", action="append", default=[], help="Extra lm-eval model argument key=value")
    args, extra = parser.parse_known_args()
    if args.steps < 1 or args.batch_size < 1:
        parser.error("--steps and --batch-size must be positive")

    shots, is_generation = TASKS[args.task]
    try:
        options = checkpoint_args(args.model, args.base_model)
    except ValueError as exc:
        parser.error(str(exc))

    gpu_count = 0 if args.cpu else torch.cuda.device_count()
    dtype = "bfloat16" if gpu_count else "float32"
    options.extend(("trust_remote_code=True", f"dtype={dtype}"))
    entry = Path(__file__).resolve().with_name("ouro_fast_eval.py")
    launcher = [sys.executable]
    if not is_generation and gpu_count > 1:
        launcher += [
            "-m", "accelerate.commands.launch", "--multi_gpu",
            "--num_processes", str(gpu_count), "--main_process_port", str(args.main_process_port),
        ]
    backend = "ouro_hf"
    if is_generation and gpu_count > 1:
        backend = "ouro_fast_dp"
        worker = "hf" if args.engine == "hf" else "ouro_fast"
        options.extend((
            "dp_devices=" + ":".join(str(device) for device in range(gpu_count)),
            f"worker_backend={worker}", f"graph_max_capacity={args.graph_max_capacity}",
        ))
    elif is_generation and gpu_count == 1 and args.engine != "hf":
        backend = "ouro_fast"
        options.append(f"graph_max_capacity={args.graph_max_capacity}")
    exit_step = args.steps - 1
    model_args = options + args.model_arg + [f"total_ut_steps={args.steps}", f"early_exit_step={exit_step}"]
    command = launcher + [
        str(entry), "run", "--model", backend, "--model_args", ",".join(model_args),
        "--tasks", args.task, "--batch_size", str(args.batch_size),
        "--num_fewshot", str(shots if args.num_fewshot is None else args.num_fewshot),
        "--output_path", args.output_path,
    ]
    if gpu_count <= 1:
        command.extend(("--device", "cuda:0" if gpu_count else "cpu"))
    if is_generation:
        generation = ",".join(filter(None, (args.gen_kwargs, f"exit_at_step={exit_step}")))
        if args.max_gen_toks is not None:
            generation += f",max_gen_toks={args.max_gen_toks}"
        command.extend(("--gen_kwargs", generation))
    if args.limit is not None:
        command.extend(("--limit", format(args.limit, "g")))
    if not args.no_log_samples:
        command.append("--log_samples")
    return subprocess.call(command + extra)


if __name__ == "__main__":
    raise SystemExit(main())
