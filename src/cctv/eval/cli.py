from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from cctv.config.agent_yaml import load_agent_config
from cctv.config.models import AgentConfig, PreprocessingConfig
from cctv.eval.charts import CANONICAL_MODEL_ORDER, ChartsUnavailable, write_charts
from cctv.eval.report import write_grading_sheet
from cctv.eval.runner import (
    default_output_dir,
    list_run_dirs,
    open_eval_run,
    resolve_run_dir,
    run_eval,
)
from cctv.utils.paths import project_root


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Run each question across all enabled models at medium verbosity. "
            "GPT-6.1 Terra also runs low and high verbosity (at default reasoning) "
            "and low and high reasoning (at medium verbosity)."
        ),
    )
    parser.add_argument("--model", help="Catalog model id. Default: every enabled model.")
    parser.add_argument(
        "--workers",
        type=int,
        default=8,
        help="Maximum concurrent evaluation cases. Default: 8. Screenshots run sequentially.",
    )
    parser.add_argument(
        "--verbosity",
        help="One verbosity level for every model that allows it. Default: medium.",
    )
    parser.add_argument("--question", help="Question id from configs/eval_questions.yaml.")
    parser.add_argument(
        "--run",
        help="Continue this run id (for example 2026-11-17T113445). Default: start a new run.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Replace finished questions in the run given by --run.",
    )
    parser.add_argument(
        "--screenshot",
        action="store_true",
        help="Also save a UI screenshot. Needs make up, and asks the question again in the browser.",
    )
    parser.add_argument(
        "--compare-conditions",
        action="store_true",
        help=(
            "Run three fresh evals: baseline (tools-off, raw frames), "
            "external tools enabled (tools-on, raw frames), and photometric preprocessing "
            "with tools enabled (preproc-on: bilateral denoise + CLAHE, tools on)."
        ),
    )
    parser.add_argument(
        "--compare-tools",
        action="store_true",
        help=(
            "Run two fresh evals with raw frames: internet and weather both disabled, "
            "then both enabled. Each condition gets its own run folder."
        ),
    )
    parser.add_argument(
        "--compare-preprocessing",
        action="store_true",
        help=(
            "Run two fresh evals with external tools enabled: raw frames (tools-on), "
            "then bilateral denoise + CLAHE enabled (preproc-on)."
        ),
    )
    parser.add_argument(
        "--report",
        action="store_true",
        help="Rewrite grading.csv for one run. Default: the latest run. No model calls.",
    )
    parser.add_argument(
        "--charts",
        action="store_true",
        help=(
            "Write PNG charts and summary.csv into charts/ in one run folder "
            "(default: the latest; see --run). No model calls."
        ),
    )
    parser.add_argument(
        "--all-runs",
        action="store_true",
        help="With --charts: pool every run and write to outputs/charts/ instead.",
    )
    args = parser.parse_args(argv)
    root = default_output_dir()
    if args.workers < 1:
        print("--workers must be at least 1.", file=sys.stderr)
        return 2
    if args.all_runs and not args.charts:
        print("--all-runs only applies together with --charts.", file=sys.stderr)
        return 2
    if args.charts and args.report:
        print("--charts and --report cannot be combined.", file=sys.stderr)
        return 2
    compare_flags = [
        flag
        for flag, active in (
            ("--compare-conditions", args.compare_conditions),
            ("--compare-tools", args.compare_tools),
            ("--compare-preprocessing", args.compare_preprocessing),
        )
        if active
    ]
    if len(compare_flags) > 1:
        print(
            f"{' and '.join(compare_flags)} cannot be combined.",
            file=sys.stderr,
        )
        return 2
    if compare_flags and (
        args.run or args.force or args.screenshot or args.report or args.charts or args.all_runs
    ):
        print(
            f"{compare_flags[0]} starts fresh runs and cannot be combined with "
            "--run, --force, --screenshot, --report, or --charts.",
            file=sys.stderr,
        )
        return 2
    if args.charts:
        return _write_charts(root, run_id=args.run, all_runs=args.all_runs)
    if args.report:
        try:
            run_path = resolve_run_dir(root, args.run)
        except ValueError as exc:
            print(str(exc), file=sys.stderr)
            return 2
        path, rows, skipped = write_grading_sheet(run_path)
        skipped_note = f", {skipped} unreadable skipped" if skipped else ""
        print(f"{_display(path)}: {rows} rows{skipped_note}")
        return 0
    if args.compare_conditions:
        return _run_condition_sweep(args, root, conditions=("tools-off", "tools-on", "preproc-on"))
    if args.compare_tools:
        return _run_condition_sweep(args, root, conditions=("tools-off", "tools-on"))
    if args.compare_preprocessing:
        return _run_condition_sweep(args, root, conditions=("tools-on", "preproc-on"))
    try:
        run_path = open_eval_run(
            root,
            run_id=args.run,
            model=args.model,
            verbosity=args.verbosity,
            question=args.question,
        )
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    print(f"run {_display(run_path)}", flush=True)
    run_config = _config_for_run(run_path) if args.run is not None else None
    try:
        summary = run_eval(
            output_dir=run_path,
            model=args.model,
            verbosity=args.verbosity,
            question=args.question,
            force=args.force,
            screenshot=args.screenshot,
            workers=args.workers,
            config=run_config,
        )
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    print(
        f"{_display(run_path)}: {summary.completed} completed, "
        f"{summary.skipped} skipped, {summary.failures} failed",
        flush=True,
    )
    return 1 if summary.failures else 0


def _config_for_run(run_path: Path) -> AgentConfig | None:
    meta_path = run_path / "run.json"
    try:
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(metadata, dict):
        return None
    saved_tools = metadata.get("tools")
    saved_preproc = metadata.get("preprocessing")
    if not isinstance(saved_tools, dict) and not isinstance(saved_preproc, dict):
        return None
    config = load_agent_config()
    updates: dict[str, object] = {}
    if isinstance(saved_tools, dict):
        tools = config.tools.model_copy(update=saved_tools)
        print(f"using saved tools from run.json: {tools.model_dump()}", flush=True)
        updates["tools"] = tools
    if isinstance(saved_preproc, dict):
        preproc = config.preprocessing.model_copy(update=saved_preproc)
        print(f"using saved preprocessing from run.json: {preproc.model_dump()}", flush=True)
        updates["preprocessing"] = preproc
    return config.model_copy(update=updates)


EVAL_PREPROCESSING_PRESET = PreprocessingConfig(denoise=True, clahe=True, sharpen=False)
RAW_PREPROCESSING_PRESET = PreprocessingConfig(denoise=False, clahe=False, sharpen=False)


def _condition_overrides(
    config: AgentConfig,
    condition: str,
) -> tuple[AgentConfig, dict[str, object]]:
    if condition == "tools-off":
        tools = config.tools.model_copy(update={"internet": False, "weather": False})
        preprocessing = RAW_PREPROCESSING_PRESET
    elif condition == "tools-on":
        tools = config.tools.model_copy(update={"internet": True, "weather": True})
        preprocessing = RAW_PREPROCESSING_PRESET
    elif condition == "preproc-on":
        tools = config.tools.model_copy(update={"internet": True, "weather": True})
        preprocessing = EVAL_PREPROCESSING_PRESET
    else:
        raise ValueError(f"Unsupported evaluation condition: {condition}")

    run_config = config.model_copy(update={"tools": tools, "preprocessing": preprocessing})
    run_metadata: dict[str, object] = {
        "tool_condition": condition,
        "tools": tools.model_dump(),
        "preprocessing": preprocessing.model_dump(),
    }
    return run_config, run_metadata


def _run_condition_sweep(
    args: argparse.Namespace,
    root: Path,
    *,
    conditions: tuple[str, ...],
) -> int:
    config = load_agent_config()
    total_failures = 0
    for condition in conditions:
        run_config, run_metadata = _condition_overrides(config, condition)
        try:
            run_path = open_eval_run(
                root,
                model=args.model,
                verbosity=args.verbosity,
                question=args.question,
                config=run_config,
                run_metadata=run_metadata,
            )
            print(f"{condition} run {_display(run_path)}", flush=True)
            summary = run_eval(
                output_dir=run_path,
                model=args.model,
                verbosity=args.verbosity,
                question=args.question,
                workers=args.workers,
                config=run_config,
            )
        except ValueError as exc:
            print(str(exc), file=sys.stderr)
            return 2
        print(
            f"{_display(run_path)}: {summary.completed} completed, "
            f"{summary.skipped} skipped, {summary.failures} failed",
            flush=True,
        )
        total_failures += summary.failures
    return 1 if total_failures else 0


def _write_charts(root: Path, *, run_id: str | None, all_runs: bool) -> int:
    if all_runs and run_id is not None:
        print("--all-runs pools every run, so it cannot be combined with --run.", file=sys.stderr)
        return 2
    try:
        if all_runs:
            run_paths = list_run_dirs(root)
            if not run_paths:
                raise ValueError(f"No eval runs in {root}")
            # Outside end_to_end_eval/: a folder there that is not a run id looks like old results.
            out_dir = root.parent / "charts"
        else:
            run_paths = [resolve_run_dir(root, run_id)]
            out_dir = run_paths[0] / "charts"
        catalog_ids = [model.id for model in load_agent_config().models]
        ordered_ids = list(
            dict.fromkeys([*CANONICAL_MODEL_ORDER, *catalog_ids])
        )
        written = write_charts(
            run_paths,
            out_dir,
            model_order=ordered_ids,
        )
    except (ChartsUnavailable, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    scope = f"{len(run_paths)} runs" if all_runs else run_paths[0].name
    print(f"{_display(out_dir)}: {len(written)} files from {scope}")
    return 0


def _display(path: Path) -> str:
    try:
        return path.resolve().relative_to(project_root().resolve()).as_posix()
    except ValueError:
        return path.as_posix()


if __name__ == "__main__":
    raise SystemExit(main())
