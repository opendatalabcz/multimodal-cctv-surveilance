"""Create accuracy comparisons and confusion matrices from evaluation reports."""

from __future__ import annotations

import argparse
import colorsys
import json
import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, to_hex, to_rgb

from eval.prompt import PROMPT_LEVELS
from eval.scoring import STATES

STATE_TITLES = {
    "parked": "Parked",
    "tunnel_attached": "Tunnel attached",
    "doors_open": "Door(s) open",
}
STATE_CMAPS = {
    "all": "Blues",
    "parked": "Greens",
    "tunnel_attached": "Purples",
    "doors_open": "Reds",
}
MODEL_FAMILY_COLORS = {
    "gpt": "#10A37F",
    "qwen": "#00A8E0",
    "gemma": "#8E44AD",
}
MODEL_FAMILY_CMAPS = {
    family: LinearSegmentedColormap.from_list(f"{family}_matrix", ["#FFFFFF", color])
    for family, color in MODEL_FAMILY_COLORS.items()
}
SMALL_MODEL_RELEASE_DATES = {
    "gpt-4o": date(2024, 5, 13),
    "gpt-5.6-luna": date(2026, 7, 9),
    "gpt-6-luna": date(2026, 9, 22),
}
SMALL_MODELS_BY_AGE = tuple(
    sorted(SMALL_MODEL_RELEASE_DATES, key=SMALL_MODEL_RELEASE_DATES.__getitem__)
)
GPT6_SIZE_PROXY_ORDER = (
    "gpt-6-luna",
    "gpt-6.1-terra",
    "gpt-6.2-sol",
    "gpt-6-astra",
)
ACCURACY_METRICS = (
    ("Exact match", None),
    ("Parked accuracy", "parked"),
    ("Tunnel attached accuracy", "tunnel_attached"),
    ("Door(s) open accuracy", "doors_open"),
)

ConfusionMatrix = tuple[tuple[int, int], tuple[int, int]]


@dataclass(frozen=True)
class Report:
    path: Path
    interval_seconds: int
    prompt_level: int
    model_level: str
    models: dict[str, dict[str, Any]]


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def load_reports(reports_dir: Path) -> list[Report]:
    paths = sorted(reports_dir.glob("report_level*_*.json"))
    if not paths:
        raise FileNotFoundError(f"No report_level*_*.json files found in {reports_dir}")

    reports = []
    for path in paths:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Could not read report {path}: {exc}") from exc
        if not isinstance(data, dict):
            raise ValueError(f"Report {path} must contain a JSON object")

        interval = _report_integer(data, "interval_seconds", path)
        level = _report_integer(data, "prompt_level", path)
        model_level = data.get("model_level")
        models = data.get("models")
        if interval <= 0:
            raise ValueError(f"Report {path} has a non-positive interval_seconds")
        if level not in PROMPT_LEVELS:
            raise ValueError(f"Report {path} has an unsupported prompt_level: {level}")
        if not isinstance(model_level, str) or not model_level:
            raise ValueError(f"Report {path} is missing a valid model_level")
        if not isinstance(models, dict) or not all(isinstance(name, str) for name in models):
            raise ValueError(f"Report {path} is missing a valid models object")
        reports.append(
            Report(
                path=path,
                interval_seconds=interval,
                prompt_level=level,
                model_level=model_level,
                models=models,
            )
        )
    return reports


def resolve_reports_dir(reports_root: Path) -> Path:
    run_dirs = [
        path
        for path in reports_root.iterdir()
        if path.is_dir() and any(path.glob("report_level*_*.json"))
    ] if reports_root.exists() else []
    if run_dirs:
        return max(
            run_dirs,
            key=lambda path: (path / "run.json").stat().st_mtime_ns
            if (path / "run.json").exists()
            else path.stat().st_mtime_ns,
        )
    return reports_root


def _report_integer(data: dict[str, Any], key: str, path: Path) -> int:
    value = data.get(key)
    if type(value) is not int:
        raise ValueError(f"Report {path} is missing a valid {key}")
    return value


def _slug(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", value).strip("-") or "unnamed"


def _model_family(model: str) -> str | None:
    model_name = model.lower().rsplit("/", 1)[-1]
    for family in MODEL_FAMILY_COLORS:
        suffix = model_name[len(family) :] if model_name.startswith(family) else ""
        if suffix and (suffix[0] == "-" or suffix[0].isdigit()):
            return family
    return None


def _ordered_shade_colors(
    models: list[str],
    order: tuple[str, ...],
    base_color: str,
) -> dict[str, str]:
    positions = {model: index for index, model in enumerate(order)}
    hue, saturation, _ = colorsys.rgb_to_hsv(*to_rgb(base_color))
    denominator = max(1, len(order) - 1)
    return {
        model: to_hex(
            colorsys.hsv_to_rgb(
                hue,
                saturation,
                0.78 - 0.5 * positions[model] / denominator,
            )
        )
        for model in models
    }


def _accuracy_legend_label(model: str, variant: str) -> str:
    if variant == "_small_by_age":
        return f"{model} ({SMALL_MODEL_RELEASE_DATES[model]:%Y-%m-%d})"
    if variant == "_gpt6_by_size":
        rank = GPT6_SIZE_PROXY_ORDER.index(model) + 1
        return f"{model} (tier {rank})"
    return model


def _confusion_cmap(model: str, matrix_name: str) -> str | LinearSegmentedColormap:
    family = _model_family(model)
    return MODEL_FAMILY_CMAPS[family] if family else STATE_CMAPS[matrix_name]


def create_accuracy_plots(reports: list[Report], output_dir: Path) -> list[Path]:
    groups: dict[tuple[int, str], list[Report]] = {}
    for report in reports:
        groups.setdefault((report.interval_seconds, report.model_level), []).append(report)

    output_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for (interval, model_level), group in sorted(groups.items()):
        by_level = {report.prompt_level: report for report in group}
        if len(by_level) != len(group):
            raise ValueError(
                f"Multiple reports found for interval {interval}s, model level {model_level}, "
                "and the same prompt level"
            )
        levels = sorted(by_level)
        models = sorted({model for report in group for model in report.models})
        if not models:
            raise ValueError(f"Reports for interval {interval}s, model level {model_level} have no models")

        palette = plt.get_cmap("tab10")
        variants: list[tuple[str, list[str], dict[str, Any], str]] = [
            (
                "",
                models,
                {model: palette(index % 10) for index, model in enumerate(models)},
                f"{model_level} models",
            )
        ]
        small_models = [model for model in SMALL_MODELS_BY_AGE if model in models]
        if small_models:
            variants.append(
                (
                    "_small_by_age",
                    small_models,
                    _ordered_shade_colors(
                        small_models, SMALL_MODELS_BY_AGE, MODEL_FAMILY_COLORS["gpt"]
                    ),
                    "selected small models by release date",
                )
            )
        gpt6_models = [model for model in GPT6_SIZE_PROXY_ORDER if model in models]
        if gpt6_models:
            variants.append(
                (
                    "_gpt6_by_size",
                    gpt6_models,
                    _ordered_shade_colors(
                        gpt6_models, GPT6_SIZE_PROXY_ORDER, MODEL_FAMILY_COLORS["gpt"]
                    ),
                    "GPT-6 tiers as a size proxy (not parameter counts)",
                )
            )

        for suffix, variant_models, colors, description in variants:
            fig, axes = plt.subplots(2, 2, figsize=(12, 9), sharex=True)
            try:
                for index, (axis, (title, state)) in enumerate(zip(axes.flat, ACCURACY_METRICS)):
                    for model in variant_models:
                        values = []
                        for level in levels:
                            summary = by_level[level].models.get(model)
                            if summary is None:
                                values.append(float("nan"))
                            else:
                                values.append(_accuracy(summary, state, by_level[level].path, model))
                        axis.plot(
                            levels,
                            values,
                            marker="o",
                            linewidth=2.2 if suffix else 1.8,
                            markersize=7 if suffix else 6,
                            label=_accuracy_legend_label(model, suffix),
                            color=colors[model],
                        )
                    axis.set_title(title)
                    axis.set_xlabel("Prompt level" if index >= 2 else "")
                    axis.set_ylabel("Accuracy")
                    axis.set_xticks(levels)
                    axis.set_ylim(0, 1)
                    axis.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
                    axis.grid(True, alpha=0.25)

                fig.suptitle(f"Accuracy by prompt level | every {interval}s | {description}")
                handles, labels = axes.flat[0].get_legend_handles_labels()
                fig.legend(
                    handles,
                    labels,
                    loc="lower center",
                    ncol=min(4, len(variant_models)),
                    frameon=False,
                )
                fig.tight_layout(rect=(0, 0.1, 1, 0.94))
                path = output_dir / (
                    f"accuracy_interval{interval}s_{_slug(model_level)}{suffix}.png"
                )
                fig.savefig(path, dpi=160, bbox_inches="tight")
            finally:
                plt.close(fig)
            paths.append(path)
    return paths


def _accuracy(summary: dict[str, Any], state: str | None, path: Path, model: str) -> float:
    overall = summary.get("overall")
    if not isinstance(overall, dict):
        raise ValueError(f"Report {path} has no overall metrics for {model}")
    value: Any
    if state is None:
        value = overall.get("exact_match")
    else:
        states = overall.get("states")
        state_metrics = states.get(state) if isinstance(states, dict) else None
        value = state_metrics.get("accuracy") if isinstance(state_metrics, dict) else None
    if value is None:
        return float("nan")
    if not isinstance(value, (int, float)) or not 0 <= value <= 1:
        raise ValueError(f"Report {path} has an invalid accuracy for {model} ({state or 'exact_match'})")
    return float(value)


def confusion_matrices(overall: dict[str, Any]) -> dict[str, ConfusionMatrix]:
    states = overall.get("states")
    if not isinstance(states, dict):
        raise ValueError("Overall metrics have no per-state confusion counts")

    matrices = {
        state: _state_confusion_matrix(states.get(state), state)
        for state in STATES
    }
    combined = tuple(
        tuple(sum(matrix[row][column] for matrix in matrices.values()) for column in range(2))
        for row in range(2)
    )
    return {"all": combined, **matrices}


def _state_confusion_matrix(metrics: Any, state: str) -> ConfusionMatrix:
    if not isinstance(metrics, dict):
        raise ValueError(f"Missing confusion counts for state {state}")
    tp = _count(metrics, "true_positive", state)
    fn = _count(metrics, "false_negative", state)
    fp = _count(metrics, "false_positive", state)
    tn = _count(metrics, "true_negative", state)
    return ((tp, fn), (fp, tn))


def _count(metrics: dict[str, Any], key: str, state: str) -> int:
    value = metrics.get(key)
    if type(value) is not int or value < 0:
        raise ValueError(f"Invalid {key} confusion count for state {state}")
    return value


def find_report(
    reports: list[Report],
    *,
    model: str,
    prompt_level: int,
    model_level: str | None = None,
    interval_seconds: int | None = None,
) -> Report:
    matches = [
        report
        for report in reports
        if report.prompt_level == prompt_level
        and model in report.models
        and (model_level is None or report.model_level == model_level)
        and (interval_seconds is None or report.interval_seconds == interval_seconds)
    ]
    if not matches:
        raise ValueError(
            f"No report found for model {model}, prompt level {prompt_level}"
            + (f", model level {model_level}" if model_level else "")
            + (f", interval {interval_seconds}s" if interval_seconds else "")
        )
    if len(matches) > 1:
        choices = ", ".join(
            f"{report.model_level}/{report.interval_seconds}s" for report in matches
        )
        raise ValueError(f"Multiple reports match; specify --model-level and/or --interval-seconds: {choices}")
    return matches[0]


def create_confusion_plots(report: Report, model: str, output_dir: Path) -> list[Path]:
    summary = report.models[model]
    overall = summary.get("overall")
    if not isinstance(overall, dict):
        raise ValueError(f"Report {report.path} has no overall metrics for {model}")
    matrices = confusion_matrices(overall)
    parse_failures = _count(overall, "parse_failures", "overall")

    output_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name in ("all", *STATES):
        path = output_dir / (
            f"confusion_{_slug(model)}_level{report.prompt_level}_"
            f"{_slug(report.model_level)}_interval{report.interval_seconds}s_{name}.png"
        )
        _draw_confusion_matrix(
            matrices[name],
            title="Confusion Matrix" if name == "all" else STATE_TITLES[name],
            cmap=_confusion_cmap(model, name),
            model=model,
            prompt_level=report.prompt_level,
            parse_failures=parse_failures,
            path=path,
        )
        paths.append(path)
    return paths


def _draw_confusion_matrix(
    matrix: ConfusionMatrix,
    *,
    title: str,
    cmap: str | LinearSegmentedColormap,
    model: str,
    prompt_level: int,
    parse_failures: int,
    path: Path,
) -> None:
    maximum = max(max(row) for row in matrix)
    vmax = max(1, maximum)
    fig, axis = plt.subplots(figsize=(7, 6))
    try:
        image = axis.imshow(matrix, cmap=cmap, interpolation="nearest", vmin=0, vmax=vmax)
        fig.colorbar(image, ax=axis)
        axis.set(
            xticks=[0, 1],
            yticks=[0, 1],
            xlabel="Predicted label",
            ylabel="True label",
            title=title,
        )
        axis.set_xticklabels(["Yes", "No"], rotation=35, ha="right")
        axis.set_yticklabels(["Yes", "No"])
        threshold = maximum * 0.55
        for row in range(2):
            for column in range(2):
                value = matrix[row][column]
                color = "white" if value > threshold and maximum else "black"
                axis.text(column, row, f"{value}", ha="center", va="center", color=color, fontsize=18)
        fig.suptitle(f"{model} | prompt level {prompt_level}")
        fig.text(0.5, 0.02, f"Parse failures excluded: {parse_failures}", ha="center")
        fig.tight_layout(rect=(0, 0.06, 1, 0.93))
        fig.savefig(path, dpi=160, bbox_inches="tight")
    finally:
        plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Plot evaluation reports without making model or Langfuse requests.")
    parser.add_argument(
        "--reports-dir",
        type=Path,
        default=project_root() / "outputs" / "vlm_eval",
        help="A run directory, or the output root (default: use the latest run with reports).",
    )
    parser.add_argument("--output-dir", type=Path, help="PNG destination (default: <reports-dir>/plots).")
    parser.add_argument("--model-level", help="Limit plots and matrix selection to a model tier, e.g. default or mid.")
    parser.add_argument("--interval-seconds", type=int, help="Limit plots and matrix selection to this sample interval.")
    parser.add_argument("--model", help="Generate confusion matrices for this model; requires --prompt-level.")
    parser.add_argument("--prompt-level", type=int, choices=PROMPT_LEVELS, help="Prompt level for confusion matrices.")
    args = parser.parse_args(argv)
    if (args.model is None) != (args.prompt_level is None):
        parser.error("--model and --prompt-level must be provided together")
    if args.interval_seconds is not None and args.interval_seconds <= 0:
        parser.error("--interval-seconds must be positive")

    reports_dir = resolve_reports_dir(args.reports_dir)
    try:
        reports = load_reports(reports_dir)
    except (FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))
    selected = [
        report
        for report in reports
        if (args.model_level is None or report.model_level == args.model_level)
        and (args.interval_seconds is None or report.interval_seconds == args.interval_seconds)
    ]
    if not selected:
        parser.error("No reports match the selected model level and interval")

    output_dir = args.output_dir or reports_dir / "plots"
    accuracy_paths = create_accuracy_plots(selected, output_dir)
    for path in accuracy_paths:
        print(f"Accuracy plot: {path}")
    if args.model is not None and args.prompt_level is not None:
        try:
            report = find_report(
                selected,
                model=args.model,
                prompt_level=args.prompt_level,
                model_level=args.model_level,
                interval_seconds=args.interval_seconds,
            )
            confusion_paths = create_confusion_plots(report, args.model, output_dir)
        except ValueError as exc:
            parser.error(str(exc))
        for path in confusion_paths:
            print(f"Confusion matrix: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
