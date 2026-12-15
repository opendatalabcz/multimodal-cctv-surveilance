"""Publication-ready charts and summary table for the end-to-end evaluation.

Reads the same rows as ``grading.csv`` (``report.load_rows``) for one run or for
several runs pooled together, and writes PNG charts plus ``summary.csv``. Only
successful cases are charted; failed ones are counted in the summary. No model
is called.
"""

from __future__ import annotations

from collections.abc import Sequence
import csv
import math
from pathlib import Path
import statistics
from typing import Any

from cctv.eval.questions import EvalQuestion
from cctv.eval.report import CameraResolver, load_rows

FIGURE_WIDTH = 9.2
SUMMARY_NAME = "summary.csv"
VERBOSITY_ORDER = ["high", "medium", "low"]
GroupKey = tuple[str, str, str, str]
REASONING_ORDER = ["high", "medium", "low"]
TOOL_CONDITION_ORDER = ["tools-off", "tools-on", "preproc-on", "preproc-off", ""]

DISPLAY_NAMES: dict[str, str] = {
    "gpt-6-astra": "GPT-6 Astra",
    "gpt-6.2-sol": "GPT-6.2 Sol",
    "gpt-6.1-terra": "GPT-6.1 Terra",
    "gpt-6-luna": "GPT-6 Luna",
    "gpt-5.6-luna": "GPT-5.6 Luna",
    "gpt-4o": "GPT-4o",
    "google/gemma-4-31b-it": "Gemma 4 31B",
    "qwen/qwen3.8-flash": "Qwen3.8-Flash",
}
CANONICAL_MODEL_ORDER: tuple[str, ...] = (
    "gpt-6-astra",
    "gpt-6.2-sol",
    "gpt-6.1-terra",
    "gpt-6-luna",
    "gpt-5.6-luna",
    "gpt-4o",
    "google/gemma-4-31b-it",
    "qwen/qwen3.8-flash",
)

SUMMARY_COLUMNS = [
    "model",
    "verbosity",
    "reasoning",
    "condition",
    "runs",
    "n",
    "failed",
    "success_rate",
    "median_duration_ms",
    "median_ms_per_call",
    "median_total_tokens",
    "mean_model_calls",
    "mean_input_tokens",
    "mean_output_tokens",
    "mean_total_tokens",
    "mean_retrieval_precision",
    "mean_retrieval_recall",
    "mean_selection_precision",
    "mean_selection_recall",
    "n_scored",
    "mean_correctness",
    "mean_clarity",
]


class ChartsUnavailable(RuntimeError):
    """plotnine is not installed."""


def write_charts(
    roots: Sequence[Path],
    out_dir: Path,
    *,
    model_order: Sequence[str] | None = None,
    questions: list[EvalQuestion] | None = None,
    resolve: CameraResolver | None = None,
) -> list[Path]:
    """Write the charts and ``summary.csv`` into ``out_dir``. Returns the files written."""
    p9, pd = _plotnine()
    run_roots = list(roots)
    rows, _ = load_rows(run_roots, questions, resolve=resolve)
    done = [row for row in rows if row.get("success") is True]
    if not done:
        raise ValueError("No successful results to chart.")
    pooled = len(run_roots) > 1
    distinct_conditions = {
        str(row.get("tool_condition") or "")
        for row in rows
        if row.get("tool_condition")
    }
    split_tools = pooled and len(distinct_conditions) > 1
    effective_order = list(model_order) if model_order else list(CANONICAL_MODEL_ORDER)
    order = {model: index for index, model in enumerate(effective_order)}
    keys = _ordered_keys(rows, order, split_tools=split_tools)
    by_group = {
        key: [row for row in done if _key(row, split_tools=split_tools) == key] for key in keys
    }
    failed = {
        key: sum(1 for row in rows if _key(row, split_tools=split_tools) == key) - len(by_group[key])
        for key in keys
    }
    labels = _build_labels(keys, by_group, pooled, split_tools=split_tools)
    colors = [_group_color(key, order) for key in keys]

    counts = {len(by_group[key]) for key in keys if by_group[key]}
    uniform_n = next(iter(counts)) if len(counts) == 1 else None
    if pooled:
        subtitle = f"Pooled across {len(run_roots)} evaluation runs"
    elif uniform_n is not None:
        subtitle = f"n = {uniform_n} live camera scenarios per configuration"
    else:
        subtitle = f"{len(done)} completed turns"

    runs = sorted({str(row["run"]) for row in done})

    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    written.append(
        _strip_chart(
            p9,
            pd,
            out_dir / "duration.png",
            labels,
            [
                _dots(by_group[key], lambda row: _seconds(row.get("duration_ms")))
                for key in keys
            ],
            runs,
            ylabel="End-to-end turn duration (seconds)",
            title="End-to-End Turn Latency",
            subtitle=subtitle,
            note="Box = interquartile range and median; points = individual scenario queries.",
        )
    )
    written.append(
        _strip_chart(
            p9,
            pd,
            out_dir / "duration_per_call.png",
            labels,
            [
                _dots(by_group[key], lambda row: _seconds(_ms_per_call(row)))
                for key in keys
            ],
            runs,
            ylabel="Estimated seconds per model call",
            title="Estimated Latency per Model Call",
            subtitle=subtitle,
            note="Computed as total turn duration divided by model calls.",
        )
    )
    written.append(
        _bar_chart(
            p9,
            pd,
            out_dir / "success.png",
            labels,
            [
                (
                    "Success rate",
                    [_success_rate(by_group[key], rows, key, split_tools=split_tools) for key in keys],
                    "#0d9488",
                )
            ],
            ylabel="Turn completion rate (%)",
            title="Turn Completion Rate",
            subtitle=subtitle,
            ylim=(0, 112),
            fmt="%.0f%%",
        )
    )
    written.append(
        _bar_chart(
            p9,
            pd,
            out_dir / "tokens.png",
            labels,
            [
                ("Input tokens", [_mean(by_group[key], "input_tokens") for key in keys], "#1e3a8a"),
                ("Output tokens", [_mean(by_group[key], "output_tokens") for key in keys], "#d97706"),
            ],
            ylabel="Mean tokens per turn",
            title="Token Consumption per Turn",
            subtitle=subtitle,
            stacked=True,
            fmt="%.0f",
        )
    )
    written.append(
        _bar_chart(
            p9,
            pd,
            out_dir / "model_calls.png",
            labels,
            [("Model calls", [_mean(by_group[key], "model_calls") for key in keys], colors)],
            ylabel="Mean model calls per turn",
            title="Model Calls per Turn",
            subtitle=subtitle,
            fmt="%.1f",
        )
    )
    written.append(
        _bar_chart(
            p9,
            pd,
            out_dir / "retrieval.png",
            labels,
            _precision_recall_series(by_group, keys, "retrieval"),
            ylabel="Mean score (0 to 1)",
            title="Camera Retrieval (Attempted vs. Expected)",
            subtitle=subtitle,
            ylim=(0, 1.14),
            fmt="%.2f",
        )
    )
    written.append(
        _bar_chart(
            p9,
            pd,
            out_dir / "selection.png",
            labels,
            _precision_recall_series(by_group, keys, "selection"),
            ylabel="Mean score (0 to 1)",
            title="Frame Presentation (Shown vs. Expected)",
            subtitle=subtitle,
            ylim=(0, 1.14),
            fmt="%.2f",
            note="Omitting unavailable/placeholder camera frames lowers recall while preserving precision.",
        )
    )
    written.append(
        _bar_chart(
            p9,
            pd,
            out_dir / "correctness.png",
            labels,
            [
                ("Correctness", [_mean(by_group[key], "correctness_1_to_5") for key in keys], "#1e3a8a"),
                ("Clarity", [_mean(by_group[key], "clarity_1_to_5") for key in keys], "#d97706"),
            ],
            ylabel="Mean score (1 to 5 rubric)",
            title="Answer Correctness and Clarity",
            subtitle=subtitle,
            ylim=(0, 5.6),
            fmt="%.1f",
            empty_note="No manual scores yet. Fill in correctness_1_to_5 and clarity_1_to_5 in grading.csv.",
        )
    )
    if pooled:
        written.append(
            _runs_chart(
                p9,
                pd,
                out_dir / "duration_by_run.png",
                keys,
                by_group,
                labels,
                colors,
                runs,
                title="Median Turn Duration Across Runs",
                subtitle=subtitle,
            )
        )
    written.append(_write_summary(out_dir / SUMMARY_NAME, keys, by_group, failed))
    return written


def _plotnine() -> tuple[Any, Any]:
    try:
        import matplotlib
        import pandas as pd
        import plotnine

        matplotlib.use("Agg")
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ChartsUnavailable(
            "plotnine is not installed. Run `make install_dev` first."
        ) from exc
    return plotnine, pd


def _key(row: dict[str, Any], *, split_tools: bool = False) -> GroupKey:
    condition = str(row.get("tool_condition") or "") if split_tools else ""
    return (str(row["model"]), str(row["verbosity"]), str(row.get("reasoning") or ""), condition)


def _ordered_keys(
    rows: list[dict[str, Any]],
    order: dict[str, int],
    *,
    split_tools: bool = False,
) -> list[GroupKey]:
    keys = {_key(row, split_tools=split_tools) for row in rows}
    canonical = {m: i for i, m in enumerate(CANONICAL_MODEL_ORDER)}

    def sort_key(key: GroupKey) -> tuple[int, int, str, int, int, int]:
        model, verbosity, reasoning, condition = key
        verbosity_rank = (
            VERBOSITY_ORDER.index(verbosity) if verbosity in VERBOSITY_ORDER else len(VERBOSITY_ORDER)
        )
        reasoning_rank = (
            REASONING_ORDER.index(reasoning) if reasoning in REASONING_ORDER else len(REASONING_ORDER)
        )
        condition_rank = (
            TOOL_CONDITION_ORDER.index(condition)
            if condition in TOOL_CONDITION_ORDER
            else len(TOOL_CONDITION_ORDER)
        )
        return (
            order.get(model, len(order)),
            canonical.get(model, len(canonical)),
            model,
            verbosity_rank,
            reasoning_rank,
            condition_rank,
        )

    return sorted(keys, key=sort_key)


def _display_model(model: str) -> str:
    if model in DISPLAY_NAMES:
        return DISPLAY_NAMES[model]
    return model.split("/")[-1]


def _build_labels(
    keys: list[GroupKey],
    by_group: dict[GroupKey, list[dict[str, Any]]],
    pooled: bool,
    *,
    split_tools: bool = False,
) -> list[str]:
    verbosities_per_model: dict[str, set[str]] = {}
    reasonings_per_model: dict[str, set[str]] = {}
    for model, verbosity, reasoning, _condition in keys:
        if verbosity:
            verbosities_per_model.setdefault(model, set()).add(verbosity)
        if reasoning:
            reasonings_per_model.setdefault(model, set()).add(reasoning)

    counts = {len(by_group[k]) for k in keys if by_group[k]}
    vary_n = pooled or len(counts) > 1

    labels: list[str] = []
    for key in keys:
        model, verbosity, reasoning, condition = key
        group_rows = by_group[key]
        name = _display_model(model)
        qualifiers: list[str] = []
        if len(verbosities_per_model.get(model, set())) > 1 and verbosity:
            qualifiers.append(f"{verbosity} verb.")
        elif verbosity and verbosity not in ("medium", "default"):
            qualifiers.append(f"{verbosity} verb.")

        if len(reasonings_per_model.get(model, set())) > 1 and reasoning:
            qualifiers.append(f"{reasoning} reasoning")
        elif reasoning and reasoning not in ("medium", "default"):
            qualifiers.append(f"{reasoning} reasoning")

        if split_tools and condition:
            qualifiers.append(condition.replace("-", " "))

        if vary_n:
            qualifiers.append(f"n={len(group_rows)}")
        runs = len({row["run"] for row in group_rows})
        if pooled and runs == 1:
            qualifiers.append("1 run")

        if qualifiers:
            labels.append(f"{name} ({', '.join(qualifiers)})")
        else:
            labels.append(name)
    return labels


def _group_color(key: GroupKey, order: dict[str, int]) -> str:
    palette = [
        "#1e3a8a",
        "#2563eb",
        "#0d9488",
        "#0284c7",
        "#16a34a",
        "#d97706",
        "#7c3aed",
        "#e11d48",
        "#475569",
        "#0891b2",
    ]
    model, _verbosity, _reasoning, _condition = key
    index = order.get(model, len(order) + sum(ord(char) for char in model))
    return palette[index % len(palette)]


def _number(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int | float):
        return None if isinstance(value, float) and math.isnan(value) else float(value)
    if isinstance(value, str) and value.strip():
        try:
            return float(value)
        except ValueError:
            return None
    return None


def _seconds(value: float | None) -> float | None:
    return None if value is None else value / 1000


def _ms_per_call(row: dict[str, Any]) -> float | None:
    duration = _number(row.get("duration_ms"))
    calls = _number(row.get("model_calls"))
    if duration is None or not calls:
        return None
    return duration / calls


def _success_rate(
    successful: list[dict[str, Any]],
    rows: list[dict[str, Any]],
    key: GroupKey,
    *,
    split_tools: bool = False,
) -> float:
    total = sum(1 for row in rows if _key(row, split_tools=split_tools) == key)
    return 100 * len(successful) / total if total else math.nan


def _dots(rows: list[dict[str, Any]], value: Any) -> list[tuple[str, float]]:
    dots: list[tuple[str, float]] = []
    for row in rows:
        number = value(row)
        if number is not None:
            dots.append((str(row["run"]), number))
    return dots


def _values(rows: list[dict[str, Any]], field: str) -> list[float]:
    return [number for number in (_number(row.get(field)) for row in rows) if number is not None]


def _mean(rows: list[dict[str, Any]], field: str) -> float:
    values = _values(rows, field)
    return statistics.fmean(values) if values else math.nan


def _median(values: list[float]) -> float:
    return statistics.median(values) if values else math.nan


def _precision_recall_series(
    by_group: dict[GroupKey, list[dict[str, Any]]],
    keys: list[GroupKey],
    prefix: str,
) -> list[tuple[str, list[float], Any]]:
    return [
        ("Precision", [_mean(by_group[key], f"{prefix}_precision") for key in keys], "#1e3a8a"),
        ("Recall", [_mean(by_group[key], f"{prefix}_recall") for key in keys], "#d97706"),
    ]


def _strip_chart(
    p9: Any,
    pd: Any,
    path: Path,
    labels: list[str],
    dots: list[list[tuple[str, float]]],
    runs: list[str],
    *,
    ylabel: str,
    title: str,
    subtitle: str | None = None,
    note: str | None = None,
) -> Path:
    data = [
        {"label": label, "run": run, "value": value}
        for label, group in zip(labels, dots, strict=True)
        for run, value in group
    ]
    frame = pd.DataFrame(data, columns=["label", "run", "value"])
    ordered_cats = list(reversed(labels))
    frame["label"] = pd.Categorical(frame["label"], categories=ordered_cats, ordered=True)

    # Compute per-row medians and max values for clean right-side median callouts
    med_rows: list[dict[str, Any]] = []
    global_max = float(frame["value"].max()) if not frame.empty else 1.0
    for label, group in zip(labels, dots, strict=True):
        vals = [v for _r, v in group]
        if vals:
            med_v = statistics.median(vals)
            max_v = max(vals)
            med_rows.append(
                {
                    "label": label,
                    "pos": max_v + global_max * 0.022,
                    "text": f"med {med_v:.1f}s",
                }
            )
    med_df = pd.DataFrame(med_rows)
    if not med_df.empty:
        med_df["label"] = pd.Categorical(med_df["label"], categories=ordered_cats, ordered=True)

    chart = (
        p9.ggplot(frame, p9.aes(x="label", y="value"))
        + p9.geom_boxplot(
            p9.aes(group="label"),
            width=0.52,
            fill="#e2e8f0",
            color="#334155",
            outlier_shape=None,
            size=0.55,
        )
        + p9.geom_point(
            p9.aes(color="run"),
            position=p9.position_jitter(width=0.11, random_state=1),
            size=2.4,
            alpha=0.88,
        )
        + p9.coord_flip()
        + p9.scale_x_discrete(limits=ordered_cats)
        + p9.scale_y_continuous(limits=(0, global_max * 1.18))
        + p9.labs(x="", y=ylabel, color="Run", caption=note)
        + _base_theme(p9, len(labels), legend=len(runs) > 1)
    )
    if not med_df.empty:
        chart += p9.geom_text(
            data=med_df,
            mapping=p9.aes(x="label", y="pos", label="text"),
            inherit_aes=False,
            ha="left",
            size=8.2,
            color="#334155",
        )
    if len(runs) == 1:
        chart += p9.scale_color_manual(values={runs[0]: "#1e3a8a"}, guide=None)
    else:
        palette = ["#1e3a8a", "#d97706", "#0d9488", "#e11d48", "#7c3aed", "#0284c7"]

        def _short_run_label(run_id: str) -> str:
            if len(run_id) >= 15 and run_id[4] == "-" and run_id[7] == "-" and run_id[10] == "T":
                return f"{run_id[:10]} {run_id[11:13]}:{run_id[13:15]}"
            return run_id

        chart += p9.scale_color_manual(
            values={run: palette[index % len(palette)] for index, run in enumerate(runs)},
            breaks=runs,
            labels=[_short_run_label(run) for run in runs],
        )
    return _save_plot(chart, path)


def _bar_chart(
    p9: Any,
    pd: Any,
    path: Path,
    labels: list[str],
    series: list[tuple[str, list[float], Any]],
    *,
    ylabel: str,
    title: str,
    subtitle: str | None = None,
    ylim: tuple[float, float] | None = None,
    stacked: bool = False,
    fmt: str = "%.2f",
    note: str | None = None,
    empty_note: str | None = None,
) -> Path:
    rows: list[dict[str, Any]] = []
    fill_colors: dict[str, str] = {}
    series_names = [name for name, _, _ in series]
    for name, values, color in series:
        per_label = isinstance(color, list)
        for label, value, index in zip(labels, values, range(len(labels)), strict=True):
            fill_key = label if per_label else name
            fill_color = color[index] if per_label else color
            fill_colors[fill_key] = fill_color
            rows.append(
                {
                    "label": label,
                    "series": name,
                    "value": value,
                    "fill_key": fill_key,
                    "text": "" if math.isnan(value) else fmt % value,
                }
            )
    frame = pd.DataFrame(rows)
    ordered_cats = list(reversed(labels))
    frame["label"] = pd.Categorical(frame["label"], categories=ordered_cats, ordered=True)
    frame["series"] = pd.Categorical(
        frame["series"],
        categories=list(reversed(series_names)),
        ordered=True,
    )
    all_missing = all(math.isnan(value) for _, values, _ in series for value in values)
    dodge = p9.position_dodge(width=0.78)
    position = "stack" if stacked else dodge
    if stacked:
        totals_for_scale = (
            frame.groupby("label", observed=False)["value"].sum(min_count=1).dropna()
        )
        data_max = float(totals_for_scale.max()) if not totals_for_scale.empty else 1.0
    else:
        raw_max = frame["value"].max(skipna=True)
        data_max = 1.0 if pd.isna(raw_max) else float(raw_max)
    y_limits = ylim or (0.0, max(data_max * 1.15, 1.0))
    span = y_limits[1] - y_limits[0]
    caption = note if note is not None else (empty_note if all_missing else None)
    bar_width = 0.68 if stacked or len(series) == 1 else 0.74
    chart = (
        p9.ggplot(frame, p9.aes(x="label", y="value", fill="fill_key", group="series"))
        + p9.geom_col(position=position, width=bar_width, na_rm=True)
        + p9.coord_flip()
        + p9.scale_x_discrete(limits=ordered_cats)
        + p9.scale_y_continuous(limits=y_limits, expand=(0, 0))
        + p9.scale_fill_manual(
            values=fill_colors,
            breaks=series_names if len(series) > 1 else None,
            guide=None if len(series) == 1 else "legend",
        )
        + p9.labs(x="", y=ylabel, fill="", caption=caption)
        + _base_theme(p9, len(labels), legend=len(series) > 1, paired=len(series) > 1 and not stacked)
    )
    if stacked:
        totals = (
            frame.groupby("label", observed=False)["value"]
            .sum(min_count=1)
            .dropna()
            .reset_index(name="value")
        )
        totals["text"] = totals["value"].map(lambda value: fmt % value)
        chart += p9.geom_text(
            data=totals,
            mapping=p9.aes(x="label", y="value", label="text"),
            inherit_aes=False,
            ha="left",
            nudge_y=span * 0.014,
            size=8.4,
            color="#0f172a",
        )
    elif not all_missing:
        label_data = frame[frame["text"] != ""].copy()
        label_data["label_y"] = label_data["value"] + span * 0.013
        chart += p9.geom_text(
            data=label_data,
            mapping=p9.aes(x="label", y="label_y", label="text", group="series"),
            inherit_aes=False,
            position=dodge if len(series) > 1 else "identity",
            ha="left",
            size=7.8 if len(series) > 1 else 8.4,
            color="#0f172a",
        )
    return _save_plot(chart, path)


def _runs_chart(
    p9: Any,
    pd: Any,
    path: Path,
    keys: list[GroupKey],
    by_group: dict[GroupKey, list[dict[str, Any]]],
    labels: list[str],
    colors: list[str],
    runs: list[str],
    *,
    title: str,
    subtitle: str | None = None,
) -> Path:
    data: list[dict[str, Any]] = []
    for key, label in zip(keys, labels, strict=True):
        for run in runs:
            values = _values([row for row in by_group[key] if row["run"] == run], "duration_ms")
            if values:
                data.append(
                    {"model": label, "run": run, "duration": _median(values) / 1000}
                )
    frame = pd.DataFrame(data)
    frame["run"] = pd.Categorical(frame["run"], categories=list(reversed(runs)), ordered=True)
    frame["model"] = pd.Categorical(frame["model"], categories=list(reversed(labels)), ordered=True)
    palette = dict(zip(labels, colors, strict=True))
    chart = (
        p9.ggplot(
            frame,
            p9.aes(x="run", y="duration", color="model", group="model"),
        )
        + p9.geom_line(size=0.9)
        + p9.geom_point(size=2.4)
        + p9.coord_flip()
        + p9.scale_x_discrete(limits=list(reversed(runs)))
        + p9.scale_color_manual(values=palette)
        + p9.scale_y_continuous(limits=(0, None))
        + p9.labs(
            x="",
            y="Median duration (seconds)",
            title=title,
            subtitle=subtitle,
            color="Configuration",
            caption="Each line covers the runs in which that configuration appears.",
        )
        + _base_theme(p9, len(runs), legend=True)
    )
    return _save_plot(chart, path)


def _base_theme(p9: Any, count: int, *, legend: bool, paired: bool = False) -> Any:
    row_pitch = 0.56 if paired else 0.46
    return p9.theme_minimal(base_size=10.5) + p9.theme(
        figure_size=(FIGURE_WIDTH, max(4.0, count * row_pitch + 1.7)),
        plot_background=p9.element_rect(fill="white", color="none"),
        panel_background=p9.element_rect(fill="white", color="none"),
        plot_title=p9.element_text(size=12.5, weight="bold", color="#0f172a"),
        plot_subtitle=p9.element_text(size=9.5, color="#475569", margin={"b": 6}),
        axis_title_x=p9.element_text(size=10, color="#1e293b", margin={"t": 6}),
        axis_text_x=p9.element_text(size=9, color="#334155"),
        axis_text_y=p9.element_text(size=9.5, color="#0f172a"),
        panel_grid_major_x=p9.element_line(color="#e2e8f0", size=0.6),
        panel_grid_major_y=p9.element_blank(),
        panel_grid_minor=p9.element_blank(),
        legend_position="top" if legend else "none",
        legend_title=p9.element_text(size=9, color="#1e293b"),
        legend_text=p9.element_text(size=9.2, color="#1e293b"),
        plot_caption=p9.element_text(size=8.2, color="#64748b", margin={"t": 6}),
    )


def _save_plot(chart: Any, path: Path) -> Path:
    chart.save(path, dpi=220, verbose=False)
    return path


def _write_summary(
    path: Path,
    keys: list[GroupKey],
    by_group: dict[GroupKey, list[dict[str, Any]]],
    failed: dict[GroupKey, int],
) -> Path:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=SUMMARY_COLUMNS)
        writer.writeheader()
        for key in keys:
            group = by_group[key]
            per_call = [value for value in (_ms_per_call(row) for row in group) if value is not None]
            total = len(group) + failed[key]
            writer.writerow(
                {
                    "model": key[0],
                    "verbosity": key[1],
                    "reasoning": key[2],
                    "condition": key[3],
                    "runs": len({row["run"] for row in group}),
                    "n": len(group),
                    "failed": failed[key],
                    "success_rate": _cell(100 * len(group) / total if total else math.nan),
                    "median_duration_ms": _cell(_median(_values(group, "duration_ms"))),
                    "median_ms_per_call": _cell(_median(per_call)),
                    "median_total_tokens": _cell(_median(_values(group, "total_tokens"))),
                    "mean_model_calls": _cell(_mean(group, "model_calls")),
                    "mean_input_tokens": _cell(_mean(group, "input_tokens")),
                    "mean_output_tokens": _cell(_mean(group, "output_tokens")),
                    "mean_total_tokens": _cell(_mean(group, "total_tokens")),
                    "mean_retrieval_precision": _cell(_mean(group, "retrieval_precision")),
                    "mean_retrieval_recall": _cell(_mean(group, "retrieval_recall")),
                    "mean_selection_precision": _cell(_mean(group, "selection_precision")),
                    "mean_selection_recall": _cell(_mean(group, "selection_recall")),
                    "n_scored": len(_values(group, "correctness_1_to_5")),
                    "mean_correctness": _cell(_mean(group, "correctness_1_to_5")),
                    "mean_clarity": _cell(_mean(group, "clarity_1_to_5")),
                }
            )
    return path


def _cell(value: float) -> float | str:
    return "" if math.isnan(value) else round(value, 2)
