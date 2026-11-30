"""Checks for report plots. Run with python -m eval.test_visualizations."""

import contextlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from matplotlib.colors import to_rgb

from eval.visualize_results import (
    GPT6_SIZE_PROXY_ORDER,
    SMALL_MODELS_BY_AGE,
    Report,
    _confusion_cmap,
    _ordered_shade_colors,
    confusion_matrices,
    create_accuracy_plots,
    create_confusion_plots,
    load_reports,
    main,
    resolve_reports_dir,
)


def _state_counts(tp: int, fn: int, fp: int, tn: int) -> dict:
    return {
        "true_positive": tp,
        "false_negative": fn,
        "false_positive": fp,
        "true_negative": tn,
    }


def _summary(accuracy: float) -> dict:
    return {
        "overall": {
            "n": 10,
            "parse_failures": 1,
            "exact_match": accuracy,
            "states": {
                "parked": {"accuracy": accuracy, **_state_counts(7, 2, 3, 11)},
                "tunnel_attached": {"accuracy": accuracy, **_state_counts(5, 1, 4, 12)},
                "doors_open": {"accuracy": accuracy, **_state_counts(3, 5, 2, 10)},
            },
        }
    }


def _report(level: int, tier: str, models: dict[str, dict]) -> Report:
    return Report(
        path=Path(f"report_level{level}_{tier}.json"),
        interval_seconds=60,
        prompt_level=level,
        model_level=tier,
        models=models,
    )


def test_combined_confusion_matrix_sums_state_decisions() -> None:
    matrices = confusion_matrices(_summary(0.8)["overall"])
    assert matrices["parked"] == ((7, 2), (3, 11))
    assert matrices["tunnel_attached"] == ((5, 1), (4, 12))
    assert matrices["doors_open"] == ((3, 5), (2, 10))
    assert matrices["all"] == ((15, 8), (9, 33))


def test_model_family_colors() -> None:
    for model in ("gpt-4o", "google/gemma-4-31b-it", "qwen/qwen3.8-flash"):
        cmap = _confusion_cmap(model, "all")
        assert cmap(0) == (1.0, 1.0, 1.0, 1.0)
        assert cmap(1)[:3] != (1.0, 1.0, 1.0)
    assert _confusion_cmap("model-a", "all") == "Blues"


def test_ordered_shades_and_accuracy_plot_variants() -> None:
    small_colors = _ordered_shade_colors(
        list(SMALL_MODELS_BY_AGE), SMALL_MODELS_BY_AGE, "#10A37F"
    )
    size_colors = _ordered_shade_colors(
        list(GPT6_SIZE_PROXY_ORDER), GPT6_SIZE_PROXY_ORDER, "#10A37F"
    )
    assert len(set(small_colors.values())) == len(SMALL_MODELS_BY_AGE)
    assert len(set(size_colors.values())) == len(GPT6_SIZE_PROXY_ORDER)
    small_brightness = [sum(to_rgb(small_colors[model])) for model in SMALL_MODELS_BY_AGE]
    size_brightness = [sum(to_rgb(size_colors[model])) for model in GPT6_SIZE_PROXY_ORDER]
    assert all(older > newer for older, newer in zip(small_brightness, small_brightness[1:]))
    assert all(smaller > larger for smaller, larger in zip(size_brightness, size_brightness[1:]))
    assert small_brightness[0] - small_brightness[-1] > 0.7
    assert size_brightness[0] - size_brightness[-1] > 0.7

    models = {
        model: _summary(0.8)
        for model in (
            *SMALL_MODELS_BY_AGE,
            "gpt-6.1-terra",
            "gpt-6.2-sol",
            "gpt-6-astra",
        )
    }
    with TemporaryDirectory() as temporary:
        paths = create_accuracy_plots([_report(1, "high", models)], Path(temporary))
        assert {path.name for path in paths} == {
            "accuracy_interval60s_high.png",
            "accuracy_interval60s_high_small_by_age.png",
            "accuracy_interval60s_high_gpt6_by_size.png",
        }
        assert all(path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n") for path in paths)


def test_accuracy_and_confusion_plots_are_written_as_pngs() -> None:
    with TemporaryDirectory() as temporary:
        root = Path(temporary)
        reports_dir = root / "reports"
        reports_dir.mkdir()
        (reports_dir / "run-20261126T120000Z").mkdir()
        (reports_dir / "run-20261127T120000Z").mkdir()
        (reports_dir / "run-20261128T120000Z").mkdir()
        (reports_dir / "run-20261126T120000Z" / "report_level1_default.json").write_text("{}")
        (reports_dir / "run-20261127T120000Z" / "report_level1_default.json").write_text("{}")
        (reports_dir / "report_level1_default.json").write_text("{}")
        assert resolve_reports_dir(reports_dir).name == "run-20261127T120000Z"

        reports_dir = reports_dir / "run-20261127T120000Z"
        report_data = (
            (1, "default", {"model-a": _summary(0.7), "model-b": _summary(0.8)}),
            (2, "default", {"model-a": _summary(0.85), "model-b": _summary(0.9)}),
            (1, "mid", {"model-a": _summary(0.75)}),
        )
        for level, tier, models in report_data:
            path = reports_dir / f"report_level{level}_{tier}.json"
            path.write_text(
                json.dumps(
                    {
                        "interval_seconds": 60,
                        "prompt_level": level,
                        "model_level": tier,
                        "models": models,
                    }
                ),
                encoding="utf-8",
            )
        reports = load_reports(reports_dir)
        assert len(reports) == 3

        output_dir = root / "plots"
        accuracy_paths = create_accuracy_plots(reports, output_dir)
        assert len(accuracy_paths) == 2
        assert all(path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n") for path in accuracy_paths)

        matrix_paths = create_confusion_plots(reports[0], "model-a", output_dir)
        assert len(matrix_paths) == 4
        assert all(path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n") for path in matrix_paths)

        with contextlib.redirect_stdout(io.StringIO()):
            assert main(
                [
                    "--reports-dir",
                    str(reports_dir),
                    "--output-dir",
                    str(output_dir),
                    "--model-level",
                    "default",
                    "--model",
                    "model-a",
                    "--prompt-level",
                    "1",
                ]
            ) == 0


if __name__ == "__main__":
    test_combined_confusion_matrix_sums_state_decisions()
    test_model_family_colors()
    test_ordered_shades_and_accuracy_plot_variants()
    test_accuracy_and_confusion_plots_are_written_as_pngs()
    print("visualization checks passed")
