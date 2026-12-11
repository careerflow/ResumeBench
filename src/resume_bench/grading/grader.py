from __future__ import annotations

import json
from typing import Any

from resume_bench.dataset.loader import load_split
from resume_bench.schema.sections import SECTIONS
from resume_bench.settings import settings


def _load_pipeline_results(pipeline_name: str, split: str) -> dict[str, dict]:
    """Load all result files for a pipeline/split combination."""
    results_dir = settings.output_dir / pipeline_name / split
    results = {}

    if not results_dir.exists():
        return results

    for path in results_dir.glob("*.result.json"):
        try:
            with open(path) as f:
                record = json.load(f)
        except ValueError:
            record = None
        if not isinstance(record, dict):  # a truncated or malformed result file is a failed run
            continue

        resume_id = record.get("resume_id", path.stem.replace(".result", ""))

        if record.get("error"):
            continue

        results[resume_id] = _parse_output(record)

    return results


def check_label_version(cases: list) -> str | None:
    """A warning when the labels are not tagged with this schema's version (other labels score wrongly)."""
    import re

    from resume_bench.schema import RESUME_SCHEMA

    want = str(RESUME_SCHEMA.get("x-benchmark-version") or "")
    major = re.match(r"\d+", want)

    def _major(tag: str) -> str | None:  # "2.0", "resume_v2" and "v2" are all version 2
        m = re.search(r"(\d+)", tag or "")
        return m.group(1) if m else None

    tags = {getattr(c, "schema_version", None) or "" for c in cases}
    other = sorted(t or "untagged" for t in tags if not major or _major(t) != major.group(0))
    if want and other:
        return f"labels are tagged {', '.join(other)}, not schema {want}: scores against them are not comparable"
    return None


def _parse_output(record: dict) -> dict | None:
    """The parsed output of a result record, or None when it is missing or not a JSON object.

    ``output`` wins when present (an empty object is a valid, empty prediction); ``raw_output`` is used
    only when ``output`` is absent, and a raw string is parsed as JSON. Anything that is not an object
    is invalid and scores as a failure.
    """
    if record.get("output") is not None:
        out = record.get("output")
    else:  # raw_output counts only when it holds resume sections (as an object or a JSON string), not a provider wrapper
        out = record.get("raw_output")
        if isinstance(out, str):
            try:
                out = json.loads(out)
            except ValueError:
                return None
        if isinstance(out, dict) and not ({s.name for s in SECTIONS} & set(out)):
            return None
        return out if isinstance(out, dict) else None
    if isinstance(out, str):
        try:
            out = json.loads(out)
        except ValueError:
            return None
    return out if isinstance(out, dict) else None


def bootstrap_ci(values: list[float], n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95% bootstrap interval of the mean over resumes (resampled with replacement, fixed seed)."""
    import numpy as np

    if not values:
        return 0.0, 0.0
    rng = np.random.default_rng(seed)
    arr = np.asarray(values, dtype=float)
    means = arr[rng.integers(0, len(arr), size=(n_boot, len(arr)))].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def paired_bootstrap(a: list[float], b: list[float], n_boot: int = 2000, seed: int = 0) -> dict:
    """Paired bootstrap over the same resumes: mean difference a - b, its 95% interval, and how often a wins."""
    import numpy as np

    if len(a) != len(b) or not a:
        raise ValueError("paired bootstrap needs two equal-length, non-empty score lists")
    rng = np.random.default_rng(seed)
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    means = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(axis=1)
    return {
        "diff": float(d.mean()),
        "ci95": (float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))),
        "a_wins": float((means > 0).mean()),
        "ties": float((means == 0).mean()),
    }


def grade_single_strict(
    ground_truth: dict[str, Any],
    prediction: dict[str, Any],
    gate: float = 1.0,
) -> dict:
    """Grade a single resume using ResumeBench scoring.

    Returns a dict with ``f1``, ``precision``, ``recall`` (section-averaged),
    ``correct``, ``expected``, ``predicted``, and ``sections``.
    """
    from resume_bench.grading.strict import score_resume_strict

    return score_resume_strict(
        ground_truth,
        prediction,
        SECTIONS,
        gate=gate,
    )


def grade_pipelines_strict(
    pipeline_names: list[str],
    split: str = "test",
    gate: float = 1.0,
) -> dict[str, dict[str, Any]]:
    """Grade multiple pipelines using ResumeBench scoring."""
    from resume_bench.grading.strict import score_resume_strict

    cases = load_split(split)
    gt_by_id = {c.resume_id: c.ground_truth for c in cases}
    sections = SECTIONS
    warning = check_label_version(cases)
    if warning:
        import warnings

        warnings.warn(warning, stacklevel=2)

    reports = {}

    for name in pipeline_names:
        predictions = _load_pipeline_results(name, split)

        scores: list[dict] = []
        errors = 0

        for resume_id, gt in gt_by_id.items():
            pred = predictions.get(resume_id)

            if pred is None:  # missing, failed or malformed: scored 0 against the label, kept in the mean
                errors += 1
                failed = score_resume_strict(gt, {}, sections, gate=gate)
                for key in ("f1", "precision", "recall", "micro_f1", "micro_precision", "micro_recall"):
                    failed[key] = 0.0  # a failed run scores 0 even when the label has no scored units
                failed["resume_id"] = resume_id
                failed["completed"] = False
                scores.append(failed)
                continue

            result = score_resume_strict(
                gt,
                pred,
                sections,
                gate=gate,
            )
            result["resume_id"] = resume_id
            result["completed"] = True
            scores.append(result)

        completed_count = sum(1 for s in scores if s.get("completed"))
        # an empty object (what a runner stores when the reply was not JSON) is graded but not counted as parsed
        parsed_count = sum(1 for rid in gt_by_id if predictions.get(rid))

        def _mean(key: str, scores: list[dict] = scores) -> float:
            vals = [s[key] for s in scores]
            return sum(vals) / len(vals) if vals else 0.0

        macro_f1 = _mean("f1")

        total_correct = sum(s.get("correct", 0) for s in scores)
        total_expected = sum(s.get("expected", 0) for s in scores)
        total_predicted = sum(s.get("predicted", 0) for s in scores)

        grades_dir = settings.output_dir / name / split / "grades"
        grades_dir.mkdir(parents=True, exist_ok=True)

        for s in scores:
            grade_path = grades_dir / f"{s['resume_id']}.grade.json"
            with open(grade_path, "w") as f:
                json.dump(s, f, indent=2)

        from resume_bench.grading.strict import _prf

        micro_p, micro_r, micro_f = (
            (1.0, 1.0, 1.0)  # nothing expected and nothing predicted anywhere: as for one resume
            if not total_expected and not total_predicted and completed_count == len(scores)
            else _prf(total_correct, total_expected, total_predicted)
        )
        reports[name] = {
            "macro_f1": round(macro_f1, 4),  # section-averaged F1 per resume, then averaged over resumes
            "macro_f1_ci95": tuple(round(x, 4) for x in bootstrap_ci([s["f1"] for s in scores])),
            "doc_micro_f1_ci95": tuple(round(x, 4) for x in bootstrap_ci([s.get("micro_f1", 0.0) for s in scores])),
            "macro_precision": round(_mean("precision"), 4),
            "macro_recall": round(_mean("recall"), 4),
            "doc_micro_f1": round(_mean("micro_f1"), 4),  # pooled-unit F1 per resume, averaged over resumes
            "micro_f1": round(micro_f, 4),  # all units of all resumes pooled
            "micro_precision": round(micro_p, 4),
            "micro_recall": round(micro_r, 4),
            "parsed_output_rate": round(parsed_count / len(gt_by_id), 4) if gt_by_id else 0.0,
            "total_units": {
                "correct": total_correct,
                "expected": total_expected,
                "predicted": total_predicted,
            },
            "total_resumes": len(gt_by_id),
            "completed": completed_count,
            "errors": errors,
        }

    return reports
