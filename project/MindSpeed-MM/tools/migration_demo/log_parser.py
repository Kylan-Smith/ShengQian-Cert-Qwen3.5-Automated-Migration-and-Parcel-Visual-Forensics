"""Parse MindSpeed MM logs and generate competition precision/performance reports."""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import re
import statistics
from dataclasses import dataclass
from pathlib import Path


NUMBER = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][-+]?\d+)?"
LINE_RE = re.compile(
    rf"iteration\s+(?P<iteration>\d+)\s*/\s*(?P<total>\d+)\s*\|"
    rf".*?consumed samples:\s*(?P<samples>\d+)\s*\|"
    rf".*?elapsed time per iteration \(ms\):\s*(?P<elapsed>{NUMBER})\s*\|"
    rf".*?learning rate:\s*(?P<lr>{NUMBER})\s*\|"
    rf".*?global batch size:\s*(?P<gbs>\d+)\s*\|"
    rf".*?loss:\s*(?P<loss>{NUMBER})\s*\|"
    rf".*?grad norm:\s*(?P<grad>{NUMBER})\s*\|"
)


@dataclass(frozen=True)
class Iteration:
    iteration: int
    total: int
    consumed_samples: int
    elapsed_ms: float
    learning_rate: float
    global_batch_size: int
    loss: float
    grad_norm: float


def parse_log_text(text: str) -> tuple[dict[int, Iteration], list[str]]:
    records: dict[int, Iteration] = {}
    warnings: list[str] = []
    for line_number, line in enumerate(text.splitlines(), 1):
        match = LINE_RE.search(line)
        if not match:
            continue
        values = match.groupdict()
        record = Iteration(
            iteration=int(values["iteration"]),
            total=int(values["total"]),
            consumed_samples=int(values["samples"]),
            elapsed_ms=float(values["elapsed"]),
            learning_rate=float(values["lr"]),
            global_batch_size=int(values["gbs"]),
            loss=float(values["loss"]),
            grad_norm=float(values["grad"]),
        )
        if record.iteration in records:
            warnings.append(f"duplicate iteration {record.iteration} at line {line_number}; using last value")
        records[record.iteration] = record
    if not records:
        warnings.append("no training iteration lines found")
    return records, warnings


def parse_log(path: Path) -> tuple[dict[int, Iteration], list[str]]:
    return parse_log_text(path.read_text(encoding="utf-8", errors="replace"))


def _relative_error(candidate: float, reference: float) -> float:
    if reference == 0:
        return 0.0 if candidate == 0 else 1.7976931348623157e308
    return abs(candidate - reference) / abs(reference) * 100.0


def build_report(candidate: dict[int, Iteration], reference: dict[int, Iteration] | None = None) -> dict:
    iterations = sorted(candidate)
    window = [candidate[i] for i in range(50, 101) if i in candidate]
    missing_window = [i for i in range(50, 101) if i not in candidate]
    gbs_values = sorted({record.global_batch_size for record in candidate.values()})
    performance = {
        "window": "50-100 inclusive",
        "expected_steps": 51,
        "observed_steps": len(window),
        "missing_steps": missing_window,
        "average_elapsed_ms": statistics.fmean(item.elapsed_ms for item in window) if window else None,
        "samples_per_second": (
            statistics.fmean(item.global_batch_size for item in window) * 1000.0
            / statistics.fmean(item.elapsed_ms for item in window)
            if window
            else None
        ),
        "valid": len(window) == 51,
    }
    report: dict = {
        "candidate": {
            "observed_iterations": len(candidate),
            "first_iteration": iterations[0] if iterations else None,
            "last_iteration": iterations[-1] if iterations else None,
            "global_batch_sizes": gbs_values,
            "complete_100_steps": all(i in candidate for i in range(1, 101)),
        },
        "performance": performance,
    }
    if reference is not None:
        common = sorted(set(candidate).intersection(reference).intersection(range(1, 101)))
        missing_candidate = sorted(set(range(1, 101)).intersection(reference) - set(candidate))
        step_errors = []
        for i in common:
            loss_error = _relative_error(candidate[i].loss, reference[i].loss)
            grad_error = _relative_error(candidate[i].grad_norm, reference[i].grad_norm)
            schedule_matches = (
                candidate[i].global_batch_size == reference[i].global_batch_size
                and math.isclose(candidate[i].learning_rate, reference[i].learning_rate, rel_tol=1e-9, abs_tol=1e-12)
            )
            step_errors.append(
                {
                    "step": i,
                    "candidate_loss": candidate[i].loss,
                    "reference_loss": reference[i].loss,
                    "loss_error_percent": loss_error,
                    "candidate_grad_norm": candidate[i].grad_norm,
                    "reference_grad_norm": reference[i].grad_norm,
                    "grad_norm_error_percent": grad_error,
                    "candidate_gbs": candidate[i].global_batch_size,
                    "reference_gbs": reference[i].global_batch_size,
                    "candidate_learning_rate": candidate[i].learning_rate,
                    "reference_learning_rate": reference[i].learning_rate,
                    "schedule_and_gbs_match": schedule_matches,
                    "passed": loss_error < 2.0 and grad_error < 2.0 and schedule_matches,
                }
            )
        loss_errors = [item["loss_error_percent"] for item in step_errors]
        grad_errors = [item["grad_norm_error_percent"] for item in step_errors]
        failed_loss = [i for i in common if _relative_error(candidate[i].loss, reference[i].loss) >= 2.0]
        failed_grad = [i for i in common if _relative_error(candidate[i].grad_norm, reference[i].grad_norm) >= 2.0]
        metadata_mismatch = [
            i
            for i in common
            if candidate[i].global_batch_size != reference[i].global_batch_size
            or not math.isclose(candidate[i].learning_rate, reference[i].learning_rate, rel_tol=1e-9, abs_tol=1e-12)
        ]
        first_failed = next((item for item in step_errors if not item["passed"]), None)
        first_failure = None
        if first_failed:
            reasons = []
            if first_failed["loss_error_percent"] >= 2.0:
                reasons.append("loss")
            if first_failed["grad_norm_error_percent"] >= 2.0:
                reasons.append("grad_norm")
            if not first_failed["schedule_and_gbs_match"]:
                reasons.append("schedule_or_gbs")
            first_failure = {"step": first_failed["step"], "reasons": reasons}
        report["precision"] = {
            "threshold_percent": 2.0,
            "compared_steps": len(common),
            "missing_candidate_steps": missing_candidate,
            "loss_error_mean_percent": statistics.fmean(loss_errors) if loss_errors else None,
            "loss_error_max_percent": max(loss_errors) if loss_errors else None,
            "grad_norm_error_mean_percent": statistics.fmean(grad_errors) if grad_errors else None,
            "grad_norm_error_max_percent": max(grad_errors) if grad_errors else None,
            "failed_loss_steps": failed_loss,
            "failed_grad_norm_steps": failed_grad,
            "schedule_or_gbs_mismatch_steps": metadata_mismatch,
            "first_failure": first_failure,
            "step_errors": step_errors,
            "passed": len(common) == 100 and not failed_loss and not failed_grad and not metadata_mismatch,
        }
    return report


def render_markdown(report: dict, warnings: list[str]) -> str:
    candidate = report["candidate"]
    performance = report["performance"]
    lines = [
        "# Qwen3.5 Competition Report",
        "",
        "## Run Integrity",
        "",
        f"- Parsed iterations: {candidate['observed_iterations']}",
        f"- Complete 1-100: {candidate['complete_100_steps']}",
        f"- Global batch sizes: {candidate['global_batch_sizes']}",
        "",
        "## Performance",
        "",
        f"- Acceptance window: {performance['window']}",
        f"- Observed steps: {performance['observed_steps']}/51",
        f"- Average elapsed time: {performance['average_elapsed_ms']} ms",
        f"- Samples per second: {performance['samples_per_second']}",
    ]
    precision = report.get("precision")
    if precision:
        lines.extend(
            [
                "",
                "## Precision",
                "",
                f"- Compared steps: {precision['compared_steps']}/100",
                f"- Loss max relative absolute error: {precision['loss_error_max_percent']}%",
                f"- Grad norm max relative absolute error: {precision['grad_norm_error_max_percent']}%",
                f"- First failure: {precision['first_failure']}",
                f"- Schedule/GBS mismatch steps: {precision['schedule_or_gbs_mismatch_steps']}",
                f"- Passed (<2% for every aligned value): {precision['passed']}",
            ]
        )
    lines.extend(["", "## Warnings", ""])
    lines.extend(f"- {warning}" for warning in warnings)
    if not warnings:
        lines.append("- None")
    return "\n".join(lines) + "\n"


def render_precision_csv(report: dict) -> str:
    precision = report.get("precision")
    if precision is None:
        raise ValueError("precision report requires a reference log")
    fields = [
        "step",
        "candidate_loss",
        "reference_loss",
        "loss_error_percent",
        "candidate_grad_norm",
        "reference_grad_norm",
        "grad_norm_error_percent",
        "candidate_gbs",
        "reference_gbs",
        "candidate_learning_rate",
        "reference_learning_rate",
        "schedule_and_gbs_match",
        "passed",
    ]
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(precision["step_errors"])
    return stream.getvalue()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--json", type=Path)
    parser.add_argument("--markdown", type=Path)
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    candidate, warnings = parse_log(args.candidate)
    reference = None
    if args.reference:
        reference, reference_warnings = parse_log(args.reference)
        warnings.extend(f"reference: {warning}" for warning in reference_warnings)
    report = build_report(candidate, reference)
    print(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False))
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    if args.markdown:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text(render_markdown(report, warnings), encoding="utf-8")
    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        args.csv.write_text(render_precision_csv(report), encoding="utf-8")
    complete = report["candidate"]["complete_100_steps"] and report["performance"]["valid"]
    precise = report.get("precision", {}).get("passed", True)
    return 0 if complete and precise else 2


if __name__ == "__main__":
    raise SystemExit(main())
