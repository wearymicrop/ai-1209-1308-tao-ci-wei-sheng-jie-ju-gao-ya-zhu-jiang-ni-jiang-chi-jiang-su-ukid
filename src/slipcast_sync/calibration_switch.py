"""Evidence-driven calibration revision switch planning.

The module is intentionally free of persistence/HTTP concerns: it owns the
range-coordinate affine alignment, shadow evidence aggregation and the
promotion gate that makes every switch decision reproducible and auditable.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

from slipcast_sync.cast_accum.service import CastAccumController
from slipcast_sync.kiln_checkpoint.contracts import CalibrationProfile, RolloutEvidence
from slipcast_sync.viscosity_norm.contracts import ScaledStationFrame


DEFAULT_MIN_SAMPLES = 8
DEFAULT_MIN_WEIGHT_TOTAL = 1.0
DEFAULT_MAX_WEIGHTED_MAE = 0.25
DEFAULT_MAX_MAE_RATIO = 1.25
DEFAULT_BASELINE_FLOOR_MAE = 1e-9


@dataclass(frozen=True, slots=True)
class RolloutThresholds:
    """Criteria a staged range revision must satisfy before promotion."""

    min_samples: int = DEFAULT_MIN_SAMPLES
    min_weight_total: float = DEFAULT_MIN_WEIGHT_TOTAL
    max_weighted_mae: float = DEFAULT_MAX_WEIGHTED_MAE
    max_mae_ratio: float = DEFAULT_MAX_MAE_RATIO
    baseline_floor_mae: float = DEFAULT_BASELINE_FLOOR_MAE

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> "RolloutThresholds":
        if not raw:
            return cls()
        return cls(
            min_samples=int(raw.get("min_samples", DEFAULT_MIN_SAMPLES)),
            min_weight_total=float(raw.get("min_weight_total", DEFAULT_MIN_WEIGHT_TOTAL)),
            max_weighted_mae=float(raw.get("max_weighted_mae", DEFAULT_MAX_WEIGHTED_MAE)),
            max_mae_ratio=float(raw.get("max_mae_ratio", DEFAULT_MAX_MAE_RATIO)),
            baseline_floor_mae=float(raw.get("baseline_floor_mae", DEFAULT_BASELINE_FLOOR_MAE)),
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "min_samples": self.min_samples,
            "min_weight_total": self.min_weight_total,
            "max_weighted_mae": self.max_weighted_mae,
            "max_mae_ratio": self.max_mae_ratio,
            "baseline_floor_mae": self.baseline_floor_mae,
        }


@dataclass(frozen=True, slots=True)
class GateCheck:
    name: str
    actual: float | int | None
    threshold: float | int
    passed: bool
    detail: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "actual": self.actual,
            "threshold": self.threshold,
            "passed": bool(self.passed),
            "detail": self.detail,
        }


@dataclass(frozen=True, slots=True)
class GateReport:
    profile_id: str
    rev_seq: int
    decision: str
    checks: tuple[GateCheck, ...]
    evidence: dict[str, Any]
    thresholds: dict[str, Any]
    reason: str

    @property
    def ready(self) -> bool:
        return self.decision == "PROMOTE"

    def as_dict(self) -> dict[str, Any]:
        return {
            "profile_id": self.profile_id,
            "rev_seq": self.rev_seq,
            "decision": self.decision,
            "ready": self.ready,
            "reason": self.reason,
            "checks": [c.as_dict() for c in self.checks],
            "evidence": self.evidence,
            "thresholds": self.thresholds,
        }


def align_model_across_ranges(
    old_profile: CalibrationProfile,
    new_profile: CalibrationProfile,
    coeffs: tuple[float, float, float],
    offset: float,
) -> tuple[tuple[float, float, float], float, dict[str, Any]]:
    """Port a linear model between two feature coordinate systems.

    For channel i with z_old = (x - b_old) / s_old and
    z_new = (x - b_new) / s_new::

        z_old = (b_new - b_old) / s_old + (s_new / s_old) * z_new

    so the equivalent model in the new coordinates is
    ``c_new_i = c_old_i * s_new_i / s_old_i`` and
    ``o_new = o_old + sum_i c_old_i * (b_new_i - b_old_i) / s_old_i``.

    Predictions on identical physical readings are preserved up to float error,
    which keeps a same-named range change from silently biasing intake output.
    """
    new_coeffs: list[float] = []
    offset_terms: list[float] = []
    axes_meta: list[dict[str, float]] = []
    for i in range(3):
        s_old = abs(float(old_profile.channel_spans[i]))
        s_new = abs(float(new_profile.channel_spans[i]))
        b_old = float(old_profile.gravity_base if i == 0 else (
            old_profile.thixotropy_base if i == 1 else old_profile.pressure_base
        ))
        b_new = float(new_profile.gravity_base if i == 0 else (
            new_profile.thixotropy_base if i == 1 else new_profile.pressure_base
        ))
        safe_old = s_old if s_old > old_profile.span_floor else 1.0
        ratio = s_new / safe_old if s_new > new_profile.span_floor else 1.0
        c_new = coeffs[i] * ratio
        shift = (b_new - b_old) / safe_old
        new_coeffs.append(c_new)
        offset_terms.append(coeffs[i] * shift)
        axes_meta.append(
            {
                "axis": i,
                "span_old": s_old,
                "span_new": s_new,
                "base_old": b_old,
                "base_new": b_new,
                "span_ratio": ratio,
                "base_shift_in_old_z": shift,
                "coeff_old": float(coeffs[i]),
                "coeff_new": float(c_new),
            }
        )
    new_offset = math.fsum([float(offset), *offset_terms])
    transform = {
        "kind": "affine_range_align",
        "old_profile_id": old_profile.profile_id,
        "old_rev_seq": old_profile.rev_seq,
        "new_profile_id": new_profile.profile_id,
        "new_rev_seq": new_profile.rev_seq,
        "offset_old": float(offset),
        "offset_new": float(new_offset),
        "axes": axes_meta,
    }
    return (new_coeffs[0], new_coeffs[1], new_coeffs[2]), new_offset, transform


def compute_prediction_evidence(
    frames: Sequence[ScaledStationFrame],
    coeffs: tuple[float, float, float],
    offset: float,
) -> dict[str, float | int]:
    """Weighted prediction-error totals for live frames under one calibration."""
    weights: list[float] = []
    abs_terms: list[float] = []
    sq_terms: list[float] = []
    samples = 0
    for fr in frames:
        if fr.slot_weight <= 0.0:
            continue
        pred = CastAccumController.estimate_rate(fr.z_vector, coeffs, offset)
        err = math.fsum([pred, -fr.absorption_rate])
        w = float(fr.slot_weight)
        samples += 1
        weights.append(w)
        abs_terms.append(w * abs(err))
        sq_terms.append(w * err * err)
    return {
        "samples": samples,
        "weight_total": math.fsum(weights) if weights else 0.0,
        "abs_err_sum": math.fsum(abs_terms) if abs_terms else 0.0,
        "sq_err_sum": math.fsum(sq_terms) if sq_terms else 0.0,
    }


def evaluate_rollout_gate(
    evidence: RolloutEvidence | None,
    thresholds: RolloutThresholds | dict[str, Any] | None = None,
    *,
    profile_id: str = "",
    rev_seq: int = 0,
) -> GateReport:
    """Apply the auditable promotion criteria to accumulated shadow evidence."""
    thr = thresholds if isinstance(thresholds, RolloutThresholds) else RolloutThresholds.from_dict(thresholds)
    ev_dict = evidence.as_dict() if evidence is not None else {
        "samples": 0,
        "weight_total": 0.0,
        "weighted_mae": 0.0,
        "weighted_mse": 0.0,
        "baseline_samples": 0,
        "baseline_weighted_mae": None,
    }
    mae = evidence.weighted_mae() if evidence is not None else 0.0
    baseline_mae = evidence.baseline_weighted_mae() if evidence is not None else None

    checks: list[GateCheck] = [
        GateCheck(
            name="min_new_samples",
            actual=ev_dict["samples"],
            threshold=thr.min_samples,
            passed=int(ev_dict["samples"]) >= thr.min_samples,
            detail=f"new-range live samples {ev_dict['samples']} >= {thr.min_samples}",
        ),
        GateCheck(
            name="min_weight_total",
            actual=round(float(ev_dict["weight_total"]), 6),
            threshold=thr.min_weight_total,
            passed=float(ev_dict["weight_total"]) >= thr.min_weight_total,
            detail=f"effective weight total {ev_dict['weight_total']:.6f} >= {thr.min_weight_total}",
        ),
        GateCheck(
            name="max_weighted_mae",
            actual=round(mae, 9),
            threshold=thr.max_weighted_mae,
            passed=mae <= thr.max_weighted_mae,
            detail=f"new-range weighted MAE {mae:.6f} <= {thr.max_weighted_mae}",
        ),
    ]
    if baseline_mae is not None and baseline_mae > thr.baseline_floor_mae:
        ratio = mae / baseline_mae if baseline_mae > 0 else float("inf")
        checks.append(
            GateCheck(
                name="mae_ratio_vs_legacy",
                actual=round(ratio, 6),
                threshold=thr.max_mae_ratio,
                passed=ratio <= thr.max_mae_ratio,
                detail=(
                    f"new/legacy MAE ratio {ratio:.4f} <= {thr.max_mae_ratio} "
                    f"(new={mae:.6f}, legacy={baseline_mae:.6f})"
                ),
            )
        )
    else:
        checks.append(
            GateCheck(
                name="mae_ratio_vs_legacy",
                actual=None if baseline_mae is None else round(baseline_mae, 9),
                threshold=thr.max_mae_ratio,
                passed=True,
                detail="no meaningful legacy baseline error; absolute MAE cap governs",
            )
        )

    failed = [c.name for c in checks if not c.passed]
    decision = "PROMOTE" if not failed else "HOLD"
    reason = (
        "all rollout criteria satisfied"
        if decision == "PROMOTE"
        else f"rollout held; unmet criteria: {', '.join(failed)}"
    )
    return GateReport(
        profile_id=profile_id or (evidence.profile_id if evidence is not None else ""),
        rev_seq=rev_seq or (evidence.rev_seq if evidence is not None else 0),
        decision=decision,
        checks=tuple(checks),
        evidence=ev_dict,
        thresholds=thr.as_dict(),
        reason=reason,
    )


def prediction_drift_report(
    frames_new_span: Sequence[ScaledStationFrame],
    frames_old_span: Sequence[ScaledStationFrame],
    old_coeffs: tuple[float, float, float],
    old_offset: float,
    aligned_coeffs: tuple[float, float, float],
    aligned_offset: float,
) -> dict[str, float]:
    """Compare naive new-range weights vs range-aligned weights on one batch."""
    naive = compute_prediction_evidence(frames_new_span, old_coeffs, old_offset)
    aligned = compute_prediction_evidence(frames_new_span, aligned_coeffs, aligned_offset)
    legacy = compute_prediction_evidence(frames_old_span, old_coeffs, old_offset)
    return {
        "samples": float(naive["samples"]),
        "naive_new_range_mae": naive["abs_err_sum"] / naive["weight_total"] if naive["weight_total"] else 0.0,
        "aligned_new_range_mae": aligned["abs_err_sum"] / aligned["weight_total"] if aligned["weight_total"] else 0.0,
        "legacy_old_range_mae": legacy["abs_err_sum"] / legacy["weight_total"] if legacy["weight_total"] else 0.0,
    }
