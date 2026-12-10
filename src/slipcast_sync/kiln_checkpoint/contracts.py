from __future__ import annotations

from dataclasses import dataclass
from typing import Any


class OptimisticLockError(RuntimeError):
    """Raised when a calibration revision or snapshot transition violates lock expectations."""


@dataclass(frozen=True, slots=True)
class CalibrationProfile:
    profile_id: str
    rev_seq: int
    gravity_base: float
    thixotropy_base: float
    pressure_base: float
    channel_spans: tuple[float, float, float]
    span_floor: float = 1e-12
    step_eta: float = 0.06
    decay_beta: float = 0.98
    clip_radius: float = 1.8
    crack_residual_cap: float = 0.32
    thick_wall_bar_min: float = 21.0
    seed_coeffs: tuple[float, float, float] = (0.22, -0.15, 0.31)
    seed_offset: float = 1.85

    def serialize(self) -> dict[str, Any]:
        return {
            "profile_id": self.profile_id,
            "rev_seq": self.rev_seq,
            "gravity_base": self.gravity_base,
            "thixotropy_base": self.thixotropy_base,
            "pressure_base": self.pressure_base,
            "channel_spans": list(self.channel_spans),
            "span_floor": self.span_floor,
            "step_eta": self.step_eta,
            "decay_beta": self.decay_beta,
            "clip_radius": self.clip_radius,
            "crack_residual_cap": self.crack_residual_cap,
            "thick_wall_bar_min": self.thick_wall_bar_min,
            "seed_coeffs": list(self.seed_coeffs),
            "seed_offset": self.seed_offset,
        }

    @classmethod
    def deserialize(cls, obj: dict[str, Any]) -> CalibrationProfile:
        sp = [float(x) for x in obj["channel_spans"]]
        sc = [float(x) for x in obj.get("seed_coeffs", (0.22, -0.15, 0.31))]
        if len(sp) != 3 or len(sc) != 3:
            raise ValueError("channel_spans and seed_coeffs require exactly 3 numeric entries")
        return cls(
            profile_id=str(obj["profile_id"]),
            rev_seq=int(obj["rev_seq"]),
            gravity_base=float(obj["gravity_base"]),
            thixotropy_base=float(obj["thixotropy_base"]),
            pressure_base=float(obj["pressure_base"]),
            channel_spans=(sp[0], sp[1], sp[2]),
            span_floor=float(obj.get("span_floor", 1e-12)),
            step_eta=float(obj.get("step_eta", 0.06)),
            decay_beta=float(obj.get("decay_beta", 0.98)),
            clip_radius=float(obj.get("clip_radius", 1.8)),
            crack_residual_cap=float(obj.get("crack_residual_cap", 0.32)),
            thick_wall_bar_min=float(obj.get("thick_wall_bar_min", 21.0)),
            seed_coeffs=(sc[0], sc[1], sc[2]),
            seed_offset=float(obj.get("seed_offset", 1.85)),
        )


@dataclass(frozen=True, slots=True)
class CastSnapshot:
    snapshot_id: str
    ordinal: int
    profile_id: str
    submit_id: str
    batch_lots: tuple[str, ...]
    coeffs: tuple[float, float, float]
    offset: float
    decay_step: int
    rows_ingested: int
    state: str
    prior_snapshot_id: str | None
    recorded_at: int
    rev_seq: int = 0

    def as_payload(self) -> dict[str, Any]:
        return {
            "snapshot_id": self.snapshot_id,
            "ordinal": self.ordinal,
            "profile_id": self.profile_id,
            "rev_seq": self.rev_seq,
            "submit_id": self.submit_id,
            "batch_lots": list(self.batch_lots),
            "coeffs": list(self.coeffs),
            "offset": self.offset,
            "decay_step": self.decay_step,
            "rows_ingested": self.rows_ingested,
            "state": self.state,
            "prior_snapshot_id": self.prior_snapshot_id,
            "recorded_at": self.recorded_at,
        }


@dataclass(frozen=True, slots=True)
class CalibrationRevisionRecord:
    """One immutable published revision of a (possibly same-named) calibration."""

    profile_id: str
    rev_seq: int
    spec: CalibrationProfile
    range_fingerprint: str
    status: str
    published_at: int

    def as_payload(self, include_spec: bool = True) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "profile_id": self.profile_id,
            "rev_seq": self.rev_seq,
            "range_fingerprint": self.range_fingerprint,
            "status": self.status,
            "published_at": self.published_at,
        }
        if include_spec:
            payload["spec"] = self.spec.serialize()
        return payload


@dataclass(frozen=True, slots=True)
class RolloutEvidence:
    """Accumulated shadow-batch evidence for a staged range revision."""

    profile_id: str
    rev_seq: int
    samples: int
    weight_total: float
    abs_err_sum: float
    sq_err_sum: float
    baseline_samples: int
    baseline_weight_total: float
    baseline_abs_err_sum: float
    updated_at: int

    def weighted_mae(self) -> float:
        return self.abs_err_sum / self.weight_total if self.weight_total > 0.0 else 0.0

    def weighted_mse(self) -> float:
        return self.sq_err_sum / self.weight_total if self.weight_total > 0.0 else 0.0

    def baseline_weighted_mae(self) -> float | None:
        if self.baseline_weight_total <= 0.0:
            return None
        return self.baseline_abs_err_sum / self.baseline_weight_total

    def as_dict(self) -> dict[str, Any]:
        return {
            "profile_id": self.profile_id,
            "rev_seq": self.rev_seq,
            "samples": self.samples,
            "weight_total": round(self.weight_total, 10),
            "weighted_mae": self.weighted_mae(),
            "weighted_mse": self.weighted_mse(),
            "baseline_samples": self.baseline_samples,
            "baseline_weight_total": round(self.baseline_weight_total, 10),
            "baseline_weighted_mae": self.baseline_weighted_mae(),
            "updated_at": self.updated_at,
        }


@dataclass(frozen=True, slots=True)
class SwitchRecord:
    """Audit row for every calibration switch / promotion / rejected attempt."""

    log_id: int
    action: str
    profile_id: str
    from_rev: int | None
    to_rev: int
    ok: bool
    reason: str
    basis: dict[str, Any]
    snapshot_id: str | None
    decay_step: int | None
    ts: int

    def as_payload(self) -> dict[str, Any]:
        return {
            "log_id": self.log_id,
            "action": self.action,
            "profile_id": self.profile_id,
            "from_rev_seq": self.from_rev,
            "to_rev_seq": self.to_rev,
            "ok": self.ok,
            "reason": self.reason,
            "basis": self.basis,
            "restored_snapshot_id": self.snapshot_id,
            "restored_decay_step": self.decay_step,
            "ts": self.ts,
        }


@dataclass(frozen=True, slots=True)
class SubmitReceipt:
    submit_id: str
    content_hash: str
    snapshot_id: str
    cached_body: dict[str, Any]


@dataclass(frozen=True, slots=True)
class IsolatedMoldRow:
    iso_id: int
    batch_lot: str
    mold_slot: str
    profile_id: str
    fault_tag: str
    severity: float
    disposition: str
    created_at: int

    def as_payload(self) -> dict[str, Any]:
        return {
            "iso_id": self.iso_id,
            "batch_lot": self.batch_lot,
            "mold_slot": self.mold_slot,
            "profile_id": self.profile_id,
            "fault_tag": self.fault_tag,
            "severity": self.severity,
            "disposition": self.disposition,
            "created_at": self.created_at,
        }


@dataclass(frozen=True, slots=True)
class RollbackSummary:
    batch_lot: str
    voided_snapshots: tuple[str, ...]
    active_snapshot: CastSnapshot
    reason: str


@dataclass(frozen=True, slots=True)
class JournalEntry:
    entry_id: int
    kind: str
    subject: str
    profile_id: str
    meta: dict[str, Any]
    ts: int
