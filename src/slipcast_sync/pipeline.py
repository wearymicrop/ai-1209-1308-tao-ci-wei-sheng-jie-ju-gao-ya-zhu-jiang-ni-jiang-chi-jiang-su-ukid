from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

from slipcast_sync.calibration_switch import (
    align_model_across_ranges,
    compute_prediction_evidence,
    evaluate_rollout_gate,
)
from slipcast_sync.cast_accum.service import CastAccumController
from slipcast_sync.crack_gate.service import CrackGateArbiter
from slipcast_sync.kiln_checkpoint.contracts import CalibrationProfile, OptimisticLockError
from slipcast_sync.kiln_checkpoint.service import KilnCheckpointStore
from slipcast_sync.mold_combine.service import MoldCombineService
from slipcast_sync.slurry_intake.contracts import CutoffWindow, StationReading
from slipcast_sync.slurry_intake.service import SlurryIntakeGateway
from slipcast_sync.viscosity_norm.service import ViscosityNormEngine
from slipcast_sync.wall_audit.service import WallAuditService


def locate_fixtures_dir() -> Path:
    return Path(__file__).resolve().parents[2] / "data"


class SlipcastWorkflow:
    """High-pressure slip-casting end-to-end gradient alignment workflow."""

    def __init__(
        self,
        wal_path: str | Path = ":memory:",
        calibration_file: str | Path | None = None,
    ) -> None:
        self.store = KilnCheckpointStore(target=wal_path)
        self.intake = SlurryIntakeGateway(self.store)
        self.norm = ViscosityNormEngine(self.store)
        self.combiner = MoldCombineService()
        self.accum = CastAccumController(self.store, self.combiner)
        self.gate = CrackGateArbiter(self.store)
        self.audit = WallAuditService(
            store=self.store,
            intake=self.intake,
            norm=self.norm,
            combiner=self.combiner,
            accum=self.accum,
            gate=self.gate,
        )
        self._bootstrap_calibration(calibration_file)

    def _bootstrap_calibration(self, calibration_file: str | Path | None) -> None:
        try:
            self.store.active_profile()
            return
        except LookupError:
            pass
        cfg_path = Path(calibration_file) if calibration_file is not None else locate_fixtures_dir() / "slurry_policy.json"
        if cfg_path.is_file():
            data = json.loads(cfg_path.read_text(encoding="utf-8"))
            profile = CalibrationProfile.deserialize(data)
        else:
            profile = CalibrationProfile(
                profile_id="cal-2026-r1",
                rev_seq=1,
                gravity_base=1.82,
                thixotropy_base=1.45,
                pressure_base=16.0,
                channel_spans=(0.12, 0.35, 4.0),
            )
        self.store.publish_profile(profile)

    def shutdown(self) -> None:
        self.store.shutdown()

    def read_fixture_batch(
        self,
        batch_file: str | Path | None = None,
    ) -> tuple[str, CutoffWindow, tuple[StationReading, ...]]:
        src = Path(batch_file) if batch_file is not None else locate_fixtures_dir() / "casting_batches.json"
        doc = json.loads(src.read_text(encoding="utf-8"))
        win = CutoffWindow(cutoff_start=int(doc["cutoff_start"]), cutoff_end=int(doc["cutoff_end"]))
        rows = self.intake.load_readings(doc["readings"])
        return str(doc["submit_id"]), win, rows

    def _resolve_cal(
        self,
        profile_id: str | None,
        rev_seq: int | None,
    ) -> CalibrationProfile:
        if profile_id is not None:
            return self.store.fetch_profile(profile_id, rev_seq=rev_seq)
        if rev_seq is not None:
            active = self.store.active_profile()
            return self.store.fetch_profile(active.profile_id, rev_seq=rev_seq)
        return self.store.active_profile()

    def submit_batch(
        self,
        submit_id: str,
        readings: Sequence[StationReading],
        window: CutoffWindow,
        chunk_size: int = 4,
        profile_id: str | None = None,
        rev_seq: int | None = None,
        rollout_thresholds: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        cal = self._resolve_cal(profile_id, rev_seq)
        canonical_doc = {
            "profile_id": cal.profile_id,
            "rev_seq": cal.rev_seq,
            "cutoff_start": window.cutoff_start,
            "cutoff_end": window.cutoff_end,
            "readings": sorted(
                (r.dump() for r in readings),
                key=lambda item: (item["reading_key"], item["epoch_sec"]),
            ),
        }
        digest = self.store.hash_canonical(canonical_doc)
        prior = self.store.find_receipt(submit_id)
        if prior is not None:
            if prior.content_hash != digest:
                raise OptimisticLockError(f"submit_id {submit_id} already recorded with different content")
            cached = dict(prior.cached_body)
            cached["replayed"] = True
            return cached

        head_before = self.store.head_snapshot(cal.profile_id, rev_seq=cal.rev_seq)
        env_all = self.intake.filter_and_mask(
            readings, window, profile_id=cal.profile_id, rev_seq=cal.rev_seq
        )
        scaled_all = self.norm.scale_frames(env_all.frames, cal)
        gate_sum = self.gate.adjudicate(
            scaled_all.frames,
            coeffs=head_before.coeffs,
            offset=head_before.offset,
            profile=cal,
            record_events=True,
        )

        buf = self.accum.open_buffer(cal.profile_id, rev_seq=cal.rev_seq)
        for chunk in self.intake.slice_batches(readings, chunk_size):
            env_c = self.intake.filter_and_mask(
                chunk, window, profile_id=cal.profile_id, rev_seq=cal.rev_seq
            )
            sc_c = self.norm.scale_frames(env_c.frames, cal)
            pkt = self.combiner.pack_chunk(
                sc_c.frames,
                coeffs=buf.anchor_coeffs,
                offset=buf.anchor_offset,
                profile_id=cal.profile_id,
                lot_gains=gate_sum.lot_gains,
            )
            buf = self.accum.push_packet(buf, pkt)

        outcome = self.accum.settle(buf, profile=cal)
        agg = (
            self.combiner.materialize(buf.merged_packet)
            if buf.merged_packet is not None
            else self.combiner.reduce_frames((), buf.anchor_coeffs, buf.anchor_offset, cal.profile_id)
        )
        total_rows = head_before.rows_ingested + outcome.valid_rows
        body: dict[str, Any] = {
            "submit_id": submit_id,
            "profile_id": cal.profile_id,
            "rev_seq": cal.rev_seq,
            "replayed": False,
            "intake_stats": {
                "live": env_all.live_rows,
                "empty_slots": env_all.empty_slot_rows,
                "future_trimmed": env_all.future_trimmed,
                "expired_trimmed": env_all.expired_trimmed,
                "faulty_sensors": env_all.faulty_sensor_rows,
            },
            "aggregate": agg.as_dict(),
            "step_outcome": outcome.as_dict(),
            "crack_gate": gate_sum.as_dict(),
            "rows_ingested_total": total_rows,
        }

        rollout_block = self._accumulate_shadow_evidence(
            cal=cal,
            readings=readings,
            window=window,
            scaled_frames=scaled_all.frames,
            anchor=head_before,
            submit_id=submit_id,
            thresholds=rollout_thresholds,
        )
        if rollout_block is not None:
            body["rollout"] = rollout_block

        snap = self.store.commit_snapshot(
            submit_id=submit_id,
            profile_id=cal.profile_id,
            expected_prior_id=head_before.snapshot_id,
            batch_lots=outcome.batch_lots,
            coeffs=outcome.next_coeffs,
            offset=outcome.next_offset,
            decay_step=outcome.next_decay_step,
            rows_ingested=total_rows,
            content_hash=digest,
            response_body=body,
            rev_seq=cal.rev_seq,
        )
        body["snapshot_id"] = snap.snapshot_id
        body["snapshot_ordinal"] = snap.ordinal
        return body

    def _accumulate_shadow_evidence(
        self,
        *,
        cal: CalibrationProfile,
        readings: Sequence[StationReading],
        window: CutoffWindow,
        scaled_frames: Sequence[Any],
        anchor: Any,
        submit_id: str,
        thresholds: dict[str, Any] | None,
    ) -> dict[str, Any] | None:
        """Accumulate auditable shadow evidence when a revision is staged for rollout."""
        try:
            revision = self.store.fetch_revision(cal.profile_id, cal.rev_seq)
        except LookupError:
            return None
        if revision.status != "STAGED":
            return None

        new_stats = compute_prediction_evidence(scaled_frames, anchor.coeffs, anchor.offset)
        base_samples = base_weight = base_abs = 0.0
        baseline_info: dict[str, Any] | None = None
        pointer = self.store.current_pointer()
        if pointer is not None and (
            pointer["profile_id"] != cal.profile_id or int(pointer["rev_seq"]) != cal.rev_seq
        ):
            try:
                base_cal = self.store.fetch_profile(
                    str(pointer["profile_id"]), rev_seq=int(pointer["rev_seq"])
                )
                base_head = self.store.head_snapshot(
                    base_cal.profile_id, rev_seq=base_cal.rev_seq
                )
                base_env = self.intake.filter_and_mask(
                    readings,
                    window,
                    profile_id=base_cal.profile_id,
                    rev_seq=base_cal.rev_seq,
                )
                base_scaled = self.norm.scale_frames(base_env.frames, base_cal)
                base_stats = compute_prediction_evidence(
                    base_scaled.frames, base_head.coeffs, base_head.offset
                )
                base_samples = int(base_stats["samples"])
                base_weight = float(base_stats["weight_total"])
                base_abs = float(base_stats["abs_err_sum"])
                baseline_info = {
                    "profile_id": base_cal.profile_id,
                    "rev_seq": base_cal.rev_seq,
                    "weighted_mae": (
                        base_abs / base_weight if base_weight > 0 else 0.0
                    ),
                }
            except LookupError:
                baseline_info = None

        evidence = self.store.record_rollout_evidence(
            cal.profile_id,
            cal.rev_seq,
            samples=int(new_stats["samples"]),
            weight_total=float(new_stats["weight_total"]),
            abs_err_sum=float(new_stats["abs_err_sum"]),
            sq_err_sum=float(new_stats["sq_err_sum"]),
            baseline_samples=base_samples,
            baseline_weight_total=base_weight,
            baseline_abs_err_sum=base_abs,
            journal_meta={"submit_id": submit_id},
        )
        gate = evaluate_rollout_gate(
            evidence,
            thresholds,
            profile_id=cal.profile_id,
            rev_seq=cal.rev_seq,
        )
        return {
            "status": revision.status,
            "evidence": evidence.as_dict(),
            "baseline": baseline_info,
            "gate": gate.as_dict(),
            "hint": "New-range predictions run in shadow; promote only after the gate passes.",
        }

    def publish_calibration(
        self,
        profile: CalibrationProfile,
        expected_rev: int | None = None,
        *,
        activate: bool = True,
        stage: bool = False,
        port_weights: bool = True,
        reason: str = "calibration_publish",
    ) -> dict[str, Any]:
        """Publish a calibration revision, preserving prior same-named range revisions.

        With ``stage=True`` the revision is registered as STAGED (shadow rollout) and
        the online active revision is untouched. Range-aware weight porting keeps
        predictions continuous when only the measurement range/bases changed.
        """
        make_active = bool(activate) and not bool(stage)

        source_head = None
        source_profile = None
        prior_revs = self.store.list_revisions(profile.profile_id)
        if prior_revs:
            predecessor = max(prior_revs, key=lambda r: r.rev_seq)
            source_profile = predecessor.spec
            try:
                source_head = self.store.head_snapshot(
                    profile.profile_id, rev_seq=predecessor.rev_seq
                )
            except LookupError:
                source_head = None

        self.store.publish_profile(
            profile,
            expected_rev=expected_rev,
            make_active=make_active,
            revision_status="STAGED" if stage else None,
        )

        migration: dict[str, Any] | None = None
        if port_weights and source_head is not None and source_profile is not None:
            if source_head.rev_seq != profile.rev_seq:
                aligned_c, aligned_o, transform = align_model_across_ranges(
                    source_profile, profile, source_head.coeffs, source_head.offset
                )
                mig = self.store.insert_migration_snapshot(
                    profile_id=profile.profile_id,
                    rev_seq=profile.rev_seq,
                    source_rev_seq=source_head.rev_seq,
                    source_snapshot_id=source_head.snapshot_id,
                    coeffs=aligned_c,
                    offset=aligned_o,
                    decay_step=source_head.decay_step,
                    rows_ingested=source_head.rows_ingested,
                    transform=transform,
                )
                migration = {"snapshot": mig.as_payload(), "transform": transform}

        if stage:
            self.store.record_rollout_evidence(
                profile.profile_id, profile.rev_seq,
                samples=0, weight_total=0.0, abs_err_sum=0.0, sq_err_sum=0.0,
            )
            evidence = self.store.fetch_rollout_evidence(profile.profile_id, profile.rev_seq)
            rollout = evidence.as_dict() if evidence is not None else None
        else:
            rollout = None

        revision = self.store.fetch_revision(profile.profile_id, profile.rev_seq)
        return {
            "published": True,
            "reason": reason,
            "profile": profile.serialize(),
            "revision": revision.as_payload(),
            "activated": make_active,
            "staged": bool(stage),
            "active_pointer": self.store.current_pointer(),
            "migration": migration,
            "rollout_evidence": rollout,
            "active": self.status_payload(),
        }

    def switch_calibration(
        self,
        profile_id: str,
        rev_seq: int | None = None,
        *,
        expected_profile_id: str | None = None,
        expected_rev_seq: int | None = None,
        reason: str = "manual_switch",
        basis: dict[str, Any] | None = None,
        action: str = "SWITCH",
    ) -> dict[str, Any]:
        """Atomically switch online calibration to an exact revision.

        The target revision's own checkpoint chain is restored, so the original
        coefficients and decay step resume immediately. Any lock/lookup failure is
        audited and the previously active version remains in service.
        """
        if rev_seq is None:
            rev_seq = self.store.latest_rev_seq(profile_id)
        pointer_before = self.store.current_pointer()
        try:
            cal, head, record = self.store.switch_active_revision(
                profile_id,
                int(rev_seq),
                action=action,
                reason=reason,
                basis=basis,
                expected_profile_id=expected_profile_id,
                expected_rev_seq=expected_rev_seq,
            )
        except (LookupError, OptimisticLockError) as exc:
            try:
                self.store.log_switch_attempt(
                    action,
                    profile_id,
                    int(rev_seq),
                    ok=False,
                    reason=str(exc),
                    basis={
                        "error_type": type(exc).__name__,
                        "expected_profile_id": expected_profile_id,
                        "expected_rev_seq": expected_rev_seq,
                        "pointer_before": pointer_before,
                    },
                    from_rev=pointer_before.get("rev_seq") if pointer_before else None,
                )
            except Exception:  # audit failure must not mask the original switch error
                pass
            raise
        return {
            "switched": True,
            "decision": "ACTIVATED",
            "action": action,
            "active": cal.serialize(),
            "restored_snapshot": head.as_payload(),
            "switch_record": record.as_payload(),
            "status": self.status_payload(),
        }

    def evaluate_rollout(
        self,
        profile_id: str,
        rev_seq: int,
        thresholds: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        evidence = self.store.fetch_rollout_evidence(profile_id, int(rev_seq))
        report = evaluate_rollout_gate(
            evidence, thresholds, profile_id=profile_id, rev_seq=int(rev_seq)
        )
        revision = self.store.fetch_revision(profile_id, int(rev_seq))
        return {"revision": revision.as_payload(include_spec=False), "gate": report.as_dict()}

    def promote_calibration(
        self,
        profile_id: str,
        rev_seq: int,
        *,
        force: bool = False,
        reason: str = "evidence_gate_promote",
        thresholds: dict[str, Any] | None = None,
        expected_profile_id: str | None = None,
        expected_rev_seq: int | None = None,
    ) -> dict[str, Any]:
        """Promote a staged revision when its evidence gate passes.

        When the gate is unmet and ``force`` is false, the switch is NOT performed:
        the old version stays active and the HOLD decision with its checks is
        recorded as the queryable basis.
        """
        evaluation = self.evaluate_rollout(profile_id, rev_seq, thresholds)
        gate = evaluation["gate"]
        if gate["decision"] != "PROMOTE" and not force:
            record = self.store.log_switch_attempt(
                "PROMOTE",
                profile_id,
                int(rev_seq),
                ok=False,
                reason=gate["reason"],
                basis={"gate": gate},
            )
            return {
                "promoted": False,
                "decision": "HELD",
                "gate": gate,
                "switch_record": record.as_payload(),
                "active": self.status_payload(),
            }
        basis = {"gate": gate, "forced": bool(force)}
        switched = self.switch_calibration(
            profile_id,
            int(rev_seq),
            action="PROMOTE",
            reason=reason if reason else gate["reason"],
            basis=basis,
            expected_profile_id=expected_profile_id,
            expected_rev_seq=expected_rev_seq,
        )
        switched["promoted"] = True
        switched["gate"] = gate
        switched["forced"] = bool(force)
        return switched

    def abort_rollout(
        self,
        profile_id: str,
        rev_seq: int,
        reason: str = "rollout_aborted_by_operator",
    ) -> dict[str, Any]:
        revision = self.store.set_revision_status(profile_id, int(rev_seq), "ABANDONED")
        record = self.store.log_switch_attempt(
            "ABORT",
            profile_id,
            int(rev_seq),
            ok=True,
            reason=reason,
            basis={"status": "ABANDONED"},
        )
        return {
            "aborted": True,
            "revision": revision.as_payload(),
            "switch_record": record.as_payload(),
            "active": self.status_payload(),
        }

    def list_calibration_versions(self, profile_id: str | None = None) -> dict[str, Any]:
        versions: list[dict[str, Any]] = []
        for rev in self.store.list_revisions(profile_id):
            item = rev.as_payload()
            try:
                head = self.store.head_snapshot(rev.profile_id, rev.rev_seq)
                item["head_snapshot"] = head.as_payload()
            except LookupError:
                item["head_snapshot"] = None
            evidence = self.store.fetch_rollout_evidence(rev.profile_id, rev.rev_seq)
            item["rollout_evidence"] = evidence.as_dict() if evidence is not None else None
            versions.append(item)
        return {
            "active_pointer": self.store.current_pointer(),
            "versions": versions,
            "switch_log": [r.as_payload() for r in self.store.fetch_switch_log(limit=50)],
        }

    def journal_payload(self, limit: int = 100) -> dict[str, Any]:
        return {
            "journal": [
                {
                    "entry_id": e.entry_id,
                    "kind": e.kind,
                    "subject": e.subject,
                    "profile_id": e.profile_id,
                    "meta": e.meta,
                    "ts": e.ts,
                }
                for e in self.store.fetch_journal(limit=limit)
            ],
            "switch_log": [r.as_payload() for r in self.store.fetch_switch_log(limit=limit)],
        }

    def predict_batch(
        self,
        readings: Sequence[StationReading],
        window: CutoffWindow,
        profile_id: str | None = None,
        rev_seq: int | None = None,
    ) -> dict[str, Any]:
        """Read-only prediction probe using a revision's restored/current head."""
        cal = self._resolve_cal(profile_id, rev_seq)
        head = self.store.head_snapshot(cal.profile_id, rev_seq=cal.rev_seq)
        env = self.intake.filter_and_mask(
            readings, window, profile_id=cal.profile_id, rev_seq=cal.rev_seq
        )
        scaled = self.norm.scale_frames(env.frames, cal)
        predictions: list[dict[str, Any]] = []
        for fr in scaled.frames:
            if fr.slot_weight <= 0.0:
                predictions.append(
                    {
                        "reading_key": fr.reading_key,
                        "mold_slot": fr.mold_slot,
                        "batch_lot": fr.batch_lot,
                        "z_vector": list(fr.z_vector),
                        "predicted_rate": None,
                        "actual_rate": None,
                        "slot_weight": 0.0,
                        "mask_tag": "MASKED",
                    }
                )
                continue
            pred = CastAccumController.estimate_rate(fr.z_vector, head.coeffs, head.offset)
            predictions.append(
                {
                    "reading_key": fr.reading_key,
                    "mold_slot": fr.mold_slot,
                    "batch_lot": fr.batch_lot,
                    "z_vector": list(fr.z_vector),
                    "predicted_rate": pred,
                    "actual_rate": fr.absorption_rate,
                    "abs_error": abs(pred - fr.absorption_rate),
                    "slot_weight": fr.slot_weight,
                    "mask_tag": "LIVE",
                }
            )
        stats = compute_prediction_evidence(scaled.frames, head.coeffs, head.offset)
        w_total = float(stats["weight_total"])
        return {
            "profile_id": cal.profile_id,
            "rev_seq": cal.rev_seq,
            "range_fingerprint": self.store.range_fingerprint(cal),
            "channel_spans": list(cal.channel_spans),
            "pressure_base": cal.pressure_base,
            "anchor": {
                "coeffs": list(head.coeffs),
                "offset": head.offset,
                "decay_step": head.decay_step,
                "snapshot_id": head.snapshot_id,
            },
            "predictions": predictions,
            "evidence": {
                "samples": int(stats["samples"]),
                "weight_total": w_total,
                "weighted_mae": float(stats["abs_err_sum"]) / w_total if w_total > 0 else 0.0,
                "weighted_mse": float(stats["sq_err_sum"]) / w_total if w_total > 0 else 0.0,
            },
        }

    def rollback_lot(
        self,
        batch_lot: str,
        reason: str,
        profile_id: str | None = None,
        rev_seq: int | None = None,
    ) -> dict[str, Any]:
        summary = self.store.rollback_lot(
            batch_lot=batch_lot,
            reason=reason,
            profile_id=profile_id,
            rev_seq=rev_seq,
        )
        return {
            "batch_lot": summary.batch_lot,
            "reason": summary.reason,
            "voided_snapshots": list(summary.voided_snapshots),
            "active_snapshot": summary.active_snapshot.as_payload(),
        }

    def status_payload(self) -> dict[str, Any]:
        cal = self.store.active_profile()
        head = self.store.head_snapshot(cal.profile_id, rev_seq=cal.rev_seq)
        pointer = self.store.current_pointer()
        return {
            "healthy": True,
            "component": "slipcast_sync",
            "profile_id": cal.profile_id,
            "rev_seq": cal.rev_seq,
            "range_fingerprint": self.store.range_fingerprint(cal),
            "channel_spans": list(cal.channel_spans),
            "active_pointer": pointer,
            "snapshot_id": head.snapshot_id,
            "snapshot_ordinal": head.ordinal,
            "decay_step": head.decay_step,
        }

    # Vocabulary aliases for the same atomic switch entry point.
    switch_profile = switch_calibration
    switch_calibration_version = switch_calibration
    activate_calibration = switch_calibration
    restore_calibration = switch_calibration
    rollback_calibration = switch_calibration
    publish_calibration_revision = publish_calibration
