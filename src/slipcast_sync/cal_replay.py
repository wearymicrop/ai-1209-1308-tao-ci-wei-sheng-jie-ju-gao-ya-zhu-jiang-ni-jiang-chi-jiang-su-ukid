"""Deterministic end-to-end replay of the same-name range-change switch story.

Covers: old-version training -> same-name range revision -> shadow evidence
gate (HOLD then PROMOTE) -> switch back restoring original weights/step ->
continued training -> failed switch retains the old version -> chunked vs
whole-batch weight/step agreement -> auditable journal/switch log.
"""

from __future__ import annotations

import math
from typing import Any

from slipcast_sync.calibration_switch import prediction_drift_report
from slipcast_sync.kiln_checkpoint.contracts import CalibrationProfile, OptimisticLockError
from slipcast_sync.pipeline import SlipcastWorkflow


def _close(value: float, expected: float, tol: float = 1e-9) -> bool:
    return math.isfinite(value) and abs(value - expected) <= tol * max(1.0, abs(expected))


def run_calibration_replay(wf: SlipcastWorkflow) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []

    def record(name: str, passed: bool, detail: Any = None) -> bool:
        checks.append({"name": name, "passed": bool(passed), "detail": detail})
        return bool(passed)

    submit_id, window, rows = wf.read_fixture_batch()
    pid = wf.status_payload()["profile_id"]
    old_rev = wf.status_payload()["rev_seq"]
    old_spans = list(wf.store.active_profile().channel_spans)

    # 1) Train the legacy range revision over two batches.
    wf.submit_batch("replay-old-1", rows, window, chunk_size=3)
    wf.submit_batch("replay-old-2", rows, window, chunk_size=3)
    old_head = wf.store.head_snapshot(pid, rev_seq=old_rev)
    w_old = tuple(old_head.coeffs)
    o_old = old_head.offset
    step_old = old_head.decay_step
    record("legacy_training_advances_step", step_old == 2, {"decay_step": step_old})

    legacy_pred = wf.predict_batch(rows, window)
    legacy_mae = legacy_pred["evidence"]["weighted_mae"]

    # 2) Publish the same-named calibration with a changed pressure range, staged.
    new_rev = old_rev + 1
    new_profile = CalibrationProfile(
        profile_id=pid,
        rev_seq=new_rev,
        gravity_base=1.82,
        thixotropy_base=1.45,
        pressure_base=18.0,
        channel_spans=(0.12, 0.35, 8.0),
        seed_coeffs=(0.22, -0.15, 0.31),
        seed_offset=1.85,
    )
    published = wf.publish_calibration(
        new_profile, stage=True, port_weights=True, reason="replay_same_name_range_change"
    )
    migration = published["migration"]["snapshot"]
    aligned_c = tuple(migration["coeffs"])
    aligned_o = migration["offset"]
    record("staged_revision_keeps_old_active", wf.status_payload()["rev_seq"] == old_rev,
           {"active_rev": wf.status_payload()["rev_seq"]})
    record("migration_inherits_legacy_step", migration["decay_step"] == step_old,
           {"migrated_step": migration["decay_step"], "legacy_step": step_old})

    # 3) Quantify naive drift vs range-aligned prediction on identical readings.
    new_cal = wf.store.fetch_profile(pid, rev_seq=new_rev)
    old_cal = wf.store.fetch_profile(pid, rev_seq=old_rev)
    env_new = wf.intake.filter_and_mask(rows, window, profile_id=pid, rev_seq=new_rev)
    frames_new = wf.norm.scale_frames(env_new.frames, new_cal).frames
    env_old = wf.intake.filter_and_mask(rows, window, profile_id=pid, rev_seq=old_rev)
    frames_old = wf.norm.scale_frames(env_old.frames, old_cal).frames
    drift = prediction_drift_report(frames_new, frames_old, w_old, o_old, aligned_c, aligned_o)
    record("naive_new_range_drifts", drift["naive_new_range_mae"] > 3 * max(legacy_mae, 1e-6), drift)
    record("aligned_new_range_matches_legacy",
           _close(drift["aligned_new_range_mae"], drift["legacy_old_range_mae"], tol=1e-6)
           or drift["aligned_new_range_mae"] < 0.05, drift)

    # 4) Gate starts HOLD without enough new samples.
    held0 = wf.evaluate_rollout(pid, new_rev, {"min_samples": 20, "max_weighted_mae": 0.25})
    record("gate_holds_before_evidence", held0["gate"]["decision"] == "HOLD", held0["gate"])
    held_promote = wf.promote_calibration(pid, new_rev, thresholds={"min_samples": 20}, reason="replay_early_promote_should_hold")
    record("promote_returns_held_and_keeps_old", held_promote["decision"] == "HELD"
           and wf.status_payload()["rev_seq"] == old_rev, held_promote.get("gate"))

    # 5) Feed new-range samples through the existing batch submission entry
    #    with varied chunk sizes; evidence accumulates and the shadow chain trains.
    shadow_responses = []
    for idx, chunk_size in enumerate((3, 1, 100), start=1):
        resp = wf.submit_batch(
            f"replay-shadow-{idx}", rows, window,
            chunk_size=chunk_size, profile_id=pid, rev_seq=new_rev,
        )
        shadow_responses.append({
            "submit_id": resp["submit_id"],
            "chunk_size": chunk_size,
            "next_decay_step": resp["step_outcome"]["next_decay_step"],
            "rollout_decision": resp.get("rollout", {}).get("gate", {}).get("decision"),
            "evidence_samples": resp.get("rollout", {}).get("evidence", {}).get("samples"),
        })
    evidence = wf.store.fetch_rollout_evidence(pid, new_rev)
    record("shadow_evidence_accumulates", evidence is not None and evidence.samples >= 20,
           evidence.as_dict() if evidence else None)

    # 6) Gate passes -> promotion switches online to the new range.
    promoted = wf.promote_calibration(
        pid, new_rev,
        thresholds={"min_samples": 20, "max_weighted_mae": 0.25, "max_mae_ratio": 2.0},
        reason="replay_evidence_gate_promote",
    )
    record("promotion_activates_new_revision", promoted.get("promoted") is True
           and wf.status_payload()["rev_seq"] == new_rev, promoted.get("gate"))

    # 7) Switch back to the old revision: original weights and step restored.
    back = wf.switch_calibration(
        pid, old_rev, reason="replay_switch_back_to_legacy_range",
        basis={"scenario": "cal_replay"},
    )
    restored = back["restored_snapshot"]
    record("switch_back_restores_weights",
           all(_close(a, b, 1e-12) for a, b in zip(restored["coeffs"], w_old)),
           {"restored_coeffs": restored["coeffs"], "original_coeffs": list(w_old)})
    record("switch_back_restores_step", restored["decay_step"] == step_old,
           {"restored_step": restored["decay_step"], "original_step": step_old})
    record("active_calibration_is_old_range",
           wf.status_payload()["rev_seq"] == old_rev
           and list(wf.store.active_profile().channel_spans) == old_spans,
           {"spans": list(wf.store.active_profile().channel_spans)})

    # 8) Continue training on the restored old version from the restored step.
    cont = wf.submit_batch("replay-old-cont", rows, window, chunk_size=2)
    so = cont["step_outcome"]
    record("continue_from_restored_anchor",
           all(_close(a, b, 1e-12) for a, b in zip(so["prior_coeffs"], w_old))
           and so["prior_offset"] == o_old and so["next_decay_step"] == step_old + 1,
           {"restored_step": restored["decay_step"], "next_step": so["next_decay_step"]})
    old_head_after = wf.store.head_snapshot(pid, rev_seq=old_rev)
    record("old_chain_advances_after_switch_back", old_head_after.decay_step == step_old + 1,
           {"decay_step": old_head_after.decay_step})

    # 9) Failed switches must retain the old online version.
    before_fail = wf.status_payload()
    missing_err = None
    try:
        wf.switch_calibration(pid, 99, reason="replay_missing_revision")
    except LookupError as exc:
        missing_err = str(exc)
    lock_err = None
    try:
        wf.switch_calibration(pid, old_rev, expected_rev_seq=old_rev + 7,
                              reason="replay_stale_lock")
    except OptimisticLockError as exc:
        lock_err = str(exc)
    after_fail = wf.status_payload()
    record("missing_target_switch_rejected", missing_err is not None, missing_err)
    record("stale_lock_switch_rejected", lock_err is not None, lock_err)
    record("old_version_retained_after_failures",
           after_fail["rev_seq"] == old_rev and after_fail["snapshot_id"] == old_head_after.snapshot_id
           and after_fail["decay_step"] == step_old + 1,
           {"before": before_fail, "after": after_fail})

    # 10) Chunked vs whole-batch submission agree on weights and step.
    consistency = _chunk_vs_whole_consistency(rows, window)
    record("chunk_and_whole_weights_steps_agree", consistency["agree"], consistency)

    # 11) Decision basis is queryable in the journal / switch log.
    bundle = wf.journal_payload(limit=200)
    kinds = {e["kind"] for e in bundle["journal"]}
    required_kinds = {
        "PROFILE_PUBLISHED",
        "CALIBRATION_RANGE_MIGRATED",
        "ROLLOUT_EVIDENCE",
        "CALIBRATION_PROMOTED",
        "CALIBRATION_SWITCH",
        "CALIBRATION_SWITCH_REJECTED",
    }
    record("audit_basis_queryable", required_kinds.issubset(kinds),
           {"kinds": sorted(kinds), "switch_log_count": len(bundle["switch_log"])})

    ok = all(c["passed"] for c in checks)
    return {
        "mode": "cal-replay",
        "ok": ok,
        "scenario": {
            "profile_id": pid,
            "old_rev_seq": old_rev,
            "new_rev_seq": new_rev,
            "old_spans": old_spans,
            "new_spans": list(new_profile.channel_spans),
            "legacy_mae": legacy_mae,
            "range_drift": drift,
            "old_weights": list(w_old),
            "old_decay_step": step_old,
            "shadow_batches": shadow_responses,
            "evidence": evidence.as_dict() if evidence else None,
        },
        "checks": checks,
    }


def _chunk_vs_whole_consistency(rows, window) -> dict[str, Any]:
    """Two independent workflows: chunk_size=1 vs one whole-batch submission."""
    wf_chunk = SlipcastWorkflow(":memory:")
    wf_full = SlipcastWorkflow(":memory:")
    try:
        sub_c = wf_chunk.submit_batch("consistency-chunk", rows, window, chunk_size=1)
        sub_f = wf_full.submit_batch("consistency-whole", rows, window, chunk_size=max(1, len(rows)))
        oc = sub_c["step_outcome"]
        of = sub_f["step_outcome"]
        coeff_gap = max(abs(a - b) for a, b in zip(oc["next_coeffs"], of["next_coeffs"]))
        offset_gap = abs(oc["next_offset"] - of["next_offset"])
        step_equal = oc["next_decay_step"] == of["next_decay_step"] == 1
        snap_c = wf_chunk.store.head_snapshot(
            wf_chunk.status_payload()["profile_id"], rev_seq=1
        )
        snap_f = wf_full.store.head_snapshot(
            wf_full.status_payload()["profile_id"], rev_seq=1
        )
        snap_gap = max(
            max(abs(a - b) for a, b in zip(snap_c.coeffs, snap_f.coeffs)),
            abs(snap_c.offset - snap_f.offset),
        )
        agree = coeff_gap <= 1e-12 and offset_gap <= 1e-12 and step_equal and snap_gap <= 1e-12
        return {
            "agree": agree,
            "coeff_gap": coeff_gap,
            "offset_gap": offset_gap,
            "chunk_next_step": oc["next_decay_step"],
            "whole_next_step": of["next_decay_step"],
            "committed_snapshot_gap": snap_gap,
        }
    finally:
        wf_chunk.shutdown()
        wf_full.shutdown()
