from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from pathlib import Path
from typing import Any

from slipcast_sync.kiln_checkpoint.contracts import (
    CalibrationProfile,
    CalibrationRevisionRecord,
    CastSnapshot,
    IsolatedMoldRow,
    JournalEntry,
    OptimisticLockError,
    RollbackSummary,
    RolloutEvidence,
    SubmitReceipt,
    SwitchRecord,
)

DDL_STATEMENTS = (
    "CREATE TABLE IF NOT EXISTS cast_calibration_vers ("
    "profile_id TEXT PRIMARY KEY, rev_seq INTEGER NOT NULL, active_flag INTEGER NOT NULL, "
    "spec_blob TEXT NOT NULL, modified_at INTEGER NOT NULL)",
    "CREATE TABLE IF NOT EXISTS cast_ckpt_snapshots ("
    "ordinal INTEGER PRIMARY KEY AUTOINCREMENT, snapshot_id TEXT UNIQUE NOT NULL, "
    "profile_id TEXT NOT NULL, rev_seq INTEGER NOT NULL DEFAULT 1, submit_id TEXT NOT NULL, "
    "lots_blob TEXT NOT NULL, coeffs_blob TEXT NOT NULL, offset_val REAL NOT NULL, "
    "decay_step INTEGER NOT NULL, rows_ingested INTEGER NOT NULL, state TEXT NOT NULL, "
    "prior_snapshot_id TEXT, recorded_at INTEGER NOT NULL)",
    "CREATE TABLE IF NOT EXISTS cast_receipt_log ("
    "submit_id TEXT PRIMARY KEY, content_hash TEXT NOT NULL, snapshot_id TEXT NOT NULL, "
    "body_blob TEXT NOT NULL, recorded_at INTEGER NOT NULL)",
    "CREATE TABLE IF NOT EXISTS cast_isolated_molds ("
    "iso_id INTEGER PRIMARY KEY AUTOINCREMENT, batch_lot TEXT NOT NULL, mold_slot TEXT NOT NULL, "
    "profile_id TEXT NOT NULL, fault_tag TEXT NOT NULL, severity REAL NOT NULL, "
    "disposition TEXT NOT NULL, created_at INTEGER NOT NULL)",
    "CREATE TABLE IF NOT EXISTS cast_event_journal ("
    "entry_id INTEGER PRIMARY KEY AUTOINCREMENT, kind TEXT NOT NULL, subject TEXT NOT NULL, "
    "profile_id TEXT NOT NULL, meta_blob TEXT NOT NULL, ts INTEGER NOT NULL)",
    "CREATE TABLE IF NOT EXISTS cast_calibration_revisions ("
    "profile_id TEXT NOT NULL, rev_seq INTEGER NOT NULL, spec_blob TEXT NOT NULL, "
    "range_fingerprint TEXT NOT NULL, status TEXT NOT NULL, published_at INTEGER NOT NULL, "
    "PRIMARY KEY (profile_id, rev_seq))",
    "CREATE TABLE IF NOT EXISTS cast_rollout_evidence ("
    "profile_id TEXT NOT NULL, rev_seq INTEGER NOT NULL, samples INTEGER NOT NULL DEFAULT 0, "
    "weight_total REAL NOT NULL DEFAULT 0.0, abs_err_sum REAL NOT NULL DEFAULT 0.0, "
    "sq_err_sum REAL NOT NULL DEFAULT 0.0, baseline_samples INTEGER NOT NULL DEFAULT 0, "
    "baseline_weight_total REAL NOT NULL DEFAULT 0.0, baseline_abs_err_sum REAL NOT NULL DEFAULT 0.0, "
    "updated_at INTEGER NOT NULL, PRIMARY KEY (profile_id, rev_seq))",
    "CREATE TABLE IF NOT EXISTS cast_switch_log ("
    "log_id INTEGER PRIMARY KEY AUTOINCREMENT, action TEXT NOT NULL, profile_id TEXT NOT NULL, "
    "from_rev INTEGER, to_rev INTEGER NOT NULL, ok INTEGER NOT NULL, reason TEXT NOT NULL, "
    "basis_blob TEXT NOT NULL, snapshot_id TEXT, decay_step INTEGER, ts INTEGER NOT NULL)",
    "CREATE TABLE IF NOT EXISTS cast_meta ("
    "key TEXT PRIMARY KEY, value_blob TEXT NOT NULL)",
)

ACTIVE_POINTER_KEY = "active_pointer"


class KilnCheckpointStore:
    """Persistent SQLite WAL store for slip-casting calibration profiles and snapshots."""

    def __init__(self, target: str | Path = ":memory:") -> None:
        self._target = str(target)
        self._db = sqlite3.connect(self._target, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        if self._target != ":memory:":
            self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA synchronous=NORMAL")
        for stmt in DDL_STATEMENTS:
            self._db.execute(stmt)
        self._migrate_schema()
        self._db.commit()

    def shutdown(self) -> None:
        self._db.close()

    def _migrate_schema(self) -> None:
        """Add rev_seq to snapshot tables created by earlier snapshots of this project."""
        cols = {str(r["name"]) for r in self._db.execute("PRAGMA table_info(cast_ckpt_snapshots)")}
        if "rev_seq" not in cols:
            self._db.execute(
                "ALTER TABLE cast_ckpt_snapshots ADD COLUMN rev_seq INTEGER NOT NULL DEFAULT 1"
            )

    @staticmethod
    def hash_canonical(data: Any) -> str:
        encoded = json.dumps(data, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    @classmethod
    def range_fingerprint(cls, profile: CalibrationProfile) -> str:
        """Stable fingerprint of the coordinate system a calibration revision predicts in."""
        return cls.hash_canonical(
            {
                "bases": [
                    float(profile.gravity_base),
                    float(profile.thixotropy_base),
                    float(profile.pressure_base),
                ],
                "spans": [float(x) for x in profile.channel_spans],
                "span_floor": float(profile.span_floor),
            }
        )

    def publish_profile(
        self,
        profile: CalibrationProfile,
        expected_rev: int | None = None,
        make_active: bool = True,
        revision_status: str | None = None,
    ) -> CalibrationProfile:
        ts = int(time.time())
        fingerprint = self.range_fingerprint(profile)
        status = revision_status or ("ACTIVE" if make_active else "STAGED")
        with self._db:
            cur = self._db.execute(
                "SELECT rev_seq FROM cast_calibration_vers WHERE active_flag = 1"
            ).fetchone()
            live_rev = int(cur["rev_seq"]) if cur is not None else 0
            if expected_rev is not None and live_rev != expected_rev:
                raise OptimisticLockError(
                    f"calibration lock conflict: expected rev_seq={expected_rev}, found {live_rev}"
                )
            dup = self._db.execute(
                "SELECT rev_seq FROM cast_calibration_vers WHERE profile_id = ?",
                (profile.profile_id,),
            ).fetchone()
            if dup is not None and int(dup["rev_seq"]) >= profile.rev_seq:
                raise OptimisticLockError(
                    f"profile {profile.profile_id} rev_seq {profile.rev_seq} <= stored {dup['rev_seq']}"
                )

            if make_active:
                self._db.execute("UPDATE cast_calibration_vers SET active_flag = 0 WHERE active_flag = 1")
                self._db.execute(
                    "INSERT INTO cast_calibration_vers "
                    "(profile_id, rev_seq, active_flag, spec_blob, modified_at) "
                    "VALUES (?, ?, 1, ?, ?) "
                    "ON CONFLICT(profile_id) DO UPDATE SET rev_seq = excluded.rev_seq, "
                    "active_flag = 1, spec_blob = excluded.spec_blob, modified_at = excluded.modified_at",
                    (profile.profile_id, profile.rev_seq, json.dumps(profile.serialize()), ts),
                )
                self._set_pointer(profile.profile_id, profile.rev_seq, ts)
                self._db.execute(
                    "UPDATE cast_calibration_revisions SET status = 'RETIRED' WHERE status = 'ACTIVE'"
                )
            elif dup is None:
                # A brand-new logical name published without activation still gets a main row.
                self._db.execute(
                    "INSERT INTO cast_calibration_vers "
                    "(profile_id, rev_seq, active_flag, spec_blob, modified_at) "
                    "VALUES (?, ?, 0, ?, ?)",
                    (profile.profile_id, profile.rev_seq, json.dumps(profile.serialize()), ts),
                )
            # Same-name staged revision: the existing active main row (old range spec) is
            # intentionally left untouched so the online version stays usable on failure.

            self._db.execute(
                "INSERT INTO cast_calibration_revisions "
                "(profile_id, rev_seq, spec_blob, range_fingerprint, status, published_at) "
                "VALUES (?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(profile_id, rev_seq) DO UPDATE SET spec_blob = excluded.spec_blob, "
                "range_fingerprint = excluded.range_fingerprint, status = excluded.status, "
                "published_at = excluded.published_at",
                (
                    profile.profile_id,
                    profile.rev_seq,
                    json.dumps(profile.serialize()),
                    fingerprint,
                    status,
                    ts,
                ),
            )
            self._write_journal(
                "PROFILE_PUBLISHED",
                profile.profile_id,
                profile.profile_id,
                {
                    "rev_seq": profile.rev_seq,
                    "range_fingerprint": fingerprint,
                    "status": status,
                    "channel_spans": list(profile.channel_spans),
                    "pressure_base": profile.pressure_base,
                    "make_active": bool(make_active),
                },
                ts,
            )
            has_seed = self._db.execute(
                "SELECT 1 FROM cast_ckpt_snapshots "
                "WHERE profile_id = ? AND rev_seq = ? AND state = 'ACTIVE' LIMIT 1",
                (profile.profile_id, profile.rev_seq),
            ).fetchone()
            if has_seed is None:
                seed_id = f"snap-init-{profile.profile_id}-r{profile.rev_seq}"
                self._db.execute(
                    "INSERT INTO cast_ckpt_snapshots "
                    "(snapshot_id, profile_id, rev_seq, submit_id, lots_blob, coeffs_blob, "
                    "offset_val, decay_step, rows_ingested, state, prior_snapshot_id, recorded_at) "
                    "VALUES (?, ?, ?, ?, '[]', ?, ?, 0, 0, 'ACTIVE', NULL, ?)",
                    (
                        seed_id,
                        profile.profile_id,
                        profile.rev_seq,
                        f"init:{profile.profile_id}:r{profile.rev_seq}",
                        json.dumps(list(profile.seed_coeffs)),
                        profile.seed_offset,
                        ts,
                    ),
                )
        return profile

    def active_profile(self) -> CalibrationProfile:
        pointer = self._get_pointer()
        if pointer is not None:
            return self.fetch_profile(pointer["profile_id"], rev_seq=int(pointer["rev_seq"]))
        row = self._db.execute(
            "SELECT spec_blob FROM cast_calibration_vers WHERE active_flag = 1"
        ).fetchone()
        if row is None:
            raise LookupError("no active slip-casting calibration profile")
        return CalibrationProfile.deserialize(json.loads(row["spec_blob"]))

    def current_pointer(self) -> dict[str, Any] | None:
        """The single online revision pointer ``{"profile_id", "rev_seq", ...}``."""
        return self._get_pointer()

    def fetch_profile(self, profile_id: str, rev_seq: int | None = None) -> CalibrationProfile:
        if rev_seq is not None:
            row = self._db.execute(
                "SELECT spec_blob FROM cast_calibration_revisions WHERE profile_id = ? AND rev_seq = ?",
                (profile_id, int(rev_seq)),
            ).fetchone()
            if row is None:
                # Backward-compatible fallback: a main-table row carrying exactly this revision.
                main = self._db.execute(
                    "SELECT spec_blob, rev_seq FROM cast_calibration_vers WHERE profile_id = ?",
                    (profile_id,),
                ).fetchone()
                if main is not None and int(main["rev_seq"]) == int(rev_seq):
                    return CalibrationProfile.deserialize(json.loads(main["spec_blob"]))
                raise LookupError(
                    f"calibration revision not found: {profile_id}@r{rev_seq}"
                )
            return CalibrationProfile.deserialize(json.loads(row["spec_blob"]))
        row = self._db.execute(
            "SELECT spec_blob FROM cast_calibration_vers WHERE profile_id = ?",
            (profile_id,),
        ).fetchone()
        if row is None:
            raise LookupError(f"calibration profile not found: {profile_id}")
        return CalibrationProfile.deserialize(json.loads(row["spec_blob"]))

    def fetch_revision(self, profile_id: str, rev_seq: int) -> CalibrationRevisionRecord:
        row = self._db.execute(
            "SELECT * FROM cast_calibration_revisions WHERE profile_id = ? AND rev_seq = ?",
            (profile_id, int(rev_seq)),
        ).fetchone()
        if row is None:
            raise LookupError(f"calibration revision not found: {profile_id}@r{rev_seq}")
        return self._decode_revision(row)

    def list_revisions(self, profile_id: str | None = None) -> list[CalibrationRevisionRecord]:
        if profile_id is not None:
            rows = self._db.execute(
                "SELECT * FROM cast_calibration_revisions WHERE profile_id = ? "
                "ORDER BY profile_id ASC, rev_seq ASC",
                (profile_id,),
            ).fetchall()
        else:
            rows = self._db.execute(
                "SELECT * FROM cast_calibration_revisions ORDER BY profile_id ASC, rev_seq ASC"
            ).fetchall()
        return [self._decode_revision(r) for r in rows]

    def latest_rev_seq(self, profile_id: str) -> int:
        row = self._db.execute(
            "SELECT MAX(rev_seq) AS max_rev FROM cast_calibration_revisions WHERE profile_id = ?",
            (profile_id,),
        ).fetchone()
        if row is None or row["max_rev"] is None:
            main = self._db.execute(
                "SELECT rev_seq FROM cast_calibration_vers WHERE profile_id = ?",
                (profile_id,),
            ).fetchone()
            if main is None:
                raise LookupError(f"calibration profile not found: {profile_id}")
            return int(main["rev_seq"])
        return int(row["max_rev"])

    def head_snapshot(self, profile_id: str | None = None, rev_seq: int | None = None) -> CastSnapshot:
        if profile_id is None:
            active = self.active_profile()
            pid = active.profile_id
            eff_rev = active.rev_seq if rev_seq is None else int(rev_seq)
        else:
            pid = profile_id
            if rev_seq is None:
                main = self._db.execute(
                    "SELECT rev_seq FROM cast_calibration_vers WHERE profile_id = ?",
                    (pid,),
                ).fetchone()
                eff_rev = int(main["rev_seq"]) if main is not None else 1
            else:
                eff_rev = int(rev_seq)
        row = self._db.execute(
            "SELECT * FROM cast_ckpt_snapshots WHERE profile_id = ? AND rev_seq = ? "
            "AND state = 'ACTIVE' ORDER BY ordinal DESC LIMIT 1",
            (pid, eff_rev),
        ).fetchone()
        if row is None:
            raise LookupError(f"no active snapshot for calibration {pid}@r{eff_rev}")
        return self._decode_snapshot(row)

    def find_receipt(self, submit_id: str) -> SubmitReceipt | None:
        row = self._db.execute(
            "SELECT submit_id, content_hash, snapshot_id, body_blob FROM cast_receipt_log WHERE submit_id = ?",
            (submit_id,),
        ).fetchone()
        if row is None:
            return None
        return SubmitReceipt(
            submit_id=str(row["submit_id"]),
            content_hash=str(row["content_hash"]),
            snapshot_id=str(row["snapshot_id"]),
            cached_body=json.loads(row["body_blob"]),
        )

    def commit_snapshot(
        self,
        submit_id: str,
        profile_id: str,
        expected_prior_id: str | None,
        batch_lots: tuple[str, ...],
        coeffs: tuple[float, float, float],
        offset: float,
        decay_step: int,
        rows_ingested: int,
        content_hash: str,
        response_body: dict[str, Any],
        rev_seq: int | None = None,
    ) -> CastSnapshot:
        ts = int(time.time())
        eff_rev = self._resolve_rev(profile_id, rev_seq)
        with self._db:
            prior_rec = self._db.execute(
                "SELECT content_hash, snapshot_id FROM cast_receipt_log WHERE submit_id = ?",
                (submit_id,),
            ).fetchone()
            if prior_rec is not None:
                if str(prior_rec["content_hash"]) != content_hash:
                    raise OptimisticLockError(f"submit_id {submit_id} reused with divergent payload")
                snap = self._db.execute(
                    "SELECT * FROM cast_ckpt_snapshots WHERE snapshot_id = ?",
                    (str(prior_rec["snapshot_id"]),),
                ).fetchone()
                if snap is not None:
                    return self._decode_snapshot(snap)

            head = self._db.execute(
                "SELECT snapshot_id FROM cast_ckpt_snapshots WHERE profile_id = ? AND rev_seq = ? "
                "AND state = 'ACTIVE' ORDER BY ordinal DESC LIMIT 1",
                (profile_id, eff_rev),
            ).fetchone()
            head_id = str(head["snapshot_id"]) if head is not None else None
            if expected_prior_id is not None and head_id != expected_prior_id:
                raise OptimisticLockError(
                    f"snapshot head moved: expected {expected_prior_id}, actual {head_id}"
                )

            snap_id = f"snap-{profile_id}-{submit_id}-{content_hash[:8]}"
            sorted_lots = sorted(set(batch_lots))
            self._db.execute(
                "INSERT INTO cast_ckpt_snapshots "
                "(snapshot_id, profile_id, rev_seq, submit_id, lots_blob, coeffs_blob, offset_val, "
                "decay_step, rows_ingested, state, prior_snapshot_id, recorded_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'ACTIVE', ?, ?)",
                (
                    snap_id,
                    profile_id,
                    eff_rev,
                    submit_id,
                    json.dumps(sorted_lots),
                    json.dumps(list(coeffs)),
                    float(offset),
                    int(decay_step),
                    int(rows_ingested),
                    head_id,
                    ts,
                ),
            )
            cached = dict(response_body)
            cached["snapshot_id"] = snap_id
            self._db.execute(
                "INSERT INTO cast_receipt_log (submit_id, content_hash, snapshot_id, body_blob, recorded_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (submit_id, content_hash, snap_id, json.dumps(cached), ts),
            )
            self._write_journal(
                "SNAPSHOT_COMMITTED",
                snap_id,
                profile_id,
                {"submit_id": submit_id, "lots": sorted_lots, "rev_seq": eff_rev},
                ts,
            )
            row = self._db.execute("SELECT * FROM cast_ckpt_snapshots WHERE snapshot_id = ?", (snap_id,)).fetchone()
        return self._decode_snapshot(row)

    def insert_migration_snapshot(
        self,
        profile_id: str,
        rev_seq: int,
        source_rev_seq: int,
        source_snapshot_id: str,
        coeffs: tuple[float, float, float],
        offset: float,
        decay_step: int,
        rows_ingested: int,
        transform: dict[str, Any],
    ) -> CastSnapshot:
        """Anchor a new range revision with weights affinely ported from its predecessor."""
        ts = int(time.time())
        digest = self.hash_canonical(transform)[:8]
        snap_id = f"snap-migrate-{profile_id}-r{rev_seq}-{digest}"
        submit_id = f"range-migrate:{profile_id}:r{source_rev_seq}->r{rev_seq}"
        with self._db:
            target_head = self._db.execute(
                "SELECT snapshot_id FROM cast_ckpt_snapshots WHERE profile_id = ? AND rev_seq = ? "
                "AND state = 'ACTIVE' ORDER BY ordinal DESC LIMIT 1",
                (profile_id, rev_seq),
            ).fetchone()
            prior_id = str(target_head["snapshot_id"]) if target_head is not None else None
            self._db.execute(
                "INSERT INTO cast_ckpt_snapshots "
                "(snapshot_id, profile_id, rev_seq, submit_id, lots_blob, coeffs_blob, offset_val, "
                "decay_step, rows_ingested, state, prior_snapshot_id, recorded_at) "
                "VALUES (?, ?, ?, ?, '[]', ?, ?, ?, ?, 'ACTIVE', ?, ?)",
                (
                    snap_id,
                    profile_id,
                    int(rev_seq),
                    submit_id,
                    json.dumps(list(coeffs)),
                    float(offset),
                    int(decay_step),
                    int(rows_ingested),
                    prior_id,
                    ts,
                ),
            )
            self._write_journal(
                "CALIBRATION_RANGE_MIGRATED",
                snap_id,
                profile_id,
                {
                    "from_rev_seq": int(source_rev_seq),
                    "to_rev_seq": int(rev_seq),
                    "source_snapshot_id": source_snapshot_id,
                    "submit_id": submit_id,
                    "inherited_decay_step": int(decay_step),
                    "transform": transform,
                },
                ts,
            )
            row = self._db.execute("SELECT * FROM cast_ckpt_snapshots WHERE snapshot_id = ?", (snap_id,)).fetchone()
        return self._decode_snapshot(row)

    def rollback_lot(
        self,
        batch_lot: str,
        reason: str,
        profile_id: str | None = None,
        rev_seq: int | None = None,
    ) -> RollbackSummary:
        ts = int(time.time())
        if profile_id is None:
            active = self.active_profile()
            pid = active.profile_id
            eff_rev = active.rev_seq if rev_seq is None else int(rev_seq)
        else:
            pid = profile_id
            eff_rev = self._resolve_rev(pid, rev_seq)
        with self._db:
            snaps = self._db.execute(
                "SELECT * FROM cast_ckpt_snapshots WHERE profile_id = ? AND rev_seq = ? "
                "AND state = 'ACTIVE' ORDER BY ordinal ASC",
                (pid, eff_rev),
            ).fetchall()
            pivot_ord: int | None = None
            for row in snaps:
                if batch_lot in json.loads(row["lots_blob"]):
                    pivot_ord = int(row["ordinal"])
                    break
            if pivot_ord is None:
                raise LookupError(f"batch_lot {batch_lot} not found in active snapshots of {pid}@r{eff_rev}")
            voided_ids = [str(r["snapshot_id"]) for r in snaps if int(r["ordinal"]) >= pivot_ord]
            voided_submits = [str(r["submit_id"]) for r in snaps if int(r["ordinal"]) >= pivot_ord]
            self._db.execute(
                "UPDATE cast_ckpt_snapshots SET state = 'ROLLED_BACK' "
                "WHERE profile_id = ? AND rev_seq = ? AND ordinal >= ? AND state = 'ACTIVE'",
                (pid, eff_rev, pivot_ord),
            )
            for sid in voided_submits:
                self._db.execute("DELETE FROM cast_receipt_log WHERE submit_id = ?", (sid,))
            restored = self._db.execute(
                "SELECT * FROM cast_ckpt_snapshots WHERE profile_id = ? AND rev_seq = ? "
                "AND state = 'ACTIVE' ORDER BY ordinal DESC LIMIT 1",
                (pid, eff_rev),
            ).fetchone()
            if restored is None:
                raise OptimisticLockError(f"no remaining active baseline snapshot for {pid}@r{eff_rev}")
            self._write_journal(
                "LOT_ROLLED_BACK",
                batch_lot,
                pid,
                {"voided": voided_ids, "reason": reason, "rev_seq": eff_rev},
                ts,
            )
        return RollbackSummary(
            batch_lot=batch_lot,
            voided_snapshots=tuple(voided_ids),
            active_snapshot=self._decode_snapshot(restored),
            reason=reason,
        )

    def switch_active_revision(
        self,
        profile_id: str,
        rev_seq: int,
        *,
        action: str = "SWITCH",
        reason: str = "manual_switch",
        basis: dict[str, Any] | None = None,
        expected_profile_id: str | None = None,
        expected_rev_seq: int | None = None,
    ) -> tuple[CalibrationProfile, CastSnapshot, SwitchRecord]:
        """Atomically activate an exact revision. Any failure rolls the whole switch back."""
        ts = int(time.time())
        basis = basis or {}
        with self._db:
            target_row = self._db.execute(
                "SELECT * FROM cast_calibration_revisions WHERE profile_id = ? AND rev_seq = ?",
                (profile_id, int(rev_seq)),
            ).fetchone()
            if target_row is None:
                raise LookupError(f"calibration revision not found: {profile_id}@r{rev_seq}")
            target_profile = CalibrationProfile.deserialize(json.loads(target_row["spec_blob"]))

            pointer = self._get_pointer_locked()
            from_pid = str(pointer["profile_id"]) if pointer else None
            from_rev = int(pointer["rev_seq"]) if pointer else None
            if expected_profile_id is not None and from_pid != expected_profile_id:
                raise OptimisticLockError(
                    f"switch lock conflict: expected active {expected_profile_id}, found {from_pid}"
                )
            if expected_rev_seq is not None and from_rev != int(expected_rev_seq):
                raise OptimisticLockError(
                    f"switch lock conflict: expected active rev {expected_rev_seq}, found {from_rev}"
                )

            head_row = self._db.execute(
                "SELECT * FROM cast_ckpt_snapshots WHERE profile_id = ? AND rev_seq = ? "
                "AND state = 'ACTIVE' ORDER BY ordinal DESC LIMIT 1",
                (profile_id, int(rev_seq)),
            ).fetchone()
            if head_row is None:
                raise LookupError(f"no restorable checkpoint chain for {profile_id}@r{rev_seq}")
            restored_head = self._decode_snapshot(head_row)

            # All pointer mutation happens only after every precondition passed; the
            # transaction context rolls everything back if any statement fails.
            self._db.execute("UPDATE cast_calibration_vers SET active_flag = 0 WHERE active_flag = 1")
            self._db.execute(
                "INSERT INTO cast_calibration_vers "
                "(profile_id, rev_seq, active_flag, spec_blob, modified_at) "
                "VALUES (?, ?, 1, ?, ?) "
                "ON CONFLICT(profile_id) DO UPDATE SET rev_seq = excluded.rev_seq, "
                "active_flag = 1, spec_blob = excluded.spec_blob, modified_at = excluded.modified_at",
                (
                    profile_id,
                    int(rev_seq),
                    json.dumps(target_profile.serialize()),
                    ts,
                ),
            )
            self._set_pointer_locked(profile_id, int(rev_seq), ts)
            self._db.execute(
                "UPDATE cast_calibration_revisions SET status = 'RETIRED' WHERE status = 'ACTIVE'"
            )
            self._db.execute(
                "UPDATE cast_calibration_revisions SET status = 'ACTIVE' "
                "WHERE profile_id = ? AND rev_seq = ?",
                (profile_id, int(rev_seq)),
            )

            record_basis = dict(basis)
            record_basis.update(
                {
                    "from_profile_id": from_pid,
                    "from_rev_seq": from_rev,
                    "to_profile_id": profile_id,
                    "to_rev_seq": int(rev_seq),
                    "restored_snapshot_id": restored_head.snapshot_id,
                    "restored_coeffs": list(restored_head.coeffs),
                    "restored_offset": restored_head.offset,
                    "restored_decay_step": restored_head.decay_step,
                    "restored_rows_ingested": restored_head.rows_ingested,
                    "range_fingerprint": str(target_row["range_fingerprint"]),
                }
            )
            cur = self._db.execute(
                "INSERT INTO cast_switch_log "
                "(action, profile_id, from_rev, to_rev, ok, reason, basis_blob, snapshot_id, decay_step, ts) "
                "VALUES (?, ?, ?, ?, 1, ?, ?, ?, ?, ?)",
                (
                    action,
                    profile_id,
                    from_rev,
                    int(rev_seq),
                    reason,
                    json.dumps(record_basis, ensure_ascii=False),
                    restored_head.snapshot_id,
                    restored_head.decay_step,
                    ts,
                ),
            )
            log_id = int(cur.lastrowid)
            journal_kind = "CALIBRATION_PROMOTED" if action == "PROMOTE" else "CALIBRATION_SWITCH"
            self._write_journal(
                journal_kind,
                f"{profile_id}@r{rev_seq}",
                profile_id,
                {"action": action, **record_basis},
                ts,
            )
            record = SwitchRecord(
                log_id=log_id,
                action=action,
                profile_id=profile_id,
                from_rev=from_rev,
                to_rev=int(rev_seq),
                ok=True,
                reason=reason,
                basis=record_basis,
                snapshot_id=restored_head.snapshot_id,
                decay_step=restored_head.decay_step,
                ts=ts,
            )
        return target_profile, restored_head, record

    def log_switch_attempt(
        self,
        action: str,
        profile_id: str,
        to_rev: int,
        *,
        ok: bool,
        reason: str,
        basis: dict[str, Any] | None = None,
        from_rev: int | None = None,
        snapshot_id: str | None = None,
        decay_step: int | None = None,
    ) -> SwitchRecord:
        """Persist a rejected/failed switch attempt so the decision basis stays queryable."""
        ts = int(time.time())
        basis = dict(basis or {})
        with self._db:
            cur = self._db.execute(
                "INSERT INTO cast_switch_log "
                "(action, profile_id, from_rev, to_rev, ok, reason, basis_blob, snapshot_id, decay_step, ts) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    action,
                    profile_id,
                    from_rev,
                    int(to_rev),
                    int(ok),
                    reason,
                    json.dumps(basis, ensure_ascii=False),
                    snapshot_id,
                    decay_step,
                    ts,
                ),
            )
            log_id = int(cur.lastrowid)
            self._write_journal(
                "CALIBRATION_SWITCH_REJECTED" if not ok else "CALIBRATION_SWITCH_RECORDED",
                f"{profile_id}@r{to_rev}",
                profile_id,
                {"action": action, "ok": ok, "reason": reason, "basis": basis},
                ts,
            )
        return SwitchRecord(
            log_id=log_id,
            action=action,
            profile_id=profile_id,
            from_rev=from_rev,
            to_rev=int(to_rev),
            ok=ok,
            reason=reason,
            basis=basis,
            snapshot_id=snapshot_id,
            decay_step=decay_step,
            ts=ts,
        )

    def set_revision_status(self, profile_id: str, rev_seq: int, status: str) -> CalibrationRevisionRecord:
        ts = int(time.time())
        with self._db:
            cur = self._db.execute(
                "UPDATE cast_calibration_revisions SET status = ? WHERE profile_id = ? AND rev_seq = ?",
                (status, profile_id, int(rev_seq)),
            )
            if cur.rowcount == 0:
                raise LookupError(f"calibration revision not found: {profile_id}@r{rev_seq}")
            self._write_journal(
                "ROLLOUT_STATUS_CHANGED",
                f"{profile_id}@r{rev_seq}",
                profile_id,
                {"rev_seq": int(rev_seq), "status": status},
                ts,
            )
        return self.fetch_revision(profile_id, rev_seq)

    def record_rollout_evidence(
        self,
        profile_id: str,
        rev_seq: int,
        *,
        samples: int,
        weight_total: float,
        abs_err_sum: float,
        sq_err_sum: float,
        baseline_samples: int = 0,
        baseline_weight_total: float = 0.0,
        baseline_abs_err_sum: float = 0.0,
        journal_meta: dict[str, Any] | None = None,
    ) -> RolloutEvidence:
        ts = int(time.time())
        with self._db:
            self._db.execute(
                "INSERT INTO cast_rollout_evidence "
                "(profile_id, rev_seq, samples, weight_total, abs_err_sum, sq_err_sum, "
                "baseline_samples, baseline_weight_total, baseline_abs_err_sum, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(profile_id, rev_seq) DO UPDATE SET "
                "samples = cast_rollout_evidence.samples + excluded.samples, "
                "weight_total = cast_rollout_evidence.weight_total + excluded.weight_total, "
                "abs_err_sum = cast_rollout_evidence.abs_err_sum + excluded.abs_err_sum, "
                "sq_err_sum = cast_rollout_evidence.sq_err_sum + excluded.sq_err_sum, "
                "baseline_samples = cast_rollout_evidence.baseline_samples + excluded.baseline_samples, "
                "baseline_weight_total = cast_rollout_evidence.baseline_weight_total + excluded.baseline_weight_total, "
                "baseline_abs_err_sum = cast_rollout_evidence.baseline_abs_err_sum + excluded.baseline_abs_err_sum, "
                "updated_at = excluded.updated_at",
                (
                    profile_id,
                    int(rev_seq),
                    int(samples),
                    float(weight_total),
                    float(abs_err_sum),
                    float(sq_err_sum),
                    int(baseline_samples),
                    float(baseline_weight_total),
                    float(baseline_abs_err_sum),
                    ts,
                ),
            )
            ev = self.fetch_rollout_evidence(profile_id, rev_seq)
            if journal_meta is not None:
                self._write_journal(
                    "ROLLOUT_EVIDENCE",
                    f"{profile_id}@r{rev_seq}",
                    profile_id,
                    {"evidence": ev.as_dict(), **journal_meta},
                    ts,
                )
        assert ev is not None
        return ev

    def fetch_rollout_evidence(self, profile_id: str, rev_seq: int) -> RolloutEvidence | None:
        row = self._db.execute(
            "SELECT * FROM cast_rollout_evidence WHERE profile_id = ? AND rev_seq = ?",
            (profile_id, int(rev_seq)),
        ).fetchone()
        if row is None:
            return None
        return RolloutEvidence(
            profile_id=str(row["profile_id"]),
            rev_seq=int(row["rev_seq"]),
            samples=int(row["samples"]),
            weight_total=float(row["weight_total"]),
            abs_err_sum=float(row["abs_err_sum"]),
            sq_err_sum=float(row["sq_err_sum"]),
            baseline_samples=int(row["baseline_samples"]),
            baseline_weight_total=float(row["baseline_weight_total"]),
            baseline_abs_err_sum=float(row["baseline_abs_err_sum"]),
            updated_at=int(row["updated_at"]),
        )

    def fetch_switch_log(self, limit: int = 50) -> list[SwitchRecord]:
        rows = self._db.execute(
            "SELECT * FROM cast_switch_log ORDER BY log_id DESC LIMIT ?", (int(limit),)
        ).fetchall()
        return [
            SwitchRecord(
                log_id=int(r["log_id"]),
                action=str(r["action"]),
                profile_id=str(r["profile_id"]),
                from_rev=int(r["from_rev"]) if r["from_rev"] is not None else None,
                to_rev=int(r["to_rev"]),
                ok=bool(int(r["ok"])),
                reason=str(r["reason"]),
                basis=json.loads(r["basis_blob"]),
                snapshot_id=str(r["snapshot_id"]) if r["snapshot_id"] is not None else None,
                decay_step=int(r["decay_step"]) if r["decay_step"] is not None else None,
                ts=int(r["ts"]),
            )
            for r in rows
        ]

    def log_isolated_mold(
        self,
        batch_lot: str,
        mold_slot: str,
        profile_id: str,
        fault_tag: str,
        severity: float,
        disposition: str,
    ) -> IsolatedMoldRow:
        ts = int(time.time())
        with self._db:
            cur = self._db.execute(
                "INSERT INTO cast_isolated_molds (batch_lot, mold_slot, profile_id, fault_tag, severity, disposition, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (batch_lot, mold_slot, profile_id, fault_tag, float(severity), disposition, ts),
            )
            iso_id = int(cur.lastrowid)
            self._write_journal("MOLD_ISOLATED", mold_slot, profile_id, {"lot": batch_lot, "fault": fault_tag}, ts)
        return IsolatedMoldRow(iso_id, batch_lot, mold_slot, profile_id, fault_tag, float(severity), disposition, ts)

    def fetch_isolated_molds(self, limit: int = 50) -> list[IsolatedMoldRow]:
        rows = self._db.execute("SELECT * FROM cast_isolated_molds ORDER BY iso_id DESC LIMIT ?", (int(limit),)).fetchall()
        return [
            IsolatedMoldRow(int(r["iso_id"]), str(r["batch_lot"]), str(r["mold_slot"]), str(r["profile_id"]), str(r["fault_tag"]), float(r["severity"]), str(r["disposition"]), int(r["created_at"]))
            for r in rows
        ]

    def fetch_journal(self, limit: int = 50) -> list[JournalEntry]:
        rows = self._db.execute("SELECT * FROM cast_event_journal ORDER BY entry_id DESC LIMIT ?", (int(limit),)).fetchall()
        return [
            JournalEntry(int(r["entry_id"]), str(r["kind"]), str(r["subject"]), str(r["profile_id"]), json.loads(r["meta_blob"]), int(r["ts"]))
            for r in rows
        ]

    def _resolve_rev(self, profile_id: str, rev_seq: int | None) -> int:
        if rev_seq is not None:
            return int(rev_seq)
        main = self._db.execute(
            "SELECT rev_seq FROM cast_calibration_vers WHERE profile_id = ?",
            (profile_id,),
        ).fetchone()
        if main is not None:
            return int(main["rev_seq"])
        pointer = self._get_pointer_locked()
        if pointer is not None and pointer["profile_id"] == profile_id:
            return int(pointer["rev_seq"])
        return 1

    def _get_pointer(self) -> dict[str, Any] | None:
        row = self._db.execute("SELECT value_blob FROM cast_meta WHERE key = ?", (ACTIVE_POINTER_KEY,)).fetchone()
        return json.loads(row["value_blob"]) if row is not None else None

    def _get_pointer_locked(self) -> dict[str, Any] | None:
        return self._get_pointer()

    def _set_pointer(self, profile_id: str, rev_seq: int, ts: int) -> None:
        self._db.execute(
            "INSERT INTO cast_meta (key, value_blob) VALUES (?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value_blob = excluded.value_blob",
            (ACTIVE_POINTER_KEY, json.dumps({"profile_id": profile_id, "rev_seq": int(rev_seq), "updated_at": ts})),
        )

    def _set_pointer_locked(self, profile_id: str, rev_seq: int, ts: int) -> None:
        self._set_pointer(profile_id, rev_seq, ts)

    def _write_journal(self, kind: str, subject: str, profile_id: str, meta: dict[str, Any], ts: int) -> None:
        self._db.execute(
            "INSERT INTO cast_event_journal (kind, subject, profile_id, meta_blob, ts) VALUES (?, ?, ?, ?, ?)",
            (kind, subject, profile_id, json.dumps(meta, ensure_ascii=False), ts),
        )

    @staticmethod
    def _decode_revision(row: sqlite3.Row) -> CalibrationRevisionRecord:
        return CalibrationRevisionRecord(
            profile_id=str(row["profile_id"]),
            rev_seq=int(row["rev_seq"]),
            spec=CalibrationProfile.deserialize(json.loads(row["spec_blob"])),
            range_fingerprint=str(row["range_fingerprint"]),
            status=str(row["status"]),
            published_at=int(row["published_at"]),
        )

    @staticmethod
    def _decode_snapshot(row: sqlite3.Row) -> CastSnapshot:
        c = json.loads(row["coeffs_blob"])
        lots = json.loads(row["lots_blob"])
        try:
            rev_seq = int(row["rev_seq"])
        except (IndexError, KeyError):
            rev_seq = 0
        return CastSnapshot(
            snapshot_id=str(row["snapshot_id"]),
            ordinal=int(row["ordinal"]),
            profile_id=str(row["profile_id"]),
            submit_id=str(row["submit_id"]),
            batch_lots=tuple(str(x) for x in lots),
            coeffs=(float(c[0]), float(c[1]), float(c[2])),
            offset=float(row["offset_val"]),
            decay_step=int(row["decay_step"]),
            rows_ingested=int(row["rows_ingested"]),
            state=str(row["state"]),
            prior_snapshot_id=row["prior_snapshot_id"],
            recorded_at=int(row["recorded_at"]),
            rev_seq=rev_seq,
        )

    # Vocabulary aliases for the atomic revision activation entry point.
    activate_revision = switch_active_revision
    activate_profile = switch_active_revision
    switch_calibration = switch_active_revision
