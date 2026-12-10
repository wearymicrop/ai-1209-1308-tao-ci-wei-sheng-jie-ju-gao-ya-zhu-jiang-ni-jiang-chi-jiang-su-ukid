from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from slipcast_sync.calibration_switch import (
    align_model_across_ranges,
    evaluate_rollout_gate,
)
from slipcast_sync.cli import run_cli
from slipcast_sync.http_api import SlipcastApiRouter
from slipcast_sync.kiln_checkpoint.contracts import CalibrationProfile, OptimisticLockError
from slipcast_sync.kiln_checkpoint.service import KilnCheckpointStore
from slipcast_sync.pipeline import SlipcastWorkflow
from slipcast_sync.slurry_intake.contracts import CutoffWindow, StationReading


def _range_profile(
    pid: str = "cal-2026-r1",
    rev: int = 1,
    *,
    pressure_base: float = 16.0,
    spans: tuple[float, float, float] = (0.12, 0.35, 4.0),
) -> CalibrationProfile:
    return CalibrationProfile(
        profile_id=pid,
        rev_seq=rev,
        gravity_base=1.82,
        thixotropy_base=1.45,
        pressure_base=pressure_base,
        channel_spans=spans,
    )


class TestRevisionRegistryAndAtomicSwitch(unittest.TestCase):
    def setUp(self) -> None:
        self.store = KilnCheckpointStore(":memory:")

    def tearDown(self) -> None:
        self.store.shutdown()

    def test_same_named_range_revisions_are_both_recoverable(self) -> None:
        self.store.publish_profile(_range_profile(rev=1, spans=(0.12, 0.35, 4.0)))
        self.store.publish_profile(
            _range_profile(rev=2, pressure_base=18.0, spans=(0.12, 0.35, 8.0)),
            expected_rev=1,
        )
        old = self.store.fetch_profile("cal-2026-r1", rev_seq=1)
        new = self.store.fetch_profile("cal-2026-r1", rev_seq=2)
        self.assertEqual(old.channel_spans[2], 4.0)
        self.assertEqual(new.channel_spans[2], 8.0)
        self.assertNotEqual(
            self.store.range_fingerprint(old), self.store.range_fingerprint(new)
        )
        records = self.store.list_revisions("cal-2026-r1")
        self.assertEqual([(r.rev_seq, r.status) for r in records], [(1, "RETIRED"), (2, "ACTIVE")])

    def test_failed_switch_keeps_current_version_and_is_audited(self) -> None:
        self.store.publish_profile(_range_profile(rev=1))
        seed = self.store.head_snapshot("cal-2026-r1", rev_seq=1)
        trained = self.store.commit_snapshot(
            submit_id="sub-trained",
            profile_id="cal-2026-r1",
            expected_prior_id=seed.snapshot_id,
            batch_lots=("lot-old",),
            coeffs=(0.31, -0.17, 0.33),
            offset=1.91,
            decay_step=4,
            rows_ingested=40,
            content_hash=self.store.hash_canonical({"k": 1}),
            response_body={},
            rev_seq=1,
        )
        self.store.publish_profile(
            _range_profile(rev=2, pressure_base=18.0, spans=(0.12, 0.35, 8.0)),
            expected_rev=1,
        )
        # Stale optimistic expectation -> switch rejected inside the transaction.
        with self.assertRaises(OptimisticLockError):
            self.store.switch_active_revision(
                "cal-2026-r1", 1, expected_rev_seq=99, reason="bad lock"
            )
        # Missing revision -> LookupError, pointer untouched.
        with self.assertRaises(LookupError):
            self.store.switch_active_revision("cal-2026-r1", 7, reason="missing")
        self.assertEqual(self.store.active_profile().rev_seq, 2)
        self.assertEqual(self.store.current_pointer()["rev_seq"], 2)

        cal, head, record = self.store.switch_active_revision(
            "cal-2026-r1", 1, reason="switch_back"
        )
        self.assertEqual(cal.channel_spans[2], 4.0)
        self.assertEqual(head.snapshot_id, trained.snapshot_id)
        self.assertEqual(head.coeffs, (0.31, -0.17, 0.33))
        self.assertEqual(head.offset, 1.91)
        self.assertEqual(head.decay_step, 4)
        self.assertTrue(record.ok)
        kinds = {e.kind for e in self.store.fetch_journal(200)}
        self.assertIn("CALIBRATION_SWITCH", kinds)
        # The rejected attempts left no pointer mutation and no success record.
        self.assertEqual(
            [(s.action, s.ok) for s in self.store.fetch_switch_log()],
            [("SWITCH", True)],
        )


class TestSwitchBackRestoresWeightsAndSteps(unittest.TestCase):
    def setUp(self) -> None:
        self.wf = SlipcastWorkflow(wal_path=":memory:")

    def tearDown(self) -> None:
        self.wf.shutdown()

    def _train_legacy(self) -> tuple[Any, Any, int]:
        sub_id, win, rows = self.wf.read_fixture_batch()
        self.wf.submit_batch("legacy-1", rows, win, chunk_size=3)
        self.wf.submit_batch("legacy-2", rows, win, chunk_size=2)
        head = self.wf.store.head_snapshot("cal-2026-r1", rev_seq=1)
        return win, rows, head

    def test_same_name_range_upgrade_then_switch_back_resumes_exact_state(self) -> None:
        win, rows, old_head = self._train_legacy()
        old_coeffs = tuple(old_head.coeffs)
        old_offset = old_head.offset
        old_step = old_head.decay_step
        self.assertEqual(old_step, 2)

        new_profile = _range_profile(
            rev=2, pressure_base=18.0, spans=(0.12, 0.35, 8.0)
        )
        published = self.wf.publish_calibration(new_profile, stage=True)
        self.assertTrue(published["staged"])
        self.assertEqual(self.wf.status_payload()["rev_seq"], 1)

        switched = self.wf.switch_calibration("cal-2026-r1", 1, reason="operator_rollback")
        restored = switched["restored_snapshot"]
        self.assertEqual(tuple(restored["coeffs"]), old_coeffs)
        self.assertEqual(restored["offset"], old_offset)
        self.assertEqual(restored["decay_step"], old_step)
        self.assertEqual(self.wf.status_payload()["rev_seq"], 1)
        self.assertEqual(
            self.wf.store.active_profile().channel_spans[2], 4.0
        )

        # Continued training through the original submit entry advances from the
        # restored weights and the restored step count (not from zero).
        cont = self.wf.submit_batch("legacy-cont", rows, win, chunk_size=4)
        outcome = cont["step_outcome"]
        self.assertEqual(tuple(outcome["prior_coeffs"]), old_coeffs)
        self.assertEqual(outcome["prior_offset"], old_offset)
        self.assertEqual(outcome["next_decay_step"], old_step + 1)
        new_head = self.wf.store.head_snapshot("cal-2026-r1", rev_seq=1)
        self.assertEqual(new_head.decay_step, old_step + 1)
        self.assertEqual(new_head.prior_snapshot_id, old_head.snapshot_id)

    def test_failed_switch_via_workflow_keeps_old_version(self) -> None:
        self._train_legacy()
        self.wf.publish_calibration(
            _range_profile(rev=2, pressure_base=18.0, spans=(0.12, 0.35, 8.0)),
            stage=False,
        )
        self.assertEqual(self.wf.status_payload()["rev_seq"], 2)
        head_before = self.wf.status_payload()["snapshot_id"]

        with self.assertRaises(LookupError):
            self.wf.switch_calibration("cal-2026-r1", 99)
        with self.assertRaises(OptimisticLockError):
            self.wf.switch_calibration(
                "cal-2026-r1", 2, expected_rev_seq=1
            )

        status = self.wf.status_payload()
        self.assertEqual(status["rev_seq"], 2)
        self.assertEqual(status["snapshot_id"], head_before)

        # The rejected attempts are persisted as queryable audit basis.
        kinds = {e["kind"] for e in self.wf.journal_payload(limit=200)["journal"]}
        self.assertIn("CALIBRATION_SWITCH_REJECTED", kinds)
        rejected = [s for s in self.wf.store.fetch_switch_log() if not s.ok]
        self.assertEqual(len(rejected), 2)

        ok = self.wf.switch_calibration("cal-2026-r1", 1)
        self.assertEqual(ok["restored_snapshot"]["decay_step"], 2)


class TestRangeConformance(unittest.TestCase):
    def test_affine_alignment_preserves_predictions_across_ranges(self) -> None:
        old = _range_profile(
            rev=1, pressure_base=16.0, spans=(0.12, 0.35, 4.0)
        )
        new = _range_profile(
            rev=2, pressure_base=18.0, spans=(0.12, 0.35, 8.0)
        )
        coeffs = (0.22, -0.15, 0.31)
        offset = 1.85
        aligned_c, aligned_o, transform = align_model_across_ranges(
            old, new, coeffs, offset
        )
        self.assertAlmostEqual(aligned_c[2], 0.62, places=12)
        self.assertAlmostEqual(aligned_o, 1.85 + 0.31 * (18.0 - 16.0) / 4.0, places=12)
        self.assertEqual(transform["kind"], "affine_range_align")

        readings = [
            (1.84, 1.41, 17.2),
            (1.80, 1.50, 22.0),
            (1.90, 1.30, 14.0),
            (1.82, 1.45, 18.0),
        ]

        def z(raw, prof):
            return tuple(
                (raw[i] - (prof.gravity_base, prof.thixotropy_base, prof.pressure_base)[i])
                / prof.channel_spans[i]
                for i in range(3)
            )

        for raw in readings:
            z_old = z(raw, old)
            z_new = z(raw, new)
            pred_old = offset + sum(coeffs[i] * z_old[i] for i in range(3))
            pred_new = aligned_o + sum(aligned_c[i] * z_new[i] for i in range(3))
            self.assertAlmostEqual(pred_new, pred_old, places=10)

    def test_new_range_scaling_and_aligned_predictions_conform(self) -> None:
        wf = SlipcastWorkflow(wal_path=":memory:")
        try:
            wf.publish_calibration(
                _range_profile(rev=2, pressure_base=18.0, spans=(0.12, 0.35, 8.0)),
                stage=True,
            )
            # Reading exactly at the new pressure center -> pressure z == 0.
            rd = StationReading(
                reading_key="RANGE-CENTER", bench_id="B1", mold_slot="C1",
                epoch_sec=1000, specific_gravity=1.82, thixotropy_idx=1.45,
                injection_bar=18.0, absorption_rate=1.9, batch_lot="lot-range",
            )
            pred = wf.predict_batch(
                [rd], CutoffWindow(0, 2000), profile_id="cal-2026-r1", rev_seq=2
            )
            row = pred["predictions"][0]
            self.assertAlmostEqual(row["z_vector"][2], 0.0, places=12)
            self.assertAlmostEqual(row["z_vector"][0], 0.0, places=12)
            self.assertAlmostEqual(row["z_vector"][1], 0.0, places=12)
            # Aligned seed model: offset migrated with the base shift -> 2.005.
            self.assertAlmostEqual(row["predicted_rate"], 2.005, places=10)
            self.assertEqual(pred["channel_spans"][2], 8.0)

            # The same physical reading under the legacy range is z_pressure=0.5
            # and yields the identical physical prediction.
            legacy = wf.predict_batch(
                [rd], CutoffWindow(0, 2000), profile_id="cal-2026-r1", rev_seq=1
            )
            legacy_row = legacy["predictions"][0]
            self.assertAlmostEqual(legacy_row["z_vector"][2], 0.5, places=12)
            self.assertAlmostEqual(legacy_row["predicted_rate"], 2.005, places=10)
        finally:
            wf.shutdown()


class TestChunkWholeSubmissionConsistency(unittest.TestCase):
    def test_chunked_and_whole_submit_agree_on_weights_and_steps(self) -> None:
        wf_chunk = SlipcastWorkflow(":memory:")
        wf_whole = SlipcastWorkflow(":memory:")
        try:
            _sub_id, window, readings = wf_chunk.read_fixture_batch()
            out_chunk = wf_chunk.submit_batch(
                "consistency-chunk", readings, window, chunk_size=1
            )
            out_whole = wf_whole.submit_batch(
                "consistency-whole", readings, window, chunk_size=max(1, len(readings))
            )
            oc = out_chunk["step_outcome"]
            ow = out_whole["step_outcome"]
            for ax in range(3):
                self.assertAlmostEqual(
                    oc["next_coeffs"][ax], ow["next_coeffs"][ax], places=12
                )
            self.assertAlmostEqual(oc["next_offset"], ow["next_offset"], places=12)
            # Exactly one gradient settlement per submission regardless of chunking.
            self.assertEqual(oc["next_decay_step"], 1)
            self.assertEqual(ow["next_decay_step"], 1)
            head_c = wf_chunk.store.head_snapshot("cal-2026-r1", rev_seq=1)
            head_w = wf_whole.store.head_snapshot("cal-2026-r1", rev_seq=1)
            for ax in range(3):
                self.assertAlmostEqual(head_c.coeffs[ax], head_w.coeffs[ax], places=12)
            self.assertEqual(head_c.decay_step, head_w.decay_step, 1)
        finally:
            wf_chunk.shutdown()
            wf_whole.shutdown()


class TestEvidenceGateStagedPromotion(unittest.TestCase):
    def setUp(self) -> None:
        self.wf = SlipcastWorkflow(wal_path=":memory:")
        self.sub_id, self.win, self.rows = self.wf.read_fixture_batch()
        self.pid = "cal-2026-r1"

    def tearDown(self) -> None:
        self.wf.shutdown()

    def _stage_new_range(self) -> CalibrationProfile:
        self.wf.submit_batch("gate-old-1", self.rows, self.win, chunk_size=3)
        profile = _range_profile(rev=2, pressure_base=18.0, spans=(0.12, 0.35, 8.0))
        self.wf.publish_calibration(profile, stage=True)
        return profile

    def test_gate_holds_without_evidence_then_promotes_with_basis(self) -> None:
        self._stage_new_range()
        held = self.wf.evaluate_rollout(
            self.pid, 2, {"min_samples": 20, "max_weighted_mae": 0.25}
        )
        self.assertEqual(held["gate"]["decision"], "HOLD")
        self.assertTrue(any(c["name"] == "min_new_samples" and not c["passed"]
                           for c in held["gate"]["checks"]))

        premature = self.wf.promote_calibration(
            self.pid, 2, thresholds={"min_samples": 20}
        )
        self.assertFalse(premature["promoted"])
        self.assertEqual(premature["decision"], "HELD")
        self.assertFalse(premature["switch_record"]["ok"])
        self.assertEqual(self.wf.status_payload()["rev_seq"], 1)
        rejected = [
            s for s in self.wf.store.fetch_switch_log(limit=50)
            if s.action == "PROMOTE" and not s.ok
        ]
        self.assertTrue(rejected and "unmet criteria" in rejected[0].reason)

        # New samples arrive through the unchanged batch submit entry; three
        # batches * 8 live rows clear the minimum evidence count.
        for idx, chunk in enumerate((3, 1, 100), start=1):
            resp = self.wf.submit_batch(
                f"gate-shadow-{idx}", self.rows, self.win,
                chunk_size=chunk, profile_id=self.pid, rev_seq=2,
            )
            self.assertIn("rollout", resp)
            self.assertEqual(resp["rollout"]["status"], "STAGED")

        report = self.wf.evaluate_rollout(
            self.pid, 2, {"min_samples": 20, "max_weighted_mae": 0.25}
        )
        self.assertEqual(report["gate"]["decision"], "PROMOTE", report["gate"]["reason"])
        self.assertGreaterEqual(report["gate"]["evidence"]["samples"], 20)

        promoted = self.wf.promote_calibration(
            self.pid, 2, thresholds={"min_samples": 20, "max_weighted_mae": 0.25}
        )
        self.assertTrue(promoted["promoted"])
        self.assertEqual(self.wf.status_payload()["rev_seq"], 2)

        bundle = self.wf.journal_payload(limit=200)
        kinds = {e["kind"] for e in bundle["journal"]}
        self.assertIn("ROLLOUT_EVIDENCE", kinds)
        self.assertIn("CALIBRATION_PROMOTED", kinds)
        promo_log = [s for s in bundle["switch_log"] if s["action"] == "PROMOTE" and s["ok"]]
        self.assertTrue(promo_log)
        self.assertIn("checks", promo_log[0]["basis"]["gate"])

    def test_force_promote_records_forced_basis(self) -> None:
        self._stage_new_range()
        result = self.wf.promote_calibration(self.pid, 2, force=True)
        self.assertTrue(result["promoted"])
        self.assertTrue(result["forced"])
        self.assertTrue(result["switch_record"]["basis"]["forced"])
        self.assertEqual(self.wf.status_payload()["rev_seq"], 2)

    def test_abort_rollout_leaves_active_version(self) -> None:
        self._stage_new_range()
        result = self.wf.abort_rollout(self.pid, 2)
        self.assertTrue(result["aborted"])
        self.assertEqual(result["revision"]["status"], "ABANDONED")
        self.assertEqual(self.wf.status_payload()["rev_seq"], 1)


class TestCalibrationHttpAndCliEntries(unittest.TestCase):
    def setUp(self) -> None:
        self.wf = SlipcastWorkflow(wal_path=":memory:")
        self.router = SlipcastApiRouter(self.wf)

    def tearDown(self) -> None:
        self.wf.shutdown()

    def test_http_calibration_switch_and_rollout_entries(self) -> None:
        sub_id, win, rows = self.wf.read_fixture_batch()
        readings = [r.dump() for r in rows]
        submit_body = json.dumps({
            "submit_id": "api-old", "cutoff_start": win.cutoff_start,
            "cutoff_end": win.cutoff_end, "readings": readings, "chunk_size": 3,
        }).encode()
        code, body = self.router.dispatch("POST", "/api/cast/submit", submit_body)
        self.assertEqual(code, 200, body)

        code, routes = self.router.dispatch("GET", "/routes")
        uris = {e["uri"] for e in routes["endpoints"]}
        for uri in (
            "/api/calibration/publish", "/api/calibration/switch",
            "/api/calibration/promote", "/api/calibration/evaluate",
            "/api/calibration/versions", "/api/calibration/switch-log",
            "/api/cast/predict", "/api/events",
        ):
            self.assertIn(uri, uris)

        pub_body = json.dumps({
            "profile_id": "cal-2026-r1", "rev_seq": 2,
            "gravity_base": 1.82, "thixotropy_base": 1.45, "pressure_base": 18.0,
            "channel_spans": [0.12, 0.35, 8.0], "stage": True,
        }).encode()
        code, pub = self.router.dispatch("POST", "/api/calibration/publish", pub_body)
        self.assertEqual(code, 200, pub)
        self.assertTrue(pub["staged"])

        code, active = self.router.dispatch("GET", "/api/calibration")
        self.assertEqual(active["rev_seq"], 1)

        shadow_body = json.dumps({
            "submit_id": "api-shadow", "cutoff_start": win.cutoff_start,
            "cutoff_end": win.cutoff_end, "readings": readings,
            "rev_seq": 2, "chunk_size": 1,
        }).encode()
        code, shadow = self.router.dispatch("POST", "/api/cast/submit", shadow_body)
        self.assertEqual(code, 200, shadow)
        self.assertEqual(shadow["rollout"]["evidence"]["samples"], 8)

        promo_body = json.dumps({
            "profile_id": "cal-2026-r1", "rev_seq": 2,
            "thresholds": {"min_samples": 8, "max_weighted_mae": 0.25},
        }).encode()
        code, promo = self.router.dispatch("POST", "/api/calibration/promote", promo_body)
        self.assertEqual(code, 200, promo)
        self.assertTrue(promo["promoted"])

        switch_body = json.dumps({
            "profile_id": "cal-2026-r1", "rev_seq": 1, "reason": "api_switch_back",
        }).encode()
        code, back = self.router.dispatch("POST", "/api/calibration/switch", switch_body)
        self.assertEqual(code, 200, back)
        self.assertEqual(back["restored_snapshot"]["decay_step"], 1)

        code, missing = self.router.dispatch(
            "POST", "/api/calibration/switch",
            json.dumps({"profile_id": "cal-2026-r1", "rev_seq": 42}).encode(),
        )
        self.assertEqual(code, 404)
        self.assertEqual(missing["code"], "RESOURCE_MISSING")

        code, conflict = self.router.dispatch(
            "POST", "/api/calibration/switch",
            json.dumps({"profile_id": "cal-2026-r1", "rev_seq": 1,
                        "expected_rev_seq": 9}).encode(),
        )
        self.assertEqual(code, 409)
        self.assertEqual(conflict["code"], "LOCK_CONFLICT")

        code, versions = self.router.dispatch("GET", "/api/calibration/versions")
        self.assertEqual(code, 200)
        revs = {(v["rev_seq"], v["status"]) for v in versions["versions"]}
        self.assertIn((1, "ACTIVE"), revs)
        self.assertIn((2, "RETIRED"), revs)

        code, events = self.router.dispatch("GET", "/api/events?limit=200")
        self.assertEqual(code, 200)
        self.assertIn("journal", events)

        pred_body = json.dumps({
            "cutoff_start": win.cutoff_start, "cutoff_end": win.cutoff_end,
            "readings": readings, "profile_id": "cal-2026-r1", "rev_seq": 2,
        }).encode()
        code, pred = self.router.dispatch("POST", "/api/cast/predict", pred_body)
        self.assertEqual(code, 200, pred)
        self.assertEqual(pred["channel_spans"][2], 8.0)

    def test_root_calibration_entry_dispatches_action_and_rev_aliases(self) -> None:
        code, body = self.router.dispatch(
            "POST", "/api/calibration",
            json.dumps({
                "action": "publish", "profile_id": "cal-2026-r1", "rev_seq": 2,
                "gravity_base": 1.82, "thixotropy_base": 1.45, "pressure_base": 18.0,
                "channel_spans": [0.12, 0.35, 8.0], "stage": True,
            }).encode(),
        )
        self.assertEqual(code, 200, body)
        self.assertTrue(body["staged"])

        _sub, win, rows = self.wf.read_fixture_batch()
        readings = [r.dump() for r in rows]
        code, shadow = self.router.dispatch("POST", "/api/cast/submit", json.dumps({
            "submit_id": "alias-rev", "cutoff_start": win.cutoff_start,
            "cutoff_end": win.cutoff_end, "readings": readings,
            "revision": 2, "chunk_size": 2,
        }).encode())
        self.assertEqual(code, 200, shadow)
        self.assertEqual(shadow["rev_seq"], 2)

        code, switched = self.router.dispatch(
            "POST", "/api/calibration",
            json.dumps({"action": "switch_back", "profile_id": "cal-2026-r1", "rev_seq": 1}).encode(),
        )
        self.assertEqual(code, 200, switched)
        self.assertEqual(switched["decision"], "ACTIVATED")

    def test_cli_cal_replay_and_versions(self) -> None:
        out = io.StringIO()
        with redirect_stdout(out):
            rc = run_cli(["cal-replay"])
        self.assertEqual(rc, 0, out.getvalue()[-2000:])
        report = json.loads(out.getvalue())
        self.assertTrue(report["ok"])
        self.assertTrue(all(c["passed"] for c in report["checks"]))

        out2 = io.StringIO()
        with redirect_stdout(out2):
            rc2 = run_cli(["cal-versions"])
        self.assertEqual(rc2, 0)
        doc = json.loads(out2.getvalue())
        self.assertEqual(doc["mode"], "cal-versions")
        self.assertTrue(doc["versions"])


class TestSwitchPersistenceAcrossReopen(unittest.TestCase):
    def test_revision_chains_and_pointer_survive_reopen(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db = Path(tmpdir) / "calibration.sqlite3"
            wf = SlipcastWorkflow(wal_path=db)
            try:
                _sub, win, rows = wf.read_fixture_batch()
                wf.submit_batch("persist-old", rows, win, chunk_size=3)
                old_head = wf.store.head_snapshot("cal-2026-r1", rev_seq=1)
                wf.publish_calibration(
                    _range_profile(rev=2, pressure_base=18.0, spans=(0.12, 0.35, 8.0)),
                    stage=True,
                )
            finally:
                wf.shutdown()

            reopened = SlipcastWorkflow(wal_path=db)
            try:
                self.assertEqual(reopened.status_payload()["rev_seq"], 1)
                head1 = reopened.store.head_snapshot("cal-2026-r1", rev_seq=1)
                self.assertEqual(head1.decay_step, old_head.decay_step)
                self.assertEqual(head1.coeffs, old_head.coeffs)
                versions = reopened.list_calibration_versions()
                self.assertEqual(
                    {(v["rev_seq"], v["status"]) for v in versions["versions"]},
                    {(1, "ACTIVE"), (2, "STAGED")},
                )
                promoted = reopened.switch_calibration("cal-2026-r1", 2)
                self.assertEqual(promoted["active"]["channel_spans"][2], 8.0)
            finally:
                reopened.shutdown()

            again = SlipcastWorkflow(wal_path=db)
            try:
                self.assertEqual(again.status_payload()["rev_seq"], 2)
                back = again.switch_calibration("cal-2026-r1", 1)
                self.assertEqual(
                    tuple(back["restored_snapshot"]["coeffs"]), old_head.coeffs
                )
                self.assertEqual(back["restored_snapshot"]["decay_step"], old_head.decay_step)
            finally:
                again.shutdown()


if __name__ == "__main__":
    unittest.main()
