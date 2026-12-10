from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from typing import Any
from urllib.parse import parse_qsl, urlsplit

from slipcast_sync.cast_accum.contracts import ProfileDriftError
from slipcast_sync.kiln_checkpoint.contracts import CalibrationProfile, OptimisticLockError
from slipcast_sync.pipeline import SlipcastWorkflow
from slipcast_sync.slurry_intake.contracts import CutoffWindow

ENDPOINT_TABLE = (
    ("GET", "/healthz", "on_healthz"),
    ("GET", "/routes", "on_routes"),
    ("GET", "/api/calibration", "on_get_calibration"),
    ("POST", "/api/calibration", "on_post_calibration_root"),
    ("GET", "/api/calibration/versions", "on_get_calibration_versions"),
    ("GET", "/api/calibration/list", "on_get_calibration_versions"),
    ("GET", "/api/calibration/switch-log", "on_get_switch_log"),
    ("GET", "/api/events", "on_get_events"),
    ("GET", "/api/journal", "on_get_events"),
    ("GET", "/api/molds/isolated", "on_get_isolated"),
    ("POST", "/api/calibration/publish", "on_post_calibration_publish"),
    ("POST", "/api/calibration/switch", "on_post_calibration_switch"),
    ("POST", "/api/calibration/activate", "on_post_calibration_switch"),
    ("POST", "/api/calibration/evaluate", "on_post_calibration_evaluate"),
    ("POST", "/api/calibration/promote", "on_post_calibration_promote"),
    ("POST", "/api/calibration/abort", "on_post_calibration_abort"),
    ("POST", "/api/cast/submit", "on_post_submit"),
    ("POST", "/api/cast/predict", "on_post_predict"),
    ("POST", "/api/cast/audit", "on_post_audit"),
    ("POST", "/api/cast/rollback", "on_post_rollback"),
)


class SlipcastApiRouter:
    """Declarative HTTP router supporting both direct in-process dispatch and ThreadingHTTPServer."""

    def __init__(self, workflow: SlipcastWorkflow) -> None:
        self.workflow = workflow
        self._table = {(verb, uri): attr for verb, uri, attr in ENDPOINT_TABLE}

    def list_endpoints(self) -> list[dict[str, str]]:
        return [{"verb": v, "uri": u} for v, u, _ in ENDPOINT_TABLE]

    def dispatch(
        self,
        method: str,
        path: str,
        body_bytes: bytes = b"",
    ) -> tuple[int, dict[str, Any]]:
        parsed_url = urlsplit(path)
        uri = parsed_url.path.rstrip("/") or "/"
        handler_name = self._table.get((method.upper(), uri))
        if handler_name is None:
            return int(HTTPStatus.NOT_FOUND), {"error": f"unknown endpoint {method.upper()} {uri}", "code": "NO_ROUTE"}

        req_data: dict[str, Any] = {k: v for k, v in parse_qsl(parsed_url.query, keep_blank_values=True)}
        if body_bytes:
            try:
                parsed = json.loads(body_bytes.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                return int(HTTPStatus.BAD_REQUEST), {"error": f"malformed JSON: {exc}", "code": "BAD_JSON"}
            if not isinstance(parsed, dict):
                return int(HTTPStatus.BAD_REQUEST), {"error": "request body must be JSON object", "code": "BAD_SHAPE"}
            req_data.update(parsed)

        fn = getattr(self, handler_name)
        try:
            return fn(req_data)
        except (KeyError, TypeError, ValueError, ProfileDriftError) as exc:
            return int(HTTPStatus.BAD_REQUEST), {"error": str(exc), "code": "INVALID_INPUT"}
        except OptimisticLockError as exc:
            return int(HTTPStatus.CONFLICT), {"error": str(exc), "code": "LOCK_CONFLICT"}
        except LookupError as exc:
            return int(HTTPStatus.NOT_FOUND), {"error": str(exc), "code": "RESOURCE_MISSING"}

    def on_healthz(self, _req: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        return int(HTTPStatus.OK), self.workflow.status_payload()

    def on_routes(self, _req: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        return int(HTTPStatus.OK), {"endpoints": self.list_endpoints()}

    def on_get_calibration(self, req: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        pid = req.get("profile_id")
        rev_raw = req.get("rev_seq")
        if pid is not None or rev_raw is not None:
            rev = int(rev_raw) if rev_raw not in (None, "") else None
            cal = self.workflow.store.fetch_profile(str(pid) if pid is not None else self.workflow.store.active_profile().profile_id, rev_seq=rev)
            return int(HTTPStatus.OK), cal.serialize()
        return int(HTTPStatus.OK), self.workflow.store.active_profile().serialize()

    def on_post_calibration_root(self, req: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        """Root calibration entry: dispatch publish/switch/promote/evaluate/abort by ``action``."""
        action = str(req.get("action", "publish")).strip().lower()
        if action in ("switch", "activate", "switch_back", "rollback_calibration", "restore"):
            return self.on_post_calibration_switch(req)
        if action == "promote":
            return self.on_post_calibration_promote(req)
        if action == "abort":
            return self.on_post_calibration_abort(req)
        if action == "evaluate":
            return self.on_post_calibration_evaluate(req)
        return self.on_post_calibration_publish(req)

    def on_get_calibration_versions(self, req: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        pid = req.get("profile_id")
        return int(HTTPStatus.OK), self.workflow.list_calibration_versions(
            profile_id=str(pid) if pid not in (None, "") else None
        )

    def on_get_switch_log(self, req: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        limit = int(req.get("limit", 100) or 100)
        return int(HTTPStatus.OK), self.workflow.journal_payload(limit=max(1, min(limit, 500)))

    def on_get_events(self, req: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        limit = int(req.get("limit", 100) or 100)
        return int(HTTPStatus.OK), self.workflow.journal_payload(limit=max(1, min(limit, 500)))

    def on_get_isolated(self, _req: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        rows = self.workflow.store.fetch_isolated_molds(limit=50)
        return int(HTTPStatus.OK), {"total": len(rows), "molds": [r.as_payload() for r in rows]}

    def on_post_calibration_publish(self, req: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        profile = CalibrationProfile.deserialize(req)
        result = self.workflow.publish_calibration(
            profile,
            expected_rev=int(req["expected_rev"]) if req.get("expected_rev") is not None else None,
            activate=bool(req.get("activate", True)),
            stage=bool(req.get("stage", False)),
            port_weights=bool(req.get("port_weights", True)),
            reason=str(req.get("reason", "calibration_publish")),
        )
        return int(HTTPStatus.OK), result

    def on_post_calibration_switch(self, req: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        pid = str(req["profile_id"])
        rev_raw = req.get("rev_seq")
        result = self.workflow.switch_calibration(
            pid,
            int(rev_raw) if rev_raw not in (None, "") else None,
            expected_profile_id=req.get("expected_profile_id"),
            expected_rev_seq=(
                int(req["expected_rev_seq"])
                if req.get("expected_rev_seq") not in (None, "")
                else None
            ),
            reason=str(req.get("reason", "manual_switch")),
            basis=req.get("basis") if isinstance(req.get("basis"), dict) else None,
        )
        return int(HTTPStatus.OK), result

    def on_post_calibration_evaluate(self, req: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        result = self.workflow.evaluate_rollout(
            str(req["profile_id"]),
            int(req["rev_seq"]),
            thresholds=req.get("thresholds") if isinstance(req.get("thresholds"), dict) else None,
        )
        return int(HTTPStatus.OK), result

    def on_post_calibration_promote(self, req: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        result = self.workflow.promote_calibration(
            str(req["profile_id"]),
            int(req["rev_seq"]),
            force=bool(req.get("force", False)),
            reason=str(req.get("reason", "evidence_gate_promote")),
            thresholds=req.get("thresholds") if isinstance(req.get("thresholds"), dict) else None,
            expected_profile_id=req.get("expected_profile_id"),
            expected_rev_seq=(
                int(req["expected_rev_seq"])
                if req.get("expected_rev_seq") not in (None, "")
                else None
            ),
        )
        return int(HTTPStatus.OK), result

    def on_post_calibration_abort(self, req: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        result = self.workflow.abort_rollout(
            str(req["profile_id"]),
            int(req["rev_seq"]),
            reason=str(req.get("reason", "rollout_aborted_by_operator")),
        )
        return int(HTTPStatus.OK), result

    def _window_and_readings(self, req: dict[str, Any]) -> tuple[CutoffWindow, tuple[Any, ...]]:
        win = CutoffWindow(cutoff_start=int(req["cutoff_start"]), cutoff_end=int(req["cutoff_end"]))
        readings = self.workflow.intake.load_readings(req["readings"])
        return win, readings

    def _rev_selector(self, req: dict[str, Any]) -> tuple[str | None, int | None]:
        pid = req.get("profile_id")
        rev_raw = None
        for key in ("rev_seq", "rev", "revision", "cal_rev", "calibration_rev_seq"):
            if key in req and req[key] not in (None, ""):
                rev_raw = req[key]
                break
        return (
            str(pid) if pid is not None else None,
            int(rev_raw) if rev_raw not in (None, "") else None,
        )

    def on_post_submit(self, req: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        win, readings = self._window_and_readings(req)
        pid, rev = self._rev_selector(req)
        thresholds = req.get("rollout_thresholds")
        res = self.workflow.submit_batch(
            submit_id=str(req["submit_id"]),
            readings=readings,
            window=win,
            chunk_size=int(req.get("chunk_size", 4)),
            profile_id=pid,
            rev_seq=rev,
            rollout_thresholds=thresholds if isinstance(thresholds, dict) else None,
        )
        return int(HTTPStatus.OK), res

    def on_post_predict(self, req: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        win, readings = self._window_and_readings(req)
        pid, rev = self._rev_selector(req)
        return int(HTTPStatus.OK), self.workflow.predict_batch(readings, win, profile_id=pid, rev_seq=rev)

    def on_post_audit(self, req: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        win, readings = self._window_and_readings(req)
        pid, _rev = self._rev_selector(req)
        rec = self.workflow.audit.reconcile(
            readings=readings,
            window=win,
            profile_id=pid,
        )
        return int(HTTPStatus.OK), rec.as_dict()

    def on_post_rollback(self, req: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        pid = req.get("profile_id")
        rev_raw = req.get("rev_seq")
        res = self.workflow.rollback_lot(
            batch_lot=str(req["batch_lot"]),
            reason=str(req.get("reason", "manual_rollback")),
            profile_id=str(pid) if pid is not None else None,
            rev_seq=int(rev_raw) if rev_raw not in (None, "") else None,
        )
        return int(HTTPStatus.OK), res


def build_slipcast_server(
    router: SlipcastApiRouter,
    bind_host: str = "127.0.0.1",
    bind_port: int = 8000,
) -> ThreadingHTTPServer:
    class SlipcastRequestHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            self._handle("GET")

        def do_POST(self) -> None:  # noqa: N802
            self._handle("POST")

        def _handle(self, verb: str) -> None:
            size = int(self.headers.get("Content-Length", "0") or "0")
            raw_in = self.rfile.read(size) if size > 0 else b""
            code, obj = router.dispatch(verb, self.path, raw_in)
            encoded = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def log_message(self, format: str, *args: Any) -> None:
            return

    return ThreadingHTTPServer((bind_host, bind_port), SlipcastRequestHandler)
