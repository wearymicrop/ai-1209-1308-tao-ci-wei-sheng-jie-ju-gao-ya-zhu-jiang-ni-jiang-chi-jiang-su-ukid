from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Callable, Sequence

from slipcast_sync.cal_replay import run_calibration_replay
from slipcast_sync.http_api import SlipcastApiRouter, build_slipcast_server
from slipcast_sync.kiln_checkpoint.contracts import CalibrationProfile
from slipcast_sync.pipeline import SlipcastWorkflow


def _print_json(payload: dict) -> None:
    print(json.dumps(payload, ensure_ascii=False, indent=2))


def _cmd_demo(wf: SlipcastWorkflow, ns: argparse.Namespace) -> int:
    submit_id, window, readings = wf.read_fixture_batch(ns.batch_file)
    submitted = wf.submit_batch(
        submit_id,
        readings,
        window,
        chunk_size=ns.chunk_size,
        profile_id=ns.profile_id,
        rev_seq=ns.rev_seq,
    )
    reconciled = wf.audit.reconcile(readings, window)
    payload = {
        "mode": "demo",
        "status": wf.status_payload(),
        "submit": submitted,
        "reconcile": reconciled.as_dict(),
    }
    _print_json(payload)
    return 0


def _cmd_bench(wf: SlipcastWorkflow, ns: argparse.Namespace) -> int:
    stats = wf.audit.benchmark(items=ns.items, batches=ns.batches)
    _print_json({"mode": "bench", "benchmark": stats.as_dict()})
    return 0


def _cmd_fault_replay(wf: SlipcastWorkflow, ns: argparse.Namespace) -> int:
    _, window, readings = wf.read_fixture_batch(ns.batch_file)
    report = wf.audit.replay_fault_scenarios(readings, window)
    _print_json({"mode": "fault-replay", "replay": report.as_dict()})
    return 0 if report.ok else 2


def _cmd_cal_replay(wf: SlipcastWorkflow, _ns: argparse.Namespace) -> int:
    report = run_calibration_replay(wf)
    _print_json(report)
    return 0 if report["ok"] else 2


def _cmd_cal_versions(wf: SlipcastWorkflow, ns: argparse.Namespace) -> int:
    _print_json({"mode": "cal-versions", **wf.list_calibration_versions(ns.profile_id)})
    return 0


def _cmd_cal_events(wf: SlipcastWorkflow, ns: argparse.Namespace) -> int:
    _print_json({"mode": "cal-events", **wf.journal_payload(limit=ns.limit)})
    return 0


def _cmd_cal_publish(wf: SlipcastWorkflow, ns: argparse.Namespace) -> int:
    cfg_path = Path(ns.file)
    data = json.loads(cfg_path.read_text(encoding="utf-8"))
    profile = CalibrationProfile.deserialize(data)
    result = wf.publish_calibration(
        profile,
        expected_rev=ns.expected_rev,
        activate=not ns.no_activate,
        stage=ns.stage,
        port_weights=not ns.no_port,
        reason=f"cli_publish:{cfg_path.name}",
    )
    _print_json({"mode": "cal-publish", "result": result})
    return 0


def _cmd_cal_switch(wf: SlipcastWorkflow, ns: argparse.Namespace) -> int:
    result = wf.switch_calibration(
        ns.profile_id,
        ns.rev_seq,
        expected_profile_id=ns.expected_profile_id,
        expected_rev_seq=ns.expected_rev_seq,
        reason=ns.reason,
    )
    _print_json({"mode": "cal-switch", "result": result})
    return 0


def _cmd_cal_evaluate(wf: SlipcastWorkflow, ns: argparse.Namespace) -> int:
    thresholds = json.loads(ns.thresholds) if ns.thresholds else None
    result = wf.evaluate_rollout(ns.profile_id, ns.rev_seq, thresholds)
    _print_json({"mode": "cal-evaluate", "result": result})
    return 0


def _cmd_cal_promote(wf: SlipcastWorkflow, ns: argparse.Namespace) -> int:
    thresholds = json.loads(ns.thresholds) if ns.thresholds else None
    result = wf.promote_calibration(
        ns.profile_id,
        ns.rev_seq,
        force=ns.force,
        reason=ns.reason,
        thresholds=thresholds,
    )
    _print_json({"mode": "cal-promote", "result": result})
    return 0 if result.get("promoted") or result.get("decision") == "ACTIVATED" else 3


def _cmd_cal_abort(wf: SlipcastWorkflow, ns: argparse.Namespace) -> int:
    result = wf.abort_rollout(ns.profile_id, ns.rev_seq, reason=ns.reason)
    _print_json({"mode": "cal-abort", "result": result})
    return 0


def _cmd_serve(wf: SlipcastWorkflow, ns: argparse.Namespace) -> int:
    router = SlipcastApiRouter(wf)
    httpd = build_slipcast_server(router, bind_host=ns.host, bind_port=ns.port)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
    return 0


DISPATCH_MAP: dict[str, Callable[[SlipcastWorkflow, argparse.Namespace], int]] = {
    "demo": _cmd_demo,
    "bench": _cmd_bench,
    "fault-replay": _cmd_fault_replay,
    "cal-replay": _cmd_cal_replay,
    "switch-replay": _cmd_cal_replay,
    "cal-versions": _cmd_cal_versions,
    "cal-list": _cmd_cal_versions,
    "versions": _cmd_cal_versions,
    "cal-events": _cmd_cal_events,
    "events": _cmd_cal_events,
    "journal": _cmd_cal_events,
    "cal-publish": _cmd_cal_publish,
    "cal-upgrade": _cmd_cal_publish,
    "publish-calibration": _cmd_cal_publish,
    "cal-switch": _cmd_cal_switch,
    "switch-calibration": _cmd_cal_switch,
    "cal-activate": _cmd_cal_switch,
    "switch": _cmd_cal_switch,
    "cal-evaluate": _cmd_cal_evaluate,
    "rollout-evaluate": _cmd_cal_evaluate,
    "cal-promote": _cmd_cal_promote,
    "promote-rollout": _cmd_cal_promote,
    "cal-abort": _cmd_cal_abort,
    "abort-rollout": _cmd_cal_abort,
    "serve": _cmd_serve,
}


def make_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="slipcast_sync",
        description="Ceramic slip-casting micro-batch gradient accumulation CLI",
    )
    parser.add_argument(
        "--wal",
        default=os.environ.get("SLIPCAST_WAL_DB", ":memory:"),
        help="Path to SQLite WAL checkpoint database",
    )
    subs = parser.add_subparsers(dest="subcmd", required=True)

    p_demo = subs.add_parser("demo", help="Run sample slip-casting gradient submission")
    p_demo.add_argument("--batch-file", default=None)
    p_demo.add_argument("--chunk-size", type=int, default=3)
    p_demo.add_argument("--profile-id", default=None, help="Submit against a named calibration revision")
    p_demo.add_argument("--rev-seq", type=int, default=None, help="Exact calibration revision to submit to")

    p_bench = subs.add_parser("bench", help="Benchmark O(N) throughput and peak RAM")
    p_bench.add_argument("--items", type=int, default=1600)
    p_bench.add_argument("--batches", type=int, default=16)

    p_rep = subs.add_parser("fault-replay", help="Verify 5-mode invariance, offset, and rollback")
    p_rep.add_argument("--batch-file", default=None)

    subs.add_parser(
        "cal-replay",
        aliases=["switch-replay"],
        help="Replay same-name range upgrade, evidence gate and switch-back restore",
    )

    p_versions = subs.add_parser(
        "cal-versions", aliases=["cal-list", "versions"],
        help="List calibration revisions, heads and rollout evidence",
    )
    p_versions.add_argument("--profile-id", default=None)

    p_events = subs.add_parser(
        "cal-events", aliases=["events", "journal"],
        help="Show audit journal and switch log",
    )
    p_events.add_argument("--limit", type=int, default=100)

    p_pub = subs.add_parser(
        "cal-publish", aliases=["cal-upgrade", "publish-calibration"],
        help="Publish a calibration revision from a JSON profile file",
    )
    p_pub.add_argument("--file", required=True, help="CalibrationProfile JSON file")
    p_pub.add_argument("--expected-rev", type=int, default=None)
    p_pub.add_argument("--no-activate", action="store_true", help="Register without activating")
    p_pub.add_argument("--stage", action="store_true", help="Register as STAGED shadow rollout")
    p_pub.add_argument("--no-port", action="store_true", help="Do not port predecessor weights across ranges")

    p_sw = subs.add_parser(
        "cal-switch", aliases=["switch-calibration", "cal-activate", "switch"],
        help="Atomically switch online calibration to a revision",
    )
    p_sw.add_argument("--profile-id", required=True)
    p_sw.add_argument("--rev-seq", type=int, default=None, help="Exact revision; defaults to latest")
    p_sw.add_argument("--expected-profile-id", default=None)
    p_sw.add_argument("--expected-rev-seq", type=int, default=None)
    p_sw.add_argument("--reason", default="cli_cal_switch")

    p_eval = subs.add_parser(
        "cal-evaluate", aliases=["rollout-evaluate"],
        help="Evaluate the evidence promotion gate",
    )
    p_eval.add_argument("--profile-id", required=True)
    p_eval.add_argument("--rev-seq", type=int, required=True)
    p_eval.add_argument("--thresholds", default=None, help="JSON threshold overrides")

    p_prom = subs.add_parser(
        "cal-promote", aliases=["promote-rollout"],
        help="Promote a staged revision when its gate passes",
    )
    p_prom.add_argument("--profile-id", required=True)
    p_prom.add_argument("--rev-seq", type=int, required=True)
    p_prom.add_argument("--force", action="store_true", help="Promote even if the gate holds")
    p_prom.add_argument("--thresholds", default=None, help="JSON threshold overrides")
    p_prom.add_argument("--reason", default="cli_evidence_gate_promote")

    p_abort = subs.add_parser(
        "cal-abort", aliases=["abort-rollout"],
        help="Abandon a staged rollout without changing the active version",
    )
    p_abort.add_argument("--profile-id", required=True)
    p_abort.add_argument("--rev-seq", type=int, required=True)
    p_abort.add_argument("--reason", default="cli_rollout_abort")

    p_srv = subs.add_parser("serve", help="Run ThreadingHTTPServer API")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8000)
    return parser


def run_cli(argv: Sequence[str] | None = None) -> int:
    ns = make_arg_parser().parse_args(argv)
    wf = SlipcastWorkflow(wal_path=ns.wal)
    try:
        return DISPATCH_MAP[ns.subcmd](wf, ns)
    finally:
        wf.shutdown()


if __name__ == "__main__":
    sys.exit(run_cli())
