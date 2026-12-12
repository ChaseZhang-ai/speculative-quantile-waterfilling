"""Locked E004 CPU orchestration, provenance reconciliation and publication."""
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timezone
import hashlib
import importlib
import json
import os
from pathlib import Path
import resource
import signal
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "artifacts"
SCRATCH = ROOT / "scratch"
ARCHIVE = Path("data/archive")
SOURCES = ("run_e004.py", "formal.py", "b8_reference.py", "staged_waterfill.py", "verify_handoff.py")
PHASES = ("verify_source_lock", "formal.main", "verify_handoff.main", "prepare_handoff")
THREADS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")
E003 = ROOT.parent.parent / "round_03"
RECORDS = ("execution_manifest.json", "implementation_audit.json", "evidence_validation.json",
           "interpretation.json", "verifier_result.json")
START = time.monotonic()


def read(path):
    return json.loads(path.read_text())


def save(path, obj):
    temp = SCRATCH / (path.name + ".tmp")
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def now():
    return datetime.now(timezone.utc).isoformat()


def runtime():
    stats = resource.getrusage(resource.RUSAGE_SELF)
    return {"duration_s": time.monotonic()-START, "peak_rss_mib": stats.ru_maxrss/1024,
            "user_cpu_s": stats.ru_utime, "system_cpu_s": stats.ru_stime, "gpu_hours": 0}


def historical_provenance(manifest):
    info = {"rounds": {}, "historical_e003_source_inventory": [], "E003_compliance": "invalid",
            "E004_scope": "Recomputation on the same archive following prior formal and live exposure"}
    for round_id in (1, 2, 3):
        folder = ROOT.parent.parent / f"round_{round_id:02}"
        docs = {name: read(folder / name) for name in RECORDS}
        info["rounds"][f"E00{round_id}"] = {
            "source_sha256": {str(folder / name): sha(folder / name) for name in (*RECORDS, "experiment_spec.json")},
            "evidence_collation_passed": docs["evidence_validation.json"]["passed"],
            "interpretation_skipped": docs["interpretation.json"].get("skipped"),
            "historical_exit_code": docs["execution_manifest.json"]["exit_code"],
            "implementation_protocol_compliance": docs["implementation_audit.json"].get("protocol_compliance"),
        }
        if round_id != 3:
            continue
        spec_sha = sha(folder / "experiment_spec.json")
        require(spec_sha == docs["verifier_result.json"]["provenance"]["spec_sha256"] ==
                "32c812e9a57bc116c5a2b21b7d359d62f212a67dc15fc14da1a9322568cdf82b",
                "Historical E003 spec authentication")
        require(docs["implementation_audit.json"]["protocol_compliance"] == "invalid" and
                docs["evidence_validation.json"]["passed"] and
                docs["interpretation.json"]["skipped"] == "audit_invalid" and
                docs["verifier_result.json"]["verdict"] == "inconclusive", "Historical E003 audit records")
        checks = [check for check in docs["implementation_audit.json"]["checks"]
                  if check["check"] == "deviations_declared"]
        require(len(checks) == 1 and checks[0]["result"] == "fail" and
                "scratch/verify_handoff.py" in checks[0]["evidence"], "Historical source handoff gap")
        info["rounds"]["E003"]["historical_source_gap"] = checks[0]["evidence"]
        old_lock = docs["execution_manifest.json"]
        require(len(old_lock["artifact_files"]) == 9 and len(old_lock["source_files"]) == 2, "E003 inventory shape")
        role_map = {"artifacts/formal.py": "Production replay reused with E004 orchestration adaptations",
                    "artifacts/b8_reference.py": "Independent B8 dependency reused byte for byte",
                    "artifacts/formal_metrics.json": "Full precision historical comparison only",
                    "artifacts/live_rollout_audit.csv": "Keyed historical live comparison only",
                    "artifacts/live_metrics.json": "Historical live aggregate comparison only"}
        info["E003_manifest_items"] = []
        for entry in (*old_lock["artifact_files"], *old_lock["source_files"]):
            path = folder / "implementation" / entry["path"]
            require(path.is_file() and path.stat().st_size == entry["bytes"] and
                    sha(path) == entry["sha256"], f"E003 manifest authentication for {path}")
            item = {"path": str(path), "sha256": sha(path), "available": True, "manifest_authenticated": True,
                    "role": role_map.get(entry["path"], "Historical evidence")}
            info["E003_manifest_items"].append(item)
            if path.suffix == ".py":
                info["historical_e003_source_inventory"].append(item)
    old_scratch = E003 / "implementer_r03/scratch"
    checker_sha = "0cb65b5cba2d332956b1c6f1d7d7e9a5a88316457c41763096eeb5ca8ed444c1"
    for name, role in (
        ("verify_handoff.py", "Undeclared E003 post-run checker. E004 adapts replay ideas and independently reads raw live JSONL."),
        ("audit_section.py", "Historical B8 assembly input"),
        ("edit_main.py", "Historical production assembly script"),
        ("refine_main.py", "Historical production revision script"),
    ):
        path = old_scratch / name
        observed = sha(path) if path.is_file() else None
        info["historical_e003_source_inventory"].append(
            {"path": str(path), "sha256": observed, "available": path.is_file(), "role": role,
             "manifest_authenticated": False,
             "design_digest_matches": observed == checker_sha if name == "verify_handoff.py" else None,
             "executed_by_e004": False})
    op_log = E003 / "implementation/agent_output.log"
    log_lines = op_log.read_text().splitlines()
    for i, line in enumerate(log_lines[60:62], 61):
        require("scratch/verify_handoff.py" in line, f"E003 checker command at log line {i}")
    require("Verified artifact hashes" in log_lines[61], "E003 checker success output")
    commands = []
    for i, line in enumerate(log_lines, 1):
        try:
            item = json.loads(line).get("item", {})
        except json.JSONDecodeError:
            continue
        command = item.get("command", "")
        if item.get("type") != "command_execution" or "python3" not in command:
            continue
        kinds = [role for token, role in (
                 ("python3 -B formal.py", "production replay invocation"),
                 ("scratch/verify_handoff.py", "historical checker or checker preparation"),
                 ("scratch/edit_main.py", "production source assembly"),
                 ("scratch/refine_main.py", "production source refinement"),
                 ("python3 -B - <<", "inline inspection, validation, assembly or attempt history"),
                 ("python3 -B -c", "inline syntax or output validation"),
                 ("python3 - <<", "inline inspection or validation")) if token in command]
        if kinds:
            commands.append({"line": i, "event": json.loads(line)["type"], "roles": kinds,
                             "command_sha256": hashlib.sha256(command.encode()).hexdigest()})
    info["E003_agent_log"] = {"path": str(op_log), "sha256": sha(op_log), "commands": commands,
                              "checker_command_line": 61, "checker_completed_line": 62}
    runner = ARCHIVE / "scripts/run_live_spec_gb300.py"
    collector = ARCHIVE / "scripts/collect_spec_corpus.py"
    require(sha(runner) == manifest["archived_runner_sha256"], "Archive runner authentication")
    require(sha(collector) == manifest["archived_collector_sha256"], "Archive collector authentication")
    lines = runner.read_bytes().splitlines(keepends=True)
    extracted = b"".join(lines[53:71])
    require(b"".join((ROOT / "staged_waterfill.py").read_bytes().splitlines(keepends=True)[4:]) == extracted,
            "Staged solver exact source range")
    info["staged_solver"] = {"archive_runner": str(runner), "archive_runner_sha256": sha(runner),
        "archive_source_range_inclusive": [54, 71], "function_sha256": hashlib.sha256(extracted).hexdigest(),
        "execution_source": "staged_waterfill.py", "execution_source_sha256": sha(ROOT / "staged_waterfill.py")}
    directive_path = ROOT.parent.parent / "s4_authored_r04/inputs/directive_r04.json"
    info["directive"] = {"path": str(directive_path), "sha256": sha(directive_path),
                         "role": "E004 design provenance. The locked implementation prompt contains its protocol."}
    return info


def checked_sources(lock, attempt, raise_on_failure):
    items = []
    for entry in attempt["sources"]:
        path, mirror = ROOT / entry["path"], ROOT / entry["artifact"]
        actual = {"root_sha256": sha(path) if path.is_file() else None,
                  "mirror_sha256": sha(mirror) if mirror.is_file() else None}
        passed = (actual["root_sha256"] == actual["mirror_sha256"] == entry["sha256"] and
                  path.stat().st_size == mirror.stat().st_size == entry["bytes"])
        items.append({**entry, **actual, "passed": passed})
    if raise_on_failure:
        require(tuple(x["path"] for x in items) == SOURCES and all(x["passed"] for x in items),
                "Root or artifact source fails its predeclared source lock")
        require(sha(OUT / "reconciliation_plan.json") == lock["reconciliation_plan_sha256"], "Plan lock")
    return items


def observed_modules():
    observed = []
    for name, module in sys.modules.items():
        filename = getattr(module, "__file__", None)
        if not filename:
            continue
        path = Path(filename).resolve()
        if path.is_relative_to(ROOT):
            observed.append({"module": name, "path": str(path.relative_to(ROOT)), "sha256": sha(path)})
    return observed


def deadline(signum, frame):
    raise TimeoutError("E004 cumulative 1200-second limit")


def main():
    os.chdir(ROOT)
    for name in THREADS:
        os.environ[name] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    manifest_path = OUT / "source_manifest.json"
    plan_path = OUT / "reconciliation_plan.json"
    log_path = OUT / "execution.log"
    lock, plan = read(manifest_path), read(plan_path)
    attempt = lock["attempts"][-1]
    prior_path = attempt.get("previous_reconciliation")
    previous = read(ROOT / prior_path) if prior_path else {}
    history = previous.get("execution_history", [])
    prior_runtime = sum(a["resource_use"]["duration_s"] for a in history)
    corrections = previous.get("deviations", [])
    spec = read(ROOT / "inputs/experiment_spec.json")
    required = spec["required_artifacts"]
    start_wall = now()
    source_pre, source_post, phases, modules, checks = [], [], [], [], []
    deviations = []
    points, flags, counts, reports, provenance = {}, {}, {}, {}, {}
    lock_before = sha(manifest_path)
    plan_before = sha(plan_path)
    failure = None
    current = None
    signal.signal(signal.SIGALRM, deadline)
    resource.setrlimit(resource.RLIMIT_AS, (2048 * 2**20, resource.getrlimit(resource.RLIMIT_AS)[1]))
    signal.setitimer(signal.ITIMER_REAL, max(.001, 1197 - prior_runtime - (time.monotonic()-START)))

    def enter(name):
        nonlocal current
        current = {"phase": name, "start_utc": now(), "start_resources": runtime()}
        phases.append(current)
        print(json.dumps({"event": "phase_start", **current}), flush=True)

    def leave(status):
        nonlocal current
        current.update(status=status, end_utc=now(), end_resources=runtime())
        print(json.dumps({"event": "phase_end", **current}), flush=True)
        current = None

    with log_path.open("a", buffering=1) as stream, redirect_stdout(stream), redirect_stderr(stream):
        print(json.dumps({"event": "attempt_start", "attempt": attempt["id"], "start_utc": start_wall,
            "entry": sys.orig_argv, "entry_path": str(Path(__file__).resolve()), "source_lock_sha256": lock_before,
            "plan_sha256": plan_before, "source_hashes": {x["path"]: x["sha256"] for x in attempt["sources"]},
            "python_version": sys.version, "python_executable": sys.executable,
            "thread_environment": {k: os.environ[k] for k in THREADS}, "archived_only": True}))
        try:
            enter("verify_source_lock")
            require(sys.orig_argv == ["python3", "-B", "run_e004.py"] and sys.dont_write_bytecode
                    and attempt["entry_command"] == "python3 -B run_e004.py", "Locked entry command mismatch")
            require(attempt["ordered_phases"] == list(PHASES), "Locked phase ordering mismatch")
            source_pre = checked_sources(lock, attempt, False)
            checked_sources(lock, attempt, True)
            require(sha(ROOT / "inputs/experiment_spec.json") == lock["spec_sha256"], "Frozen E004 spec")
            require(plan["replay_e004_abs_pp"] == 1e-12 and plan["replay_e003_abs_pp"] == 1e-10
                    and plan["live_native_absolute"] == 1e-10, "Frozen comparison tolerances")
            provenance = historical_provenance(lock)
            leave("passed")
            enter("formal.main")
            formal = importlib.import_module("formal")
            print(json.dumps({"event": "production_imports", "observed": observed_modules(),
                              "numpy_version": formal.np.__version__}))
            points, flags, counts = formal.main(provenance, history)
            leave("passed")
            enter("verify_handoff.main")
            verifier = importlib.import_module("verify_handoff")
            print(json.dumps({"event": "verification_imports", "observed": observed_modules()}))
            reports = verifier.main(OUT, ARCHIVE, E003 / "implementation/artifacts", plan)
            require(set(reports) == {"replay", "live"} and all(r["passed"] for r in reports.values()),
                    "Independent archive reconciliation has an unresolved discrepancy")
            leave("passed")
            enter("prepare_handoff")
            source_post = checked_sources(lock, attempt, True)
            modules = observed_modules()
            require([m["path"] for m in modules] == attempt["ordered_local_loads"] and
                    all(m["sha256"] == next(x["sha256"] for x in source_post if x["path"] == m["path"])
                        for m in modules), "Actual local module load paths or digests differ from predeclarations")
            require(sha(manifest_path) == lock_before and sha(plan_path) == plan_before, "Source locks changed")
            missing = [name for name in required if name != "artifacts/source_reconciliation.json" and
                       (not (ROOT / name).is_file() or not (ROOT / name).stat().st_size)]
            require(not missing, f"Missing required files before publication: {missing}")
            require(runtime()["peak_rss_mib"] <= 2048 and prior_runtime + runtime()["duration_s"] <= 1200,
                    "E004 resource cap exceeded")
            for name, report in reports.items():
                require(report["passed"] and read(OUT / f"{name}_reconciliation.json")["passed"],
                        f"Written {name} reconciliation must pass")
            require(set(flags) == set(plan["primary_thresholds_pp"]) and len(points) == 12 and
                    all(flags[k]["point_threshold"] == v for k, v in plan["primary_thresholds_pp"].items()),
                    "Locked formal score and threshold coverage")
            checks = [{"artifact": name, "sha256": sha(ROOT / name), "bytes": (ROOT / name).stat().st_size}
                      for name in required if name not in ("artifacts/source_reconciliation.json",
                           "artifacts/execution.log", "artifacts/formal_audit.json", "artifacts/formal_metrics.json")]
            leave("passed")
        except Exception as exc:
            failure = f"{type(exc).__name__}: {exc}"
            if current is not None:
                deviations.append(f"Attempt {attempt['id']} {current['phase']} stopped. {failure}")
                leave("failed")
            else:
                deviations.append(f"Attempt {attempt['id']} stopped. {failure}")
            traceback.print_exc()
            source_post = checked_sources(lock, attempt, False)
            modules = observed_modules()
        finally:
            # Reserve the remaining deadline margin for closing and publishing the failure or final result.
            signal.setitimer(signal.ITIMER_REAL, 0)
            print(json.dumps({"event": "attempt_end", "attempt": attempt["id"],
                "end_utc": now(), "resource_use": runtime(), "outcome": "failed" if failure else "passed",
                "source_post": source_post, "actual_local_loads": modules, "failure": failure}))

    resource_use = runtime()
    evidence = {"id": attempt["id"], "start_utc": start_wall, "end_utc": now(), "resource_use": resource_use,
                "status": "failed" if failure else "passed", "phases": phases,
                "source_manifest_sha256": lock_before, "source_pre": source_pre, "source_post": source_post,
                "actual_local_loads": modules, "failure": failure}
    source_rec_path = OUT / "source_reconciliation.json"
    result_path = ROOT / "result.json"
    current_artifacts = {"artifacts/" + p.name for p in OUT.iterdir() if p.is_file()}
    current_artifacts.add("artifacts/source_reconciliation.json")
    missing = sorted(set(required) - current_artifacts)
    allowed = set(required) | set(attempt.get("preserved_artifacts", []))
    unexpected = sorted(current_artifacts - allowed)
    if unexpected or missing:
        deviations.append(f"Artifact inventory difference. Missing {missing}. Unexpected {unexpected}.")
        failure = failure or deviations[-1]
    if prior_runtime + resource_use["duration_s"] > 1200:
        failure = failure or "Cumulative runtime exceeded"
        deviations.append(failure)
    pass_source = failure is None and tuple(x["phase"] for x in phases) == PHASES
    source_report = {"experiment_id": "E004", "round": 4, "passed": pass_source,
                     "source_manifest_sha256": lock_before, "plan_sha256": plan_before,
                     "historical_provenance": provenance, "execution_history": [*history, evidence],
                     "cumulative_resource_use_s": prior_runtime + resource_use["duration_s"],
                     "closed_execution_log": {"path": "artifacts/execution.log", "sha256": sha(log_path),
                                              "bytes": log_path.stat().st_size},
                     "matched_required_artifacts": checks, "declared_handoff_artifacts": sorted(current_artifacts),
                     "missing_required_artifacts": missing, "unexpected_artifacts": unexpected,
                     "deviations": [*corrections, *deviations]}
    save(source_rec_path, source_report)
    formal_audit_path, formal_metrics_path = OUT / "formal_audit.json", OUT / "formal_metrics.json"
    audit = read(formal_audit_path) if formal_audit_path.exists() else {"experiment_id": "E004", "round": 4}
    metrics_file = read(formal_metrics_path) if formal_metrics_path.exists() else {"experiment_id": "E004", "round": 4}
    bad = sum(not c["passed"] for c in audit.get("checks", {}).values())
    bad += sum(not r["passed"] for r in reports.values())
    if not pass_source:
        bad = max(1, bad)
    valid = pass_source and bad == 0
    metrics = {"correctness_errors": bad}
    if counts:
        metrics["live_record_count"] = sum(counts.values())
    gates = {"pilot_gate_pass": None, "verified_failed_effect_cells": None}
    if valid:
        failed_cells = sum(not (v["point_pass"] and v["positive_lcb_pass"]) for v in flags.values())
        gates = {"pilot_gate_pass": int(failed_cells == 0), "verified_failed_effect_cells": failed_cells}
        metrics.update(points, **gates)
    metrics_file.update({**metrics, **gates, "primary_checks": flags if valid else None,
                         "primary_gate_unevaluated_reason": None if valid else failure})
    save(formal_metrics_path, metrics_file)
    audit.update(completeness={"status": "complete" if valid else "incomplete", "required_artifacts": required,
        "missing_required_artifacts": missing, "gate_unevaluated_reason": None if valid else failure,
        "correctness_errors": bad, **gates}, actual_runtime=resource_use, attempt_history=[*history, evidence],
        cumulative_duration_s=prior_runtime + resource_use["duration_s"],
        output_sha256={str(p.relative_to(ROOT)): sha(p) for p in OUT.iterdir()
                       if p.is_file() and p != formal_audit_path})
    save(formal_audit_path, audit)
    exit_code = 0 if valid else (124 if failure and failure.startswith("TimeoutError") else 1)
    seed_metrics = {k: v for k, v in metrics.items() if k != "live_record_count"}
    save(result_path, {"schema_version": 1, "direction_id": "d01", "round": 4, "experiment_id": "E004",
        "status": "completed" if valid else ("partial" if points else "failed"),
        "agent_reported": {"exit_code": exit_code, "duration_s": prior_runtime + runtime()["duration_s"],
                           "gpu_hours": 0, "deviations": [*corrections, *deviations]},
        "metrics": metrics,
        "per_seed": [{"seed": seed, "score": gates["pilot_gate_pass"], **seed_metrics,
                      **({"live_records_per_seed": counts[seed]} if seed in counts else {})} for seed in (101, 202)],
        "source_files": [*SOURCES, *attempt.get("preserved_sources", [])],
        "artifacts": [name for name in required if (ROOT / name).is_file()] +
                     sorted(str(p.relative_to(ROOT)) for p in OUT.iterdir()
                            if p.is_file() and str(p.relative_to(ROOT)) not in required),
        "notes": ("Refit frozen policies on 40 pilot prompts, scored all 120 formal prompts, and audited both "
                  "live seed panels on CPU. Independently reconciled replay intervals and live accounting."
                  if valid else f"Execution stopped with incomplete verification. {failure}")})
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
