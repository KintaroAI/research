"""Single-owner research campaigns. No unattended dispatch of queue entries."""
from contextlib import contextmanager
import fcntl
import hashlib
import json
from pathlib import Path
import re
import subprocess
import time

from .preflight import Requirement, assess
from .runner import ROOT, revision, write
from . import vision

TOPICS = dict(F="llm-fundamentals", C="column", S="thalamus-sorter", V="visual-motor-agent")
SHARES = dict(main=60, exploration=20, integration=10, infrastructure=10)
QUEUE = Path(__file__).with_name("queue.json")


def slug(name):
    if not re.fullmatch("[a-z][a-z0-9-]{0,63}", name):
        raise ValueError("expected a short lower-case name")
    return name


def queue(path=QUEUE):
    items = {}
    for entry in json.loads(path.read_text()):
        key = slug(entry["id"])
        if key in items or entry["track"] not in SHARES or not entry["evidence"]:
            raise ValueError(f"invalid queue entry {key}")
        for field in ("title", "hypothesis", "test", "prerequisite", "stop", "cost"):
            if not entry[field].strip():
                raise ValueError(f"empty {field} in {key}")
        for ref in entry["evidence"]:
            topic = ROOT / TOPICS[ref[0]]
            reports = list(topic.glob(f"{int(ref[1:]):05d}-*/README.md"))
            if len(reports) != 1:
                raise ValueError(f"missing or ambiguous report {ref}")
        items[key] = entry
    if not items:
        raise ValueError("empty queue")
    return items


def start(home, name, objective, success, minutes, limit, items):
    available = queue()
    if not items or len(set(items)) != len(items) or min(limit, minutes) < 1:
        raise ValueError("provide distinct studies and a positive time and count budget")
    if not objective.strip() or not success.strip():
        raise ValueError("state the objective and success condition")
    now = time.time()
    state = dict(name=slug(name), objective=objective, success=success, minutes=minutes,
                 deadline=now+60*minutes, limit=limit, source=revision(),
                 queue=[available[k] for k in items], history=[], active=None)
    folder = home / name
    folder.mkdir(parents=True, exist_ok=False)
    write(folder / "state.json", state)
    return state


@contextmanager
def locked(home, name):
    folder = home / slug(name)
    with (folder / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = folder / "state.json"
        state = json.loads(path.read_text())
        yield state
        write(path, state)


def next_item(state):
    history = state["history"]
    if history and history[-1]["outcome"] in ("success", "blocked"):
        return None, history[-1]["outcome"]
    if time.time() >= state["deadline"]:
        return None, "time expired"
    if state["active"]:
        return None, "active study requires a disposition"
    if len(history) >= state["limit"]:
        return None, "study budget spent"
    if len(history) >= 2 and all(h["outcome"] == "inconclusive" for h in history[-2:]):
        return None, "two inconclusive studies"
    if len(history) == len(state["queue"]):
        return None, "scope exhausted"
    return state["queue"][len(history)], "ready for preflight"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def committed(path):
    relative = path.resolve().relative_to(ROOT)
    recorded = subprocess.check_output(["git", "show", f"HEAD:{relative}"], cwd=ROOT)
    if recorded != path.read_bytes():
        raise ValueError(f"commit {relative} before collecting evidence")


def preflight(item, spec_path, evidence_path):
    """A committed protocol defines expected cells independently of observed cells."""
    spec = json.loads(spec_path.read_text())
    evidence = json.loads(evidence_path.read_text())
    if spec["id"] != item["id"] or evidence["spec_sha256"] != digest(spec_path):
        raise ValueError("measurements do not match the requested study and setup")
    if not spec["setup"].strip() or not spec["claim"].strip():
        raise ValueError("missing setup or claim")
    plan = (ROOT / spec["plan"]).resolve()
    if plan.parent.parent not in {ROOT / t for t in TOPICS.values()} or plan.parent.name != "tasks" or not plan.is_file():
        raise ValueError("link the topic's numbered plan")
    if digest(plan) != spec["plan_sha256"]:
        raise ValueError("plan changed, repeat preflight")
    if not re.fullmatch(r"[0-9]{5}-.+\.md", plan.name):
        raise ValueError("numbered plan required")
    committed(plan)
    committed(spec_path)
    checks, measures = [], {}
    for kind in ("input", "control", "measurement"):
        if not spec[kind]:
            raise ValueError(f"missing {kind} check")
        checks.extend(Requirement(**req) for req in spec[kind])
    for row in evidence["observations"]:
        key = row["metric"], row["group"]
        if key in measures:
            raise ValueError(f"duplicate observation {key}")
        measures[key] = row["value"], row["count"]
    report = assess(spec["claim"], checks, measures)
    if spec["id"] == "vision-transfer" and plan.parent.parent != ROOT / TOPICS["V"]:
        raise ValueError("vision plan required")
    if plan.parent.parent == ROOT / TOPICS["V"]:
        if spec["codec"] == "paired-v450":
            gate = vision.read(evidence_path.parent / evidence["vision_summary"], spec["vision"])
            report["vision"] = gate
            report["passed"] &= gate["passed"]
        elif spec["codec"] != "custom" or len(spec["input"]) < 2:
            raise ValueError("supply a paired-frame test or custom task-specific subgroups")
    report.update(spec=spec, evidence_sha256=digest(evidence_path),
                  spec_sha256=digest(spec_path), evidence_path=str(evidence_path.absolute()))
    return report


def admit(state, item_id, spec_path, evidence_path):
    item, reason = next_item(state)
    if not item or item["id"] != item_id:
        raise ValueError(f"cannot admit {item_id} ({reason})")
    report = preflight(item, spec_path, evidence_path)
    attempt = dict(id=item_id, preflight=report, source=revision(), started=time.time())
    if not report["passed"]:
        state["history"].append(dict(attempt, outcome="blocked", ended=time.time(),
                                     finding="Prerequisite failed. Audit the setup."))
    elif time.time() >= state["deadline"]:
        raise ValueError("time expired during preflight")
    else:
        state["active"] = attempt
    return report


def finish(state, item_id, outcome, finding, report):
    active = state["active"]
    if not active or active["id"] != item_id or not finding.strip():
        raise ValueError("supply the active study and a concrete result")
    if outcome not in ("success", "negative", "inconclusive", "blocked", "progress"):
        raise ValueError("unknown outcome")
    if not report.is_file() or report.stat().st_size == 0:
        raise ValueError("attach a report or an interruption note")
    state["history"].append(dict(active, outcome=outcome, finding=finding,
                                 report=str(report.absolute()), report_sha256=digest(report),
                                 ended=time.time()))
    state["active"] = None
