"""Local, temporary authentication observations. No vehicle actuation."""
import hashlib
import json
import math
import os
import secrets
import threading
import time
from pathlib import Path


class IntegrationState:
    def __init__(self, runtime_dir, ttl_s=2.0):
        self.lock = threading.RLock()
        self.instance_id = secrets.token_hex(16)
        self.ttl_s = float(ttl_s)
        self.last = None
        self.subject_salt = secrets.token_bytes(32)
        self.token = os.environ.get("ADS_BRIDGE_TOKEN") or secrets.token_urlsafe(32)
        if len(self.token) < 24:
            raise ValueError("ADS_BRIDGE_TOKEN requiere al menos 24 caracteres.")
        directory = Path(runtime_dir)
        directory.mkdir(parents=True, exist_ok=True)
        self.token_path = directory / "bridge_token.txt"
        self.token_path.write_text(self.token, encoding="utf-8")
        try:
            self.token_path.chmod(0o600)
        except OSError:
            pass

    def record(self, result, *, demo_rgb, source="session", eligible=False):
        """A completed result keeps its original timestamp, even when polled."""
        now = time.time()
        name = result.get("persona")
        subject = hashlib.sha256(self.subject_salt + str(name).encode()).hexdigest()[:16] if name and name != "desconocido" else ""
        with self.lock:
            self.last = {
                "instance_id": self.instance_id,
                "attempt_id": secrets.token_hex(16),
                "issued_at_unix": now,
                "expires_at_unix": now + self.ttl_s,
                "algorithm_authorized": bool(result.get("autorizado")),
                "demo_rgb": bool(demo_rgb),
                "eligible_for_start": bool(eligible and source == "session"),
                "source": source,
                "subject_id": subject,
                "reason": str(result.get("causa") or "unknown"),
                "similarity": result.get("confianza"),
                "mode": result.get("modo", "unknown"),
            }
            return dict(self.last)

    def revoke(self, reason):
        with self.lock:
            if self.last is not None:
                self.last["eligible_for_start"] = False
                self.last["reason"] = reason

    def clear(self):
        with self.lock:
            self.last = None

    def snapshot(self, camera_ready, closing=False):
        with self.lock:
            last = dict(self.last) if self.last else None
        return {"schema_version": 1, "instance_id": self.instance_id,
                "observed_at_unix": time.time(), "camera_ready": bool(camera_ready),
                "closing": bool(closing), "decision": last}


def validate_snapshot(snapshot, now=None, *, permit_demo=False, max_clock_skew_s=0.5):
    """Fail closed on missing, stale, demo, malformed or future data."""
    now = time.time() if now is None else now
    if not isinstance(snapshot, dict) or snapshot.get("schema_version") != 1:
        return False, "invalid_schema"
    observed = snapshot.get("observed_at_unix")
    if not isinstance(observed, (float, int)) or not math.isfinite(observed) or not -max_clock_skew_s <= now-observed <= 1.0:
        return False, "stale_source"
    if snapshot.get("closing") or snapshot.get("camera_ready") is not True:
        return False, "camera_unavailable"
    d = snapshot.get("decision")
    if not isinstance(d, dict) or not d.get("attempt_id") or d.get("instance_id") != snapshot.get("instance_id"):
        return False, "no_decision"
    for key in ("issued_at_unix", "expires_at_unix"):
        if not isinstance(d.get(key), (float, int)) or not math.isfinite(d[key]):
            return False, "invalid_time"
    if not 0 < d["expires_at_unix"]-d["issued_at_unix"] <= 2.1:
        return False, "invalid_ttl"
    if d["issued_at_unix"] > now+max_clock_skew_s or d["expires_at_unix"] <= now:
        return False, "expired_or_future"
    if d.get("demo_rgb") is not False and not permit_demo:
        return False, "rgb_demo"
    if d.get("algorithm_authorized") is not True or d.get("eligible_for_start") is not True or d.get("source") != "session":
        return False, "not_authorized"
    return True, "authorized_observation"


class OneShotReceiver:
    """Virtual start receiver. Consumes each attempt once, with no actuator."""
    def __init__(self, ledger_path=None):
        self.consumed = set()
        self.ledger_path = Path(ledger_path) if ledger_path else None
        if self.ledger_path and self.ledger_path.exists():
            values = json.loads(self.ledger_path.read_text(encoding="utf-8"))
            if not isinstance(values, list) or any(not isinstance(p, list) or len(p) != 2 or not all(isinstance(v,str) for v in p) for p in values):
                raise ValueError("Invalid consumed-attempt ledger")
            self.consumed = {tuple(p) for p in values}

    def consume(self, snapshot, now=None, *, stationary=True, permit_demo=False):
        ok, reason = validate_snapshot(snapshot, now, permit_demo=permit_demo)
        if not ok:
            return False, reason
        if not stationary:
            return False, "vehicle_not_stationary"
        d = snapshot["decision"]
        key = (d["instance_id"], d["attempt_id"])
        if key in self.consumed:
            return False, "already_consumed"
        self.consumed.add(key)
        if self.ledger_path:
            self.ledger_path.parent.mkdir(parents=True,exist_ok=True)
            temporary = self.ledger_path.with_name(self.ledger_path.name+".tmp")
            try:
                temporary.write_text(json.dumps(sorted(self.consumed)),encoding="utf-8")
                temporary.replace(self.ledger_path)
            except OSError:
                return False, "ledger_write_failed"
        return True, "virtual_start_accepted"
