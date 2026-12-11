#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 hutchx86
"""Local web console for one diy-key instance.

Five views cover the key's real state: Activity (tasks, queues, resources),
Services (core, database and model endpoints), Modules (every AI feature and its
settings), Models/endpoints and Settings. Settings are written to this target's diykey.env
through catalog.py and envfile.py, so the page behaves the same under systemd,
launchd and Docker.

Writes need the UI access token: DIYKEY_WEBUI_TOKEN, or else
<state-dir>/webui-token (0600, created on first start). Requests whose Host
header is a DNS name outside DIYKEY_WEBUI_HOSTS are refused, so a DNS-rebinding
page cannot reach the UI through the browser of someone on the LAN. Logs also
need the token because they can contain camera and person names.
"""
import argparse
import html
import ipaddress
import json
import logging
import os
import secrets
import signal
import sys
import threading
from collections import OrderedDict
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib import parse as urlparse

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
for _path in (_ROOT, _HERE, os.path.join(_ROOT, "stage3_wss"),
              os.path.join(_ROOT, "stage6_orchestrator")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from core import config  # noqa: E402
import activity  # noqa: E402
import cameras  # noqa: E402
import catalog  # noqa: E402
import chatgpt_auth  # noqa: E402
import cloud_config  # noqa: E402
import cloud_vision  # noqa: E402
import convert_jobs  # noqa: E402
import envfile  # noqa: E402
import model_kinds  # noqa: E402
import models_lib  # noqa: E402
import payload  # noqa: E402
import runtime_snapshot  # noqa: E402
import settings  # noqa: E402
import system_stats  # noqa: E402
import targets  # noqa: E402

try:
    import convert_jobs  # noqa: E402
except ImportError:
    convert_jobs = None

log = logging.getLogger("orchestrator-webui")
MAX_BODY = 128 << 10
CSRF_MAX = 256
CSRF_TOKENS = OrderedDict()
CSRF_LOCK = threading.Lock()
TOKEN_FILE = "webui-token"
# The live feed is a tail, not a log view; counters and stage averages still use
# the whole counter window inside activity.read.
ACTIVITY_FEED_LIMIT = 15

COUNTER_LABELS = [
    ("tags", "Events tagged"),
    ("describe", "Descriptions"),
    ("verify", "Verifications"),
    ("search", "Searches"),
    ("faces", "Face tasks"),
    ("speech", "Speech"),
]


def _new_token():
    """Issue a page token; the oldest is dropped once CSRF_MAX are live, so page
    loads by someone else cannot flush the operator's token all at once."""
    token = secrets.token_urlsafe(24)
    with CSRF_LOCK:
        CSRF_TOKENS[token] = True
        while len(CSRF_TOKENS) > CSRF_MAX:
            CSRF_TOKENS.popitem(last=False)
    return token


def _check_token(token):
    with CSRF_LOCK:
        return token in CSRF_TOKENS


def load_ui_token(state_dir):
    """DIYKEY_WEBUI_TOKEN, else <state-dir>/webui-token, created (0600) when missing."""
    env = (os.environ.get("DIYKEY_WEBUI_TOKEN") or "").strip()
    if env:
        return env
    path = os.path.join(state_dir, TOKEN_FILE)
    try:
        with open(path) as f:
            token = f.read().strip()
        if token:
            return token
    except FileNotFoundError:
        pass
    token = secrets.token_urlsafe(24)
    os.makedirs(state_dir, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(token + "\n")
    return token


def _host_allowed(host_header, extra_hosts=()):
    """Accept an IP literal, localhost, or a name listed in extra_hosts. A DNS
    rebinding attack always arrives with the attacker's DNS name in Host."""
    host = (host_header or "").strip().lower()
    if not host:
        return False
    if host.startswith("["):
        host = host[1:host.find("]")] if "]" in host else ""
    elif host.count(":") == 1:
        host = host.rsplit(":", 1)[0]
    if host == "localhost" or host in extra_hosts:
        return True
    try:
        ipaddress.ip_address(host)
    except ValueError:
        return False
    return True


def _is_loopback(bind):
    if bind in ("localhost", "::1"):
        return True
    try:
        return ipaddress.ip_address(bind).is_loopback
    except ValueError:
        return False


def read_runtime(state_dir):
    try:
        with open(os.path.join(state_dir, "runtime.json")) as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def _effective_values(env_file, environ=None):
    """Raw file values, with the process environment filling keys the file omits."""
    environ = os.environ if environ is None else environ
    file_values, error = envfile.read(env_file)
    values = {}
    for key in catalog.SETTINGS:
        if key in file_values:
            values[key] = file_values[key]
        else:
            values[key] = environ.get(key, "")
    # Read-only inputs the Services view needs; not editable in the console.
    for key in ("DIYKEY_PG", "DIYKEY_PG_SOCKET"):
        values[key] = file_values.get(key, environ.get(key, ""))
    return values, file_values, error


def _setting_rows(specs, values, file_values, environ=None):
    environ = os.environ if environ is None else environ
    rows = []
    for spec in specs:
        raw = values.get(spec["key"], "")
        if spec["kind"] == "bool":
            present = catalog.as_bool(raw, bool(spec["default"]))
        else:
            present = bool(str(raw or "").strip())
        rows.append({
            **spec,
            "value": "" if spec["secret"] else str(raw or ""),
            "set": present,
            "from_file": spec["key"] in file_values,
            "from_env": spec["key"] not in file_values and bool(
                environ.get(spec["key"], "").strip()),
        })
    return rows


def _protect_drift(sent, now_flags):
    """The first getInfo flag Protect last got that differs from what the running core
    would send now, or None. The core keeps the flags of its last getInfo reply only."""
    if not isinstance(sent, dict) or not isinstance(sent.get("flags"), dict):
        return None
    differ = []
    for flag in catalog.FLAG_LABELS:
        was = catalog.flag_value(sent["flags"], flag)
        if was is not None and was != now_flags[flag]:
            differ.append(flag)
    if not differ:
        return None
    flag = differ[0]
    return {"flag": flag, "label": catalog.FLAG_LABELS[flag],
            "sent": catalog.flag_value(sent["flags"], flag), "now": now_flags[flag],
            "at": sent.get("at") or "", "flags": differ}


def _recent_jobs(state_dir, environ=None):
    """The last conversion jobs, or [] when the job folder can't be read."""
    if convert_jobs is None:
        return []
    try:
        return convert_jobs.recent(state_dir, environ=environ) or []
    except Exception as e:  # noqa: BLE001 - a broken job folder must not break the page
        log.warning("conversion jobs unavailable: %s", e)
        return []


def _failed_jobs(state_dir, environ=None):
    """Failed conversion jobs, for Needs attention."""
    failed = []
    for record in _recent_jobs(state_dir, environ):
        if not isinstance(record, dict):
            continue
        status = record.get("status") if isinstance(record.get("status"), dict) else record
        if status.get("state") == "failed":
            failed.append({"id": str(record.get("id") or ""),
                           "exporter": str(record.get("exporter") or ""),
                           "error": catalog.first_line(status.get("error"))})
    return failed


def attention(reporting, modules, pending, apply, drift, jobs):
    """Overview's Needs attention items, worst first. Ids are stable so the page can link
    to one and keep it dismissed."""
    items = []
    if reporting["state"] != "running":
        age = reporting["age_s"]
        if age is None:
            detail = "It has written no status."
        else:
            ago = f"{int(age)} s" if age < 60 else targets.hours_minutes(age)
            detail = f"Its last status is {ago} old."
        items.append({
            "id": "core-silent", "level": "bad", "title": "The key core isn't reporting",
            "detail": detail, "action": {"kind": "restart", "target": "core"}})
    for row in modules:
        if row["fail_reason"] and not row.get("follows"):
            items.append({
                "id": f"model-failed:{row['id']}", "level": "bad",
                "title": f"{row['name']} failed to load", "detail": row["fail_reason"],
                "action": {"kind": "feature", "target": row["id"]}})
    names = {e["id"]: e["name"] for e in convert_jobs.exporters()} if convert_jobs else {}
    for job in jobs:
        name = names.get(job["exporter"]) or job["exporter"] or "A model"
        items.append({
            "id": f"job-failed:{job['id']}", "level": "bad",
            "title": f"{name} couldn't be added",
            "detail": job["error"], "action": {"kind": "job", "target": job["id"]}})
    if pending:
        count = len(pending)
        items.append({
            "id": "pending-restart", "level": "warn",
            "title": "diykey.env differs from the running core",
            "detail": (f"{count} saved setting{'s wait' if count > 1 else ' waits'} to take "
                       f"effect {apply['takes_effect']}: "
                       + ", ".join(row["label"] for row in pending) + "."),
            "action": {"kind": "restart", "target": "core"}})
    if drift:
        items.append({
            "id": "protect-drift", "level": "warn",
            "title": "Protect hasn't picked up a change",
            "detail": (f"Its last getInfo has {drift['flag']}: "
                       f"{str(drift['sent']).lower()}, but the key now sends "
                       f"{str(drift['now']).lower()}. Protect asks again when the key "
                       "reconnects; a restart does that."),
            "action": {"kind": "protect", "target": drift["flag"]}})
    return items


def build_status(state_dir, hostname, device_id, diykey_cfg, environ=None,
                 platform=None, now=None):
    environ = os.environ if environ is None else environ
    runtime = read_runtime(state_dir)
    now = now or datetime.now(timezone.utc)
    try:
        metrics = system_stats.collect_instant_metrics()
    except Exception as e:  # noqa: BLE001 - the UI must still render
        log.warning("metrics unavailable: %s", e)
        metrics = {}
    adopted = config.is_adopted(state_dir)
    adopt = config.read_adopt_state(state_dir)
    hosts = adopt.get("hosts") or []
    console = ""
    if isinstance(runtime, dict):
        console = runtime.get("console_host") or ""
    if not console and hosts:
        console = str(hosts[0])
    queues = runtime.get("queues") if isinstance(runtime, dict) else {}
    models = runtime.get("models") if isinstance(runtime, dict) else []
    age = payload.runtime_age(runtime, now)
    target = targets.detect(state_dir, environ, platform)
    values, file_values, env_error = _effective_values(target["env_file"], environ)
    if target["kind"] == "docker":
        pending = sorted(envfile.container_changes(environ, target["env_file"]))
    else:
        pending = sorted(key for key, value in file_values.items()
                         if key in catalog.SETTINGS
                         and str(value) != str(environ.get(key, "")))
    target["pending"] = len(pending)
    target["pending_keys"] = pending[:40]
    pending_rows = catalog.pending_rows(pending[:40])
    core = {k: runtime[k] for k in runtime_snapshot.OPTIONAL if k in (runtime or {})}
    reporting = targets.core_reporting(runtime, now)
    # The web UI shares the core's environment (run_all starts both), so this is what the
    # running core would put in getInfo now.
    now_flags = catalog.advertised(environ, exact=True)
    sent = core.get("feature_flags") if isinstance(core.get("feature_flags"), dict) else None
    modules = catalog.describe_modules(values, warmup=core.get("warmup"),
                                       sent_flags=(sent or {}).get("flags"),
                                       now_flags=now_flags)
    models_status = models_lib.status(state_dir, target, environ, runtime)
    for row in modules:
        for slot in row["model_slots"]:
            slot["kind"] = slot.get("kind") or model_kinds.kind_for_setting(slot["key"]) or ""
        unsaved = any(p["feature"] == row["id"] for p in pending_rows)
        row["problem"] = None if unsaved or reporting["state"] != "running" else \
            catalog.problem(row, core.get("warmup"), models_status["items"],
                            models_status["servers"])
    # Flags from a core that stopped reporting say nothing about the running one.
    drift = _protect_drift(sent, now_flags) if reporting["state"] == "running" else None
    apply = targets.apply_info(state_dir, environ, platform, target)
    system = _setting_rows(catalog.SYSTEM, values, file_values, environ)
    events, counters, stages = activity.read(state_dir, limit=ACTIVITY_FEED_LIMIT, now=now)
    counter_rows = []
    for key, label in COUNTER_LABELS:
        row = counters.get(key) or {}
        if isinstance(row, dict):
            ok, failed = int(row.get("ok", 0)), int(row.get("failed", 0))
        else:
            ok, failed = int(row or 0), 0
        counter_rows.append({"id": key, "label": label, "count": ok, "failed": failed})
    orchestrator = settings.summary(state_dir)
    services = targets.service_rows(state_dir, values, orchestrator=orchestrator,
                                     environ=environ, platform=platform,
                                     runtime=runtime, now=now)
    return {
        "attention": attention(reporting, modules, pending_rows, apply, drift,
                               _failed_jobs(state_dir, environ)),
        "core_reporting": reporting,
        "apply": apply,
        "protect_drift": drift,
        "pending": pending_rows,
        "instance": {
            "hostname": hostname,
            "device_id": device_id,
            "model": "UP-AI-KEY",
            "firmware": config.effective_fw_version(diykey_cfg, state_dir),
            "adopted": adopted,
            "console": console,
            "connected": bool(runtime.get("connected")) if isinstance(runtime, dict) else False,
            "ai_mode": (runtime.get("ai_mode") if isinstance(runtime, dict) else "") or "",
            "runtime_age": age,
        },
        "target": {**target, "error": env_error},
        "metrics": metrics,
        # Empty when the metrics failed: that is not "this host has no reader".
        "unread": system_stats.unread(metrics) if metrics else {},
        "core": core,
        "queues": queues if isinstance(queues, dict) else {},
        "models": models_status,
        "cameras": cameras.listing(state_dir, values),
        "cloud": cloud_view(state_dir),
        "jobs": _recent_jobs(state_dir, environ),
        "modules": modules,
        "hardware": catalog.hardware(),
        "system": system,
        "activity": {
            "counters": counter_rows,
            "events": events,
            "stages": stages,
            "labels": [{"id": key, "label": label} for key, label in COUNTER_LABELS],
        },
        "services": services,
        "orchestrator": {
            **orchestrator,
            "last": settings.read_status(state_dir),
        },
    }


def _send(handler, status, body, content_type="application/json"):
    handler.send_response(status)
    handler.send_header("Content-Type", content_type)
    handler.send_header("Cache-Control", "no-store")
    handler.send_header("X-Content-Type-Options", "nosniff")
    handler.send_header("X-Frame-Options", "DENY")
    handler.send_header("Referrer-Policy", "no-referrer")
    handler.send_header(
        "Content-Security-Policy",
        "default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; "
        "connect-src 'self'; img-src 'self' data:; font-src 'self'; base-uri 'none'; "
        "form-action 'self'; frame-ancestors 'none'")
    handler.send_header("Content-Length", str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)


# The page's fonts ship with it (SIL OFL, see fonts/OFL-*.txt): the key runs on the LAN and
# must not fetch anything from outside to draw its page.
FONT_DIR = os.path.join(_HERE, "fonts")
FONTS = frozenset({"Geist.woff2", "GeistMono.woff2", "IBMPlexSans.woff2",
                   "IBMPlexMono-400.woff2", "IBMPlexMono-500.woff2", "IBMPlexMono-600.woff2"})


def _send_font(handler, name):
    """One of FONTS; anything else is 404, so no other file can be read this way."""
    body = None
    if name in FONTS:
        try:
            with open(os.path.join(FONT_DIR, name), "rb") as f:
                body = f.read()
        except OSError:
            pass
    if body is None:
        _json(handler, 404, {"error": "not found"})
        return
    handler.send_response(200)
    handler.send_header("Content-Type", "font/woff2")
    handler.send_header("Cache-Control", "max-age=604800")
    handler.send_header("X-Content-Type-Options", "nosniff")
    handler.send_header("Content-Length", str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)


def _json(handler, status, obj):
    _send(handler, status, json.dumps(obj).encode())


def _read_body(handler):
    try:
        length = int(handler.headers.get("Content-Length", "0"))
    except ValueError:
        length = 0
    if length < 0 or length > MAX_BODY:
        return None, "request body too large"
    raw = handler.rfile.read(length)
    if not raw:
        return {}, ""
    try:
        body = json.loads(raw)
    except json.JSONDecodeError:
        return None, "invalid JSON"
    if not isinstance(body, dict):
        return None, "invalid form"
    return body, ""


def _incoming_values(form):
    """Drop blank secrets (keep the stored one); null clears a key."""
    raw = form.get("values")
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise envfile.EnvError("values must be an object")
    incoming = {}
    for key, value in raw.items():
        spec = catalog.SETTINGS.get(key)
        if spec is None:
            raise envfile.EnvError(f"unknown setting {key}")
        if spec["secret"]:
            if value is None:
                incoming[key] = ""
            elif str(value) == "":
                continue
            else:
                incoming[key] = value
        else:
            incoming[key] = value
    return incoming


# --- Converter routes (convert_jobs.py): GET /api/convert/exporters, GET /api/convert/jobs,
# POST /api/convert, POST /api/convert/cancel. do_POST has already checked token and CSRF.
def _convert_ctx(state_dir, environ, platform):
    return {"state_dir": state_dir, "environ": environ,
            "docker": targets.detect(state_dir, environ, platform)["kind"] == "docker"}


def cloud_view(state_dir):
    """The AI services for the page: choices, sign-in and use so far, never a key or token."""
    out = cloud_config.public(cloud_config.load(state_dir))
    out["chatgpt"].update(chatgpt_auth.public(state_dir))
    for name in cloud_config.SERVICES:
        row = out[name]
        row["connected"] = bool(row["url"] and row["model"]) if name == "other" else \
            bool(row["key_set"] or row.get("signed_in"))
    out["claude"]["model"] = out["claude"]["model"] or cloud_vision.CLAUDE_DEFAULT
    out["chatgpt"]["model"] = out["chatgpt"]["model"] or cloud_vision.OPENAI_DEFAULT
    out["status"] = cloud_vision.status(state_dir)
    return out


def cloud_post(path, body, state_dir):
    """(HTTP status, reply) for the /api/cloud routes."""
    try:
        if path == "/api/cloud":
            cloud_config.update(state_dir, body)
        elif path == "/api/cloud/models":
            name = body.get("service")
            if name not in cloud_config.SERVICES:
                return 400, {"ok": False, "error": "unknown service"}
            return 200, {"ok": True, "models": cloud_vision.models(state_dir, name)}
        elif path == "/api/cloud/chatgpt/start":
            return 200, {"ok": True, "url": chatgpt_auth.start(
                state_dir, another=body.get("another") is True)}
        elif path == "/api/cloud/chatgpt/finish":
            chatgpt_auth.finish(state_dir, body.get("address"))
            # A plan has its own model list; the API's default may not be on it.
            found = cloud_vision.models(state_dir, "chatgpt")
            chosen = cloud_config.load(state_dir)["chatgpt"]["model"]
            if found and chosen not in {m["id"] for m in found}:
                cloud_config.update(state_dir, {"chatgpt": {"model": found[0]["id"]}})
        elif path == "/api/cloud/chatgpt/signout":
            confirmed = chatgpt_auth.sign_out(state_dir)
            return 200, {"ok": True, "confirmed": confirmed, "cloud": cloud_view(state_dir)}
        else:
            return 404, {"ok": False, "error": "not found"}
    except ValueError as e:
        return 400, {"ok": False, "error": str(e)}
    except (chatgpt_auth.AuthError, cloud_vision.CloudError) as e:
        return 409, {"ok": False, "error": str(e), "cloud": cloud_view(state_dir)}
    except OSError as e:
        return 500, {"ok": False, "error": f"cannot save: {e.strerror or e}"}
    return 200, {"ok": True, "cloud": cloud_view(state_dir)}


def convert_get(handler, path, state_dir, environ, platform):
    """True when path was a converter route (answered)."""
    if path == "/api/convert/exporters":
        _json(handler, 200, {"ok": True, "exporters": convert_jobs.exporters()})
        return True
    if path == "/api/convert/jobs":
        _json(handler, 200, {"ok": True, "jobs": convert_jobs.recent(
            n=10, **_convert_ctx(state_dir, environ, platform))})
        return True
    return False


def convert_post(handler, path, state_dir, environ, platform):
    """True when path was a converter route (answered)."""
    if path not in ("/api/convert", "/api/convert/cancel"):
        return False
    body, error = _read_body(handler)
    if error:
        _json(handler, 413 if "large" in error else 400, {"ok": False, "error": error})
        return True
    ctx = _convert_ctx(state_dir, environ, platform)
    try:
        if path == "/api/convert":
            job = convert_jobs.create(body.get("exporter"), body.get("ack") is True, **ctx)
        else:
            job = convert_jobs.cancel(body.get("id"), **ctx)
    except convert_jobs.JobError as e:
        _json(handler, e.status, {"ok": False, "error": str(e)})
        return True
    except OSError as e:
        log.warning("conversion job folder: %s", e)
        _json(handler, 500, {"ok": False, "error": f"cannot write the jobs folder: {e}"})
        return True
    _json(handler, 200, {"ok": True, "job": job})
    return True
# --- end Converter routes


def make_handler(state_dir, hostname, device_id, diykey_cfg, page, *, ui_token,
                 extra_hosts=(), environ=None, platform=None):
    if not ui_token:
        raise ValueError("ui_token is required")
    extra_hosts = tuple(h.strip().lower() for h in extra_hosts if h.strip())
    environ = os.environ if environ is None else environ

    class Handler(BaseHTTPRequestHandler):
        server_version = "diykey-webui/2"

        def log_message(self, fmt, *args):
            log.info("%s - %s", self.address_string(), fmt % args)

        def _host_ok(self):
            if _host_allowed(self.headers.get("Host"), extra_hosts):
                return True
            _json(self, 421, {"error": "unexpected Host header"})
            return False

        def _ui_token_ok(self):
            supplied = self.headers.get("X-UI-Token", "")
            return secrets.compare_digest(supplied.encode(), ui_token.encode())

        def _require_write_auth(self):
            if not self._check_token(self.headers.get("X-CSRF-Token", "")):
                _json(self, 403, {"error": "invalid CSRF token"})
                return False
            if not self._ui_token_ok():
                _json(self, 401, {"error": "access token required"})
                return False
            return True

        def _check_token(self, token):
            return _check_token(token)

        def do_GET(self):
            if not self._host_ok():
                return
            parsed = urlparse.urlsplit(self.path)
            if parsed.path.startswith("/api/models"):  # model library block below
                self._models_get(parsed)
                return
            if parsed.path == "/api/status":
                try:
                    body = build_status(state_dir, hostname, device_id, diykey_cfg,
                                        environ, platform)
                except Exception:  # noqa: BLE001 - one broken probe must not kill the page
                    log.exception("status build failed")
                    _json(self, 500, {"error": "status unavailable; see the service log"})
                    return
                _json(self, 200, body)
                return
            if parsed.path == "/api/activity":
                query = urlparse.parse_qs(parsed.query)
                words = lambda name: [w for w in (query.get(name) or [""])[0].split(",") if w]
                events = activity.find(state_dir, caps=words("caps"), kinds=words("kinds"),
                                       failed=(query.get("failed") or [""])[0] == "1",
                                       limit=(query.get("limit") or ["40"])[0])
                _json(self, 200, {"events": events})
                return
            if parsed.path == "/api/logs":
                if not self._ui_token_ok():
                    _json(self, 401, {"error": "access token required"})
                    return
                query = urlparse.parse_qs(parsed.query)
                name = (query.get("name") or ["core"])[0]
                if name not in targets.LOG_NAMES:
                    _json(self, 400, {"ok": False, "error": "unknown log"})
                    return
                try:
                    lines = int((query.get("lines") or ["120"])[0])
                except ValueError:
                    lines = 120
                values = _effective_values(targets.detect(
                    state_dir, environ, platform)["env_file"], environ)[0]
                out = targets.logs(state_dir, name, lines, environ, platform, values)
                _json(self, 200 if out["ok"] else 409, out)
                return
            if parsed.path in ("/", "/index.html"):
                token = _new_token()
                body = (page.replace("{{CSRF}}", token)
                            .replace("{{HOSTNAME}}", html.escape(hostname))).encode()
                _send(self, 200, body, "text/html; charset=utf-8")
                return
            if parsed.path.startswith("/fonts/"):
                _send_font(self, parsed.path[len("/fonts/"):])
                return
            if parsed.path == "/favicon.ico":
                _send(self, 204, b"", "image/x-icon")
                return
            if convert_get(self, parsed.path, state_dir, environ, platform):
                return
            _json(self, 404, {"error": "not found"})

        def do_POST(self):
            if not self._host_ok():
                return
            path = urlparse.urlsplit(self.path).path
            if path.startswith("/api/models/"):  # model library block below
                self._models_post(path)
                return
            if path == "/api/env/preview":
                # Writes nothing, so it needs only the page token: someone without the
                # access token can still copy the lines into a read-only diykey.env.
                if not self._check_token(self.headers.get("X-CSRF-Token", "")):
                    _json(self, 403, {"error": "invalid CSRF token"})
                    return
            elif not self._require_write_auth():
                return
            if path == "/api/unlock":
                # Auth above is the whole check: the page asks before it stores a token.
                _json(self, 200, {"ok": True})
                return
            if convert_post(self, path, state_dir, environ, platform):
                return
            body, error = _read_body(self)
            if error:
                _json(self, 413 if "large" in error else 400, {"error": error})
                return
            if path == "/api/env/preview":
                try:
                    incoming = _incoming_values(body)
                except envfile.EnvError as e:
                    _json(self, 400, {"error": str(e)})
                    return
                target = targets.detect(state_dir, environ, platform)
                values = _effective_values(target["env_file"], environ)[0]
                _json(self, 200, catalog.preview(values, incoming))
                return
            if path == "/api/config/clear":
                settings.clear(state_dir)
                _json(self, 200, {"ok": True, "summary": settings.summary(state_dir)})
                return
            if path == "/api/config":
                _, err = settings.save(
                    state_dir,
                    endpoint=body.get("endpoint", ""),
                    report_key=body.get("report_key", ""),
                    control_key=body.get("control_key", ""),
                    interval=body.get("interval", settings.DEFAULT_INTERVAL),
                    ca=body.get("ca", ""),
                    clear_control_key=bool(body.get("clear_control_key")),
                )
                if err:
                    _json(self, 400, {"error": err, "summary": settings.summary(state_dir)})
                    return
                _json(self, 200, {"ok": True, "summary": settings.summary(state_dir)})
                return
            if path == "/api/env":
                try:
                    incoming = _incoming_values(body)
                    target = targets.detect(state_dir, environ, platform)
                    if not target["env_writable"]:
                        _json(self, 409, {"error": target["note"]})
                        return
                    changed, backup = envfile.write(
                        target["env_file"], incoming, mark_cleared=target["kind"] == "docker")
                except envfile.EnvError as e:
                    _json(self, 400, {"error": str(e)})
                    return
                except OSError as e:
                    _json(self, 500, {"error": f"cannot write the settings file: {e}"})
                    return
                out = {"ok": True, "changed": changed, "backup": backup}
                if body.get("restart") and changed:
                    out["restart"] = targets.restart(state_dir, environ, platform)
                _json(self, 200, out)
                return
            if path == "/api/cloud" or path.startswith("/api/cloud/"):
                _json(self, *cloud_post(path, body, state_dir))
                return
            if path == "/api/cameras":
                try:
                    cameras.rename(state_dir, body.get("id"), body.get("name", ""))
                except ValueError as e:
                    _json(self, 400, {"ok": False, "error": str(e)})
                    return
                except OSError as e:
                    _json(self, 500, {"ok": False, "error": f"cannot save the name: {e}"})
                    return
                _json(self, 200, {"ok": True})
                return
            if path == "/api/restart":
                service = str(body.get("service") or "core")
                if service not in targets.RESTART_NAMES:
                    _json(self, 400, {"ok": False, "error": "unknown service"})
                    return
                values = _effective_values(targets.detect(
                    state_dir, environ, platform)["env_file"], environ)[0]
                out = targets.restart(state_dir, environ, platform, service=service,
                                      values=values)
                if "error" in out:
                    _json(self, 409, {"ok": False, "error": out["error"],
                                      "hint": out["hint"]})
                    return
                _json(self, 200, {"ok": True, "restart": out})
                return
            if path == "/api/test":
                kind = str(body.get("kind") or "").strip()
                value = str(body.get("value") or "").strip()
                if kind in ("vlm", "stt"):
                    _json(self, 200, targets.test_endpoint(value))
                elif kind == "path":
                    _json(self, 200, targets.test_path(value))
                elif kind == "database":
                    state, detail = targets.database_state(
                        _effective_values(targets.detect(
                            state_dir, environ, platform)["env_file"], environ)[0])
                    _json(self, 200, {"ok": state == "reachable",
                                      "detail": detail, "state": state})
                else:
                    _json(self, 400, {"error": "unknown test"})
                return
            if path == "/api/activity/clear":
                activity.clear(state_dir)
                _json(self, 200, {"ok": True})
                return
            _json(self, 404, {"error": "not found"})

        # ---- model library (models_lib.py, model_kinds.py) ----

        def _models_args(self):
            target = targets.detect(state_dir, environ, platform)
            return {"environ": environ, "runtime": read_runtime(state_dir),
                    "docker": target["kind"] == "docker"}, target["env_file"]

        def _models_get(self, parsed):
            args, env_file = self._models_args()
            if parsed.path == "/api/models":
                _json(self, 200, models_lib.listing(state_dir, env_file, **args))
            elif parsed.path == "/api/models/servers":
                _json(self, 200, models_lib.servers(models_lib.saved_values(env_file,
                                                                            environ)))
            else:
                _json(self, 404, {"ok": False, "error": "not found"})

        def _models_post(self, path):
            if path not in ("/api/models/upload", "/api/models/delete"):
                _json(self, 404, {"ok": False, "error": "not found"})
                return
            if not self._require_write_auth():
                self.close_connection = True
                return
            args, env_file = self._models_args()
            try:
                if path == "/api/models/upload":
                    query = urlparse.parse_qs(urlparse.urlsplit(self.path).query)
                    try:
                        length = int(self.headers.get("Content-Length") or 0)
                    except ValueError:
                        length = 0
                    # The body streams to disk; MAX_BODY applies to JSON routes only.
                    result = models_lib.upload(
                        self.rfile, length, (query.get("kind") or [""])[0],
                        (query.get("name") or [""])[0], state_dir,
                        environ=environ, docker=args["docker"])
                    _json(self, 200, result)
                    return
                body, error = _read_body(self)
                if error:
                    _json(self, 413 if "large" in error else 400, {"ok": False, "error": error})
                    return
                _json(self, 200, models_lib.delete(state_dir, env_file, body.get("id"),
                                                   pending=body.get("pending"), **args))
            except models_lib.ModelError as e:
                # An upload refused before its body was read leaves the body on the socket.
                self.close_connection = True
                _json(self, e.status, {"ok": False, "error": str(e)})
            except OSError as e:
                self.close_connection = True
                log.warning("model library: %s failed: %s", path, e)
                _json(self, 500, {"ok": False, "error": f"the library folder failed: {e}"})

        # ---- end of the model library block ----
    return Handler


def main():
    cfg = config.load_config_and_logging(sys.argv[1:])
    ap = argparse.ArgumentParser(description=__doc__)
    config.add_common_flags(ap)
    ap.add_argument("--state-dir", default=None)
    ap.add_argument("--hostname", default=cfg["hostname"])
    ap.add_argument("--device-id", default=cfg["device_id"])
    ap.add_argument("--env-file", default=os.environ.get("DIYKEY_ENV_FILE"))
    ap.add_argument("--bind", default=os.environ.get("DIYKEY_WEBUI_BIND", "127.0.0.1"))
    try:
        default_port = int(os.environ.get("DIYKEY_WEBUI_PORT", "8091"))
    except ValueError:
        log.error("DIYKEY_WEBUI_PORT must be an integer")
        return 2
    ap.add_argument("--port", type=int, default=default_port)
    args = ap.parse_args()

    if not _is_loopback(args.bind) and os.environ.get("DIYKEY_WEBUI_ALLOW_REMOTE") != "1":
        log.error("refusing non-loopback bind %s; set DIYKEY_WEBUI_ALLOW_REMOTE=1 "
                  "on a trusted network", args.bind)
        return 2

    state_dir = config.resolve_state_dir(args.state_dir)
    if args.env_file:
        os.environ["DIYKEY_ENV_FILE"] = args.env_file
    page_path = os.path.join(_HERE, "webui.html")
    with open(page_path, encoding="utf-8") as f:
        page = f.read()

    try:
        ui_token = load_ui_token(state_dir)
    except OSError as e:
        log.error("web UI cannot read or create its access token: %s", e)
        return 1
    if not os.environ.get("DIYKEY_WEBUI_TOKEN"):
        log.info("web UI: the access code for saving settings is in %s",
                 os.path.join(state_dir, TOKEN_FILE))
    extra_hosts = (os.environ.get("DIYKEY_WEBUI_HOSTS") or "").split(",")
    handler = make_handler(state_dir, args.hostname, args.device_id, cfg, page,
                           ui_token=ui_token, extra_hosts=extra_hosts)
    try:
        server = ThreadingHTTPServer((args.bind, args.port), handler)
    except OSError as e:
        log.error("web UI cannot bind %s:%d: %s", args.bind, args.port, e)
        return 1
    server.daemon_threads = True
    signal.signal(signal.SIGTERM, lambda *_: threading.Thread(
        target=server.shutdown, daemon=True).start())
    log.info("web UI on http://%s:%d", args.bind, args.port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
