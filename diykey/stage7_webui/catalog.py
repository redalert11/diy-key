# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 hutchx86
"""The settings the local web UI may read and write in diykey.env.

One place lists every editable key, its type and its limits. The UI renders this
catalog; the env writer validates against it, so a browser cannot invent a key or
write a value the target's env parser would read differently.

It also offers each module's devices as choices, from the hardware this process can
see, and previews what a change would do before it is saved.
"""
import ctypes.util
import functools
import glob
import importlib.util
import math
import os
import re
import sys

from core import config

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OFF_VALUES = {"0", "false", "no", "off"}
VLM_BACKENDS = ("off", "mlx", "transformers", "openai", "cloud")
STT_BACKENDS = ("off", "openai")
_SAFE_TEXT = re.compile(r"^[^\x00-\x1f\x7f#\"'\\]*$")
_TOKEN = re.compile(r"^[A-Za-z0-9_.:/@+=-]*$")
_CSV = re.compile(r"^[A-Za-z0-9_.:,-]*$")


def setting(key, label, kind, default="", help="", choices=None, minimum=None,
            maximum=None, secret=False, advanced=False, placeholder="", unit="", model=False,
            service=""):
    """`model` marks a setting that names a model file, folder or server model.
    `service` puts a key setting under that row of System › Services (empty: the key core)."""
    return {
        "key": key, "label": label, "kind": kind, "default": default, "help": help,
        "choices": list(choices or []), "min": minimum, "max": maximum,
        "secret": bool(secret or kind == "secret"), "advanced": advanced,
        "placeholder": placeholder, "unit": unit, "model": bool(model),
        "service": service,
    }


def module(id, name, what, code, runs="", needs="", enable=None, settings=(),
           build_note="", follows=None, flags=(), warmup=()):
    """`flags`: the getInfo flags the feature shows in Protect, the main one first.
    `warmup`: the names the key core gives this feature's start-up loads (runtime.json)."""
    return {
        "id": id, "name": name, "what": what, "code": code, "runs": runs, "needs": needs,
        "enable": enable or {"control": "none"}, "settings": list(settings),
        "build_note": build_note, "follows": follows, "flags": list(flags),
        "warmup": list(warmup),
    }


MODULES = [
    module(
        "tags", "Object tags",
        "Tags and a description on every event, from the detector and optionally RAM++.",
        "ram_tagger.py", "YOLOv9-s 320 ONNX", "Key core only",
        enable={"control": "switch", "key": "DIYKEY_RAM_MODEL", "kind": "path",
                "label": "Detector"},
        flags=["supportRecognizeAnything"], warmup=["detector", "RAM++"],
        build_note="RAM++ is a Docker build option (DIYKEY_WITH_RAM_PLUS=1). Elsewhere, "
                   "point DIYKEY_RAM_PLUS_MODEL at an export.",
        settings=[
            setting("DIYKEY_RAM_PLUS_MODEL", "RAM++ model", "path",
                    help="Optional second-stage tagger, ONNX.", model=True),
            setting("DIYKEY_RAM_TAGS", "Protect tag list", "path",
                    help="ram_tags.csv copied from your own console; without it RAM++ keeps "
                         "only a small built-in set.", model=True),
            setting("DIYKEY_RAM_PLUS_MAX", "Tags per image", "int", 16, minimum=1,
                    maximum=100),
            setting("DIYKEY_CLIP_TAG_BLEND", "Tag text blend", "float", 0.1,
                    minimum=0, maximum=1, unit="0 to 1",
                    help="Share of the object's tag text mixed into stored picture vectors."),
            setting("DIYKEY_CLIP_VETO", "Animal veto", "float", 0.9, minimum=0, maximum=1,
                    help="Drop claimed animal tags when CLIP is this sure it is something "
                         "else. 0 turns it off.", advanced=True),
        ]),
    module(
        "clip", "Find Anything",
        "Picture search and AI Trigger rules, from CLIP image and text vectors.",
        "clip_embed.py", "CLIP ViT-L/14, 768-d", "Key core and the nl-search socket",
        enable={"control": "switch", "key": "DIYKEY_CLIP", "kind": "flag"},
        flags=["supportImageSearch"], warmup=["CLIP", "CLIP labels"],
        build_note="CLIP is built into the Docker image (DIYKEY_WITH_CLIP=0 leaves it out). "
                   "Elsewhere open_clip downloads it on first use.",
        settings=[
            setting("DIYKEY_CLIP_MODEL", "Model", "path",
                    help="OpenVINO IR folder or an open_clip model name; empty uses the "
                         "built-in default.", model=True),
            setting("DIYKEY_CLIP_DEVICE", "Device", "text",
                    help="OpenVINO device, e.g. CPU or GPU.", placeholder="CPU"),
            setting("DIYKEY_CLIP_FP16", "FP16", "bool", False,
                    help="Half-precision weights on MPS/CUDA; needs a restart after the "
                         "first conversion.", advanced=True),
            setting("DIYKEY_NL_SEARCH", "nl-search socket", "bool", True,
                    help="The :7443 search socket. Off disables Find Anything."),
        ]),
    module(
        "reid", "Person re-ID",
        "Vectors so tap-to-find matches the same person across cameras.",
        "reid_model.py", "OSNet-AIN x1.0, 512-d", "Key core only",
        enable={"control": "switch", "key": "DIYKEY_REID_MODEL", "kind": "path",
                "label": "Model"},
        warmup=["re-ID"],
        settings=[
            setting("DIYKEY_REID_DEVICE", "Device", "text",
                    help="GPU, CPU-OV (OpenVINO) or empty for onnxruntime.",
                    placeholder="onnxruntime"),
        ]),
    module(
        "ssv", "Second Stage Verification",
        "Re-checks the camera's person, vehicle and animal detections. Protect 7.3 only: "
        "7.4 removed it and never asks.",
        "second_verifier.py", "The Object tags detector", "Object tags",
        enable={"control": "follow"},
        follows="tags",
        flags=["supportReverification", "supportPersonReId"], warmup=["detector"],
        settings=[
            setting("DIYKEY_VERIFY_OVERRIDE", "Change type at", "float", 0.8,
                    minimum=0, maximum=1, unit="score",
                    help="Score at which another type replaces the camera's."),
            setting("DIYKEY_PERSON_REID", "Offer Person", "bool", True,
                    help="Offer the Person class in Second Stage Verification. It needs no "
                         "re-ID model."),
        ]),
    module(
        "face", "Faces",
        "Finds faces and groups them on the Faces page.",
        "face_recog.py", "YuNet + SFace", "Key core only",
        enable={"control": "switch", "key": "DIYKEY_FACE", "kind": "flag"},
        flags=["supportFaceRecognition"], warmup=["face"],
        settings=[
            setting("DIYKEY_FACE_MODELS", "Model folder", "path",
                    help="Folder with the YuNet detector and SFace embedder.", model=True),
            setting("DIYKEY_FACE_MIN_PX", "Smallest face", "int", 40, minimum=0,
                    maximum=512, unit="px"),
            setting("DIYKEY_FACE_THRESH", "Detector floor", "float", 0.8, minimum=0,
                    maximum=1),
            setting("DIYKEY_FACE_MAX_ALIGN_RMS", "Alignment limit", "float", 12,
                    minimum=0, unit="px",
                    help="Lower keeps only frontal faces. 0 turns the gate off."),
            setting("DIYKEY_FACE_MIN_SHARPNESS", "Sharpness floor", "float", 20,
                    minimum=0, advanced=True),
            setting("DIYKEY_FACE_MAX_LANDMARK_ERR", "Landmark error", "float", 20,
                    minimum=0, unit="px", advanced=True),
        ]),
    module(
        "enhance", "Face Enhance",
        "Sharpens a face when someone presses Enhance on the Faces page.",
        "face_enhance.py", "GFPGAN v1.3", "Key core only",
        enable={"control": "switch", "key": "DIYKEY_FACE_ENHANCE", "kind": "flag"},
        flags=["supportFaceEnhancement"], warmup=["face enhance"],
        build_note="GFPGAN is a Docker build option (DIYKEY_WITH_FACE_ENHANCE=1). Elsewhere, "
                   "set a model path.",
        settings=[
            setting("DIYKEY_FACE_ENHANCE_MODEL", "Model", "path",
                    help="GFPGAN ONNX, 512x512 input.", model=True),
            setting("DIYKEY_FACE_ENHANCE_SCALE", "Output size", "select", "2",
                    choices=["1", "2", "3", "4"], unit="x",
                    help="How much larger the enhanced face comes back. At most 1024 px a "
                         "side."),
            setting("DIYKEY_FACE_ENHANCE_PROVIDER", "Provider", "text",
                    help="coreml, mlprogram or cpu on macOS; empty picks the default.",
                    advanced=True),
        ]),
    module(
        "lpr", "Licence plates",
        "Plate number, colour and vehicle type on vehicle cards.",
        "lpr.py", "fast-alpr: plate detector + OCR", "Key core only",
        enable={"control": "switch", "key": "DIYKEY_LPR", "kind": "flag"},
        flags=["supportLicensePlateRecognition"], warmup=["LPR"],
        settings=[
            setting("DIYKEY_LPR_THRESH", "Detector floor", "float", 0.5, minimum=0,
                    maximum=1),
            setting("DIYKEY_LPR_MIN_PX", "Smallest plate", "int", 60, minimum=0,
                    unit="px"),
            setting("DIYKEY_LPR_OCR_MIN", "OCR confidence floor", "float", 0.4,
                    minimum=0, maximum=1, unit="score"),
            setting("DIYKEY_LPR_OCR_MODEL", "OCR model", "text",
                    help="A fast-plate-ocr model name or a local folder.", model=True),
            setting("DIYKEY_LPR_DETECTOR_MODEL", "Detector model", "text",
                    advanced=True, model=True),
        ]),
    module(
        "package", "Package detection",
        "Parcels left at the door, on the cameras you list.",
        "package_detect.py", "OWLv2 B/16", "Key core only",
        enable={"control": "switch", "key": "DIYKEY_PACKAGE_MODEL", "kind": "path",
                "label": "Model"},
        warmup=["package"],
        build_note="OWLv2 is a Docker build option (DIYKEY_WITH_PACKAGE=1). Elsewhere, set "
                   "a model path.",
        settings=[
            setting("DIYKEY_PACKAGE_CAMERAS", "Cameras", "csv",
                    help="Protect camera ids. Empty checks no camera."),
            setting("DIYKEY_PACKAGE_MIN", "Detector floor", "float", 0.25, minimum=0,
                    maximum=1),
            setting("DIYKEY_PACKAGE_FRAMES", "Frames per event", "int", 2, minimum=1,
                    maximum=20),
            setting("DIYKEY_PACKAGE_DEVICE", "Device", "text",
                    help="CPU-OV or GPU for OpenVINO; empty uses onnxruntime."),
        ]),
    module(
        "e5", "Session search",
        "Text vectors for Deep Analysis search.",
        "e5_embed.py", "multilingual-e5-small, 384-d", "Key core and PostgreSQL",
        enable={"control": "switch", "key": "DIYKEY_E5_MODEL", "kind": "path",
                "label": "Model"},
        warmup=["e5"],
        build_note="Docker: compose.session-search.yaml sets this. PostgreSQL needs the "
                   "search extensions from the same file.",
        settings=[
            setting("DIYKEY_E5_DEVICE", "Device", "text",
                    help="ONNX Runtime or OpenVINO device; empty picks the default."),
            setting("DIYKEY_DESC_EMBED", "Embed descriptions", "bool", True,
                    help="Store an e5 vector for each description."),
        ]),
    module(
        "rerank", "Reranker",
        "Puts the best Deep Analysis results first; answers PostgreSQL's rerank() call.",
        "rerank_server.py", "ms-marco-MiniLM-L6-v2", "Key core and PostgreSQL",
        enable={"control": "switch", "key": "DIYKEY_RERANK_MODEL", "kind": "path",
                "label": "Model"},
        warmup=["rerank"],
        build_note="Docker: compose.session-search.yaml sets this.",
        settings=[
            setting("DIYKEY_RERANK_DEVICE", "Device", "text",
                    help="Empty uses onnxruntime on the CPU."),
        ]),
    module(
        "vlm", "AI Summary & describe",
        "Event summaries, and Deep Understanding descriptions when Protect has deep mode on.",
        "vlm_describe.py", "MLX, transformers or an OpenAI-compatible server",
        "A model backend",
        enable={"control": "select", "key": "DIYKEY_VLM", "kind": "backend",
                "choices": list(VLM_BACKENDS)},
        flags=["supportAiSummary", "supportDeepMode"], warmup=["VLM"],
        settings=[
            setting("DIYKEY_VLM_MODEL", "Model", "text",
                    help="An MLX repo, a local model folder, or the server's model name.",
                    model=True),
            setting("DIYKEY_VLM_URL", "Chat completions URL", "url",
                    help="Full URL, e.g. http://127.0.0.1:8000/v3/chat/completions."),
            setting("DIYKEY_VLM_API_KEY", "API key", "secret",
                    help="Sent as a bearer token when set."),
            setting("DIYKEY_DEEP_MODE", "Deep Understanding", "bool", False,
                    help="Advertise deep mode. While Protect's Deep Understanding is on it "
                         "stops asking this key for tags."),
            setting("DIYKEY_DESCRIBE_ATTRS", "Describe attributes", "bool", False,
                    help="Answer Protect's own describe prompts with the summary model."),
            setting("DIYKEY_VLM_VEHICLE_DETAIL", "Vehicle brand, model, year", "bool", False,
                    help="Off by default: small models guess these wrong."),
            setting("DIYKEY_VLM_TIMEOUT", "Summary timeout", "int", 14, minimum=1,
                    maximum=600, unit="s"),
            setting("DIYKEY_VLM_ATTR_TIMEOUT", "Attribute timeout", "int", 20, minimum=1,
                    maximum=600, unit="s"),
            setting("DIYKEY_DESCRIBE_DEADLINE_S", "Give up after", "int", 170, minimum=10,
                    maximum=1800, unit="s",
                    help="Seconds from Protect's request; keep it under 180."),
            setting("DIYKEY_VLM_QUEUE", "Own summary queue", "bool", True, advanced=True),
            setting("DIYKEY_VLM_EVENT_CONTEXT", "Whole-frame summaries", "bool", True,
                    advanced=True),
        ]),
    module(
        "stt", "Speech to text",
        "Captions for the cameras you allow, from an OpenAI-compatible Whisper server.",
        "speech_to_text.py", "Whisper via an OpenAI-compatible server", "A speech server",
        enable={"control": "select", "key": "DIYKEY_STT", "kind": "backend",
                "choices": list(STT_BACKENDS)},
        flags=["supportTts"], warmup=["STT"],
        build_note="Docker: compose.stt.yaml runs the server. Otherwise point the URL at "
                   "your own Whisper endpoint.",
        settings=[
            setting("DIYKEY_STT_URL", "Transcription URL", "url",
                    help="Full URL, e.g. http://127.0.0.1:8001/v3/audio/transcriptions."),
            setting("DIYKEY_STT_MODEL", "Model name", "text", model=True),
            setting("DIYKEY_STT_API_KEY", "API key", "secret",
                    help="Sent as a bearer token when set."),
            setting("DIYKEY_STT_LANGUAGE", "Language", "text",
                    help="ISO-639-1 code; empty lets the model detect it."),
            setting("DIYKEY_STT_CAMERAS", "Cameras", "csv",
                    help="Protect camera ids. Empty transcribes every camera Protect sends."),
        ]),
]

SYSTEM = [
    setting("DIYKEY_IDLE_UNLOAD_MIN", "Unload idle models after", "int", 60, minimum=0,
            unit="min", help="Frees Face Enhance and the summary model after they sit "
                             "unused. Empty keeps them loaded."),
    setting("DIYKEY_TASK_WORKERS", "Task workers", "int", 1, minimum=1, maximum=32,
            help="Events the key works on at the same time."),
    setting("DIYKEY_TASK_QUEUE_MAX", "Queue limit", "int", 200, minimum=1, maximum=100000),
    setting("DIYKEY_TASK_DROP_AGE_S", "Drop a task after", "int", 900, minimum=1,
            unit="s", advanced=True),
    setting("DIYKEY_PREFETCH_WORKERS", "Clips fetched ahead", "int", 2, minimum=0,
            maximum=32, help="Clips downloaded while the key works on earlier events.",
            advanced=True),
    setting("DIYKEY_TORCH_THREADS", "Processor threads", "int", 8, minimum=1, maximum=256,
            help="CPU threads each model may use.", advanced=True),
    setting("DIYKEY_PSQL_BUDGET_GB", "Search database budget", "int", 0, minimum=0,
            unit="GB", help="Used space that counts as full. 0 turns the budget off.",
            advanced=True, service="database"),
]

MODULE_BY_ID = {m["id"]: m for m in MODULES}
SETTINGS = {}
for _module in MODULES:
    for _setting in _module["settings"]:
        SETTINGS[_setting["key"]] = _setting
for _setting in SYSTEM:
    SETTINGS[_setting["key"]] = _setting
# The enable controls are written by the same form, so they must validate too.
for _module in MODULES:
    _enable = _module["enable"]
    _key = _enable.get("key")
    if not _key or _key in SETTINGS:
        continue
    if _enable.get("kind") == "flag":
        SETTINGS[_key] = setting(_key, _module["name"], "bool", True)
    elif _enable.get("kind") == "path":
        SETTINGS[_key] = setting(_key, _enable.get("label") or _module["name"], "path", "",
                                 model=True)
    elif _enable.get("kind") == "backend":
        SETTINGS[_key] = setting(_key, _module["name"], "select", "off",
                                 choices=_enable.get("choices") or [])

_OPENVINO_DEVICES = [
    # OpenVINO where it is installed: several times faster than onnxruntime on the same CPU.
    {"id": "cpu", "label": "CPU", "detail": "the CPU", "value": "", "openvino": "CPU-OV"},
    {"id": "gpu", "label": "GPU", "detail": "Intel GPU through OpenVINO", "value": "GPU",
     "needs": "igpu"},
    {"id": "npu", "label": "NPU", "detail": "Intel NPU through OpenVINO", "value": "NPU",
     "needs": "npu"},
]
_TEXT_DEVICES = [d for d in _OPENVINO_DEVICES if d["id"] != "npu"]
_TEXT_MISSING = {"npu": "The NPU can't take text of varying length"}

# Where each module's models run, offered as choices. "accel" sets two keys together:
# ov_session.py reads DIYKEY_OPENVINO_DEVICE only while DIYKEY_ACCEL=openvino.
DEVICES = {
    "tags": {"kind": "accel", "keys": ["DIYKEY_ACCEL", "DIYKEY_OPENVINO_DEVICE"], "choices": [
        {"id": "cpu", "label": "CPU", "detail": "the CPU; Core ML on a Mac",
         "env": {"DIYKEY_ACCEL": "", "DIYKEY_OPENVINO_DEVICE": ""},
         "openvino": {"DIYKEY_ACCEL": "openvino", "DIYKEY_OPENVINO_DEVICE": "CPU"}},
        {"id": "gpu", "label": "GPU", "detail": "Intel GPU through OpenVINO",
         "env": {"DIYKEY_ACCEL": "openvino", "DIYKEY_OPENVINO_DEVICE": "GPU"},
         "needs": "igpu"},
        {"id": "npu", "label": "NPU", "detail": "Intel NPU through OpenVINO",
         "env": {"DIYKEY_ACCEL": "openvino", "DIYKEY_OPENVINO_DEVICE": "NPU"},
         "needs": "npu"}]},
    "clip": {"kind": "key", "key": "DIYKEY_CLIP_DEVICE",
             "note": "Applies to an OpenVINO model folder; open_clip picks MPS or CUDA itself.",
             # Its f16 image vectors drift to 0.96 cosine from the stored f32 ones.
             "missing": {"npu": "The NPU changes the picture vectors too much for search"},
             "choices": [
                 {"id": "cpu", "label": "CPU", "detail": "the CPU", "value": ""},
                 {"id": "gpu", "label": "GPU", "detail": "Intel GPU through OpenVINO",
                  "value": "GPU", "needs": "igpu"}]},
    "reid": {"kind": "key", "key": "DIYKEY_REID_DEVICE", "choices": _OPENVINO_DEVICES},
    "package": {"kind": "key", "key": "DIYKEY_PACKAGE_DEVICE", "choices": _OPENVINO_DEVICES},
    "e5": {"kind": "key", "key": "DIYKEY_E5_DEVICE", "choices": _TEXT_DEVICES,
           "missing": _TEXT_MISSING},
    "rerank": {"kind": "key", "key": "DIYKEY_RERANK_DEVICE", "choices": _TEXT_DEVICES,
               "missing": _TEXT_MISSING},
    "enhance": {"kind": "key", "key": "DIYKEY_FACE_ENHANCE_PROVIDER", "choices": [
        {"id": "coreml", "label": "Core ML", "detail": "Apple GPU and Neural Engine, else "
                                                       "the CPU", "value": "", "needs": "apple"},
        {"id": "mlprogram", "label": "ANE · MLProgram",
         "detail": "Core ML MLProgram: far less memory on Apple silicon",
         "value": "mlprogram", "needs": "apple"},
        {"id": "cpu", "label": "CPU", "detail": "onnxruntime on the CPU", "value": "cpu"}]},
}
for _device in DEVICES.values():
    _device.setdefault("keys", [_device.get("key")])
# The tags device keys belong to no settings list, but the env writer must accept them.
SETTINGS.setdefault("DIYKEY_ACCEL", setting("DIYKEY_ACCEL", "Accelerator", "select",
                                            choices=["openvino"]))
SETTINGS.setdefault("DIYKEY_OPENVINO_DEVICE",
                    setting("DIYKEY_OPENVINO_DEVICE", "OpenVINO device", "text"))

GROUPS = {
    "modules": [m["id"] for m in MODULES],
    "system": [s["key"] for s in SYSTEM],
}


def _feature_of():
    owners = {}
    for module in MODULES:
        if module["enable"].get("key"):
            owners[module["enable"]["key"]] = module["id"]
        for spec in module["settings"]:
            owners[spec["key"]] = module["id"]
    for module_id, device in DEVICES.items():
        for key in device["keys"]:
            owners.setdefault(key, module_id)
    for spec in SYSTEM:
        owners[spec["key"]] = "system"
    return owners


# The feature (module id, or "system") each key belongs to.
FEATURE_OF = _feature_of()


def pending_rows(keys):
    """[{key, feature, label}] for keys whose saved value the running core doesn't have."""
    return [{"key": key, "feature": FEATURE_OF.get(key, ""),
             "label": SETTINGS[key]["label"] if key in SETTINGS else key} for key in keys]


def model_slots(module, values):
    """The settings of a feature that name a model. `kind` is the model kind its picker
    lists; the model library fills it in."""
    specs = []
    if module["enable"].get("kind") == "path":
        specs.append(SETTINGS[module["enable"]["key"]])
    specs += [spec for spec in module["settings"] if spec["model"]]
    return [{"key": spec["key"], "kind": "", "label": spec["label"],
             "value": str(values.get(spec["key"]) or "")} for spec in specs]


def first_line(text, limit=200):
    """The first line of an error. The core stores repr(exception), where a newline in the
    message is the two characters backslash and n."""
    text = str(text or "").replace("\\n", "\n").strip()
    return text.splitlines()[0].strip()[:limit] if text else ""


def fail_reason(module, warmup):
    """First line of the first failed start-up load of this feature, or ""."""
    if not isinstance(warmup, dict):
        return ""
    for name in module["warmup"]:
        entry = warmup.get(name)
        if isinstance(entry, dict) and entry.get("state") == "failed":
            return first_line(entry.get("error")) or f"{name} failed to load"
    return ""


def flag_value(flags, name):
    """A getInfo flag as sent: {"enabled": bool} or a plain bool. None when absent."""
    if not isinstance(flags, dict):
        return None
    value = flags.get(name)
    if isinstance(value, dict):
        value = value.get("enabled")
    return value if isinstance(value, bool) else None


def is_off(value):
    return str(value or "").strip().lower() in OFF_VALUES


def path_set(value):
    """A model path counts only when it is not blank or an off value: the loaders treat
    0/off as off (core.config.model_path), so the console must not show it as on."""
    return bool(str(value or "").strip()) and not is_off(value)


def as_bool(value, default=False):
    if value is None or str(value).strip() == "":
        return default
    return not is_off(value)


def _enable(module, values, on_by_id):
    control = module["enable"]
    kind = control.get("kind")
    key = control.get("key")
    if control["control"] == "follow":
        return bool(on_by_id.get(module.get("follows"), False))
    if control["control"] == "none":
        return True
    value = values.get(key)
    if kind == "flag":
        # Flags are on unless explicitly off, matching ucp4_client._enabled.
        return not is_off(value)
    if kind == "path":
        return path_set(value)
    if kind == "backend":
        choices = control.get("choices") or []
        return str(value or "").strip() in choices and not is_off(value)
    return bool(value)


# face_recog's default model folder and its two files (YUNET_FILE, SFACE_FILE); importing
# face_recog would pull numpy into the web UI.
FACE_DIR_DEFAULT = os.path.join(_ROOT, "models")
FACE_FILES = ("face_detection_yunet_2023mar.onnx", "face_recognition_sface_2021dec.onnx")


def _local_path(value):
    """True for a value that names a local path rather than a model or repo name, which the
    loader fetches itself (an MLX repo is "owner/name", so a slash alone is not enough)."""
    return value.startswith(("/", "~", "./", "../")) or value.lower().endswith(".onnx")


def _model_at(values, key, exists, expand=False):
    """(ready, detail) for a setting that must name an existing file or folder. `expand`
    only where the loader itself expands ~, or a path it cannot open would look ready."""
    raw = str(values.get(key) or "").strip()
    if not raw:
        return False, f"{key} is not set"
    if is_off(raw):
        return False, f"{key} is off"
    path = os.path.expanduser(raw) if expand else raw
    if not exists(path):
        return False, f"not found: {path}"
    return True, ""


def _ready(module, values, exists):
    """(ready, detail): whether the model the feature loads is there. Path checks only; a
    file that exists can still fail to load in the core."""
    mid = module["id"]
    if mid in ("tags", "ssv"):
        return _model_at(values, "DIYKEY_RAM_MODEL", exists)
    if mid in ("reid", "package", "e5", "rerank"):
        return _model_at(values, module["enable"]["key"], exists, expand=True)
    if mid == "enhance":
        return _model_at(values, "DIYKEY_FACE_ENHANCE_MODEL", exists)
    if mid == "face":
        raw = str(values.get("DIYKEY_FACE_MODELS") or "").strip()
        if is_off(raw) and raw:
            return False, "DIYKEY_FACE_MODELS is off"
        folder = raw or FACE_DIR_DEFAULT
        missing = [name for name in FACE_FILES if not exists(os.path.join(folder, name))]
        if missing:
            return False, f"not found in {folder}: {', '.join(missing)}"
        return True, ""
    if mid == "lpr":
        raw = str(values.get("DIYKEY_LPR_OCR_MODEL") or "").strip()
        if raw and _local_path(raw):
            return _model_at(values, "DIYKEY_LPR_OCR_MODEL", exists, expand=True)
        return True, ""
    if mid == "vlm":
        backend = str(values.get("DIYKEY_VLM") or "").strip()
        if backend == "openai":
            if str(values.get("DIYKEY_VLM_URL") or "").strip():
                return True, ""
            return False, "DIYKEY_VLM_URL is not set"
        if backend in ("mlx", "transformers"):
            raw = str(values.get("DIYKEY_VLM_MODEL") or "").strip()
            if raw and _local_path(raw):
                return _model_at(values, "DIYKEY_VLM_MODEL", exists)
            return (True, "") if raw else (False, "DIYKEY_VLM_MODEL is not set")
        if backend == "cloud":
            return True, ""
        return False, "DIYKEY_VLM is off"
    if mid == "stt":
        if str(values.get("DIYKEY_STT_URL") or "").strip():
            return True, ""
        return False, "DIYKEY_STT_URL is not set"
    # CLIP falls back to open_clip when its OpenVINO folder is missing.
    return True, ""


def _device_nodes(pattern, sysfs_class, vendor):
    """Device nodes matching pattern whose PCI vendor is `vendor`. A node whose vendor
    can't be read (no /sys in a container) counts: OpenVINO checks again when it loads."""
    found = []
    for node in sorted(glob.glob(pattern)):
        path = os.path.join("/sys/class", sysfs_class, os.path.basename(node), "device",
                            "vendor")
        try:
            with open(path) as f:
                seen = f.read().strip().lower()
        except OSError:
            seen = ""
        if seen in ("", vendor):
            found.append(node)
    return found


@functools.lru_cache(maxsize=1)
def hardware():
    """The devices the device choices depend on, as this process sees them. The web UI
    runs beside the key core (run_all.py), so it sees the same devices and packages."""
    openvino = importlib.util.find_spec("openvino") is not None
    apple = sys.platform == "darwin"
    intel = "0x8086"
    gpu_nodes = _device_nodes("/dev/dri/renderD*", "drm", intel)
    npu_nodes = _device_nodes("/dev/accel/accel*", "accel", intel)
    if gpu_nodes and openvino:
        igpu = {"found": True, "detail": "Intel GPU through OpenVINO"}
    elif gpu_nodes:
        igpu = {"found": False, "detail": "an Intel GPU is here, but OpenVINO isn't "
                                          "installed"}
    elif apple:
        igpu = {"found": False, "detail": "OpenVINO's GPU is an Intel GPU; Core ML and "
                                          "PyTorch use the Apple GPU themselves"}
    else:
        igpu = {"found": False, "detail": "no Intel GPU found (/dev/dri)"}
    if npu_nodes and openvino and ctypes.util.find_library("ze_intel_npu"):
        npu = {"found": True, "detail": "Intel NPU through OpenVINO"}
    elif npu_nodes and openvino:
        npu = {"found": False, "detail": "an NPU is here, but Intel's NPU driver "
                                         "(libze_intel_npu) isn't installed"}
    elif npu_nodes:
        npu = {"found": False, "detail": "an NPU is here, but OpenVINO isn't installed"}
    elif apple:
        npu = {"found": False, "detail": "the Neural Engine is reached through Core ML only"}
    else:
        npu = {"found": False, "detail": "no Intel NPU found (/dev/accel)"}
    return {
        "cpu": {"found": True, "detail": f"{os.cpu_count() or '?'} cores"},
        "igpu": igpu,
        "npu": npu,
        "apple": {"found": apple,
                  "detail": "Core ML: Apple GPU and Neural Engine" if apple else "not a Mac"},
        "openvino": openvino,
    }


def _available(needs, hw):
    """(usable, why not) for a choice's requirement."""
    if not needs:
        return True, ""
    if needs in ("igpu", "npu"):
        return bool(hw[needs]["found"]), "" if hw[needs]["found"] else hw[needs]["detail"]
    if needs == "apple":
        return bool(hw["apple"]["found"]), "" if hw["apple"]["found"] else \
            "Core ML runs on a Mac only"
    if needs == "openvino":
        return bool(hw["openvino"]), "" if hw["openvino"] else "OpenVINO isn't installed here"
    return False, needs


def _choice_env(device, choice, openvino=False):
    """{key: value} that selects `choice`; "" clears the key."""
    faster = choice.get("openvino") if openvino else None
    if device["kind"] == "key":
        return {device["key"]: faster or choice["value"]}
    return dict(faster or choice["env"])


def _current_choice(device, values):
    """The choice id the settings select now, or "" for a value no choice describes."""
    if device["kind"] == "accel":
        if str(values.get("DIYKEY_ACCEL") or "").strip().lower() != "openvino":
            return "cpu"
        ov = str(values.get("DIYKEY_OPENVINO_DEVICE") or "").strip().upper()
        # ov_session.py defaults DIYKEY_OPENVINO_DEVICE to GPU.
        return {"": "gpu", "GPU": "gpu", "CPU": "cpu", "NPU": "npu"}.get(ov, "")
    value = str(values.get(device["key"]) or "").strip()
    for choice in device["choices"]:
        if value.upper() in (choice["value"].upper(), choice.get("openvino")):
            return choice["id"]
    # Aliases the loaders accept: CPU is onnxruntime (or OpenVINO's CPU for CLIP, its
    # default), and coreml is face_enhance's default.
    if value.upper() == "CPU":
        return "cpu"
    if device["key"] == "DIYKEY_FACE_ENHANCE_PROVIDER" and value.lower() == "coreml":
        return "coreml"
    return ""


def _effective_choice(device, values, hw):
    """_current_choice, except that Core ML off a Mac is the CPU: face_enhance keeps only
    the providers onnxruntime has."""
    choice = _current_choice(device, values)
    if device["keys"] == ["DIYKEY_FACE_ENHANCE_PROVIDER"] and \
            choice in ("coreml", "mlprogram") and not hw["apple"]["found"]:
        return "cpu"
    return choice


def describe_device(module_id, values, hw=None):
    """A module's device picker: the choices, which this host can run, and the current one.
    None for a module whose device is not a setting."""
    device = DEVICES.get(module_id)
    if device is None:
        return None
    hw = hardware() if hw is None else hw
    choices = []
    for choice in device["choices"]:
        ok, why = _available(choice.get("needs"), hw)
        choices.append({"id": choice["id"], "label": choice["label"],
                        "detail": choice["detail"],
                        "env": _choice_env(device, choice, hw["openvino"]),
                        "available": ok, "why": why})
    return {
        "keys": list(device["keys"]),
        "current": _effective_choice(device, values, hw),
        "values": {k: str(values.get(k) or "") for k in device["keys"]},
        "choices": choices,
        "note": device.get("note", ""),
        "missing": dict(device.get("missing") or {}),
    }


_EXCEPTION = re.compile(r"^[A-Za-z_.]+\((['\"])(.*)\1,?\)$")


def plain_reason(reason):
    """A warm-up error without Python's wrapping."""
    match = _EXCEPTION.match(reason or "")
    return (match.group(2) if match else reason or "").strip().rstrip(".")


def problem(row, warmup=None, items=(), servers=None):
    """What stops a feature from working as set, in the user's words, with the settings that fix
    it: {"text", "fix": {"label", "values"} or None}. None when all is well. `row` is a
    describe_modules row, `items` and `servers` the model library's."""
    if not row["on"] or row.get("follows"):
        return None
    name, device = row["name"], row.get("device") or {}
    chosen = device.get("current")
    cpu = next((c for c in device.get("choices") or [] if c["id"] == "cpu" and c["available"]),
               None)
    to_cpu = {"label": "Run it on the CPU", "values": cpu["env"]} if cpu and \
        chosen in ("gpu", "npu") else None
    if not row["ready"] and row["ready_detail"].startswith("not found"):
        slot = next((s for s in row["model_slots"] if s.get("kind")), None)
        spare = [i for i in items if slot and i.get("kind") == slot["kind"]
                 and i.get("location") != "server" and i.get("entry")
                 and not i.get("check_error")]
        spare.sort(key=lambda i: (not i.get("recommended"), i["location"] != "built-in"))
        fix = {"label": f"Use {spare[0]['name']}",
               "values": {slot["key"]: spare[0]["entry"]}} if spare else None
        return {"text": f"{name} isn't working: its model file is missing.", "fix": fix}
    if row["fail_reason"]:
        reason = plain_reason(row["fail_reason"])
        if "memory" in reason.lower() and to_cpu:
            reason = f"the {chosen.upper()} ran out of memory"
        return {"text": f"{name} isn't working: {reason}.", "fix": to_cpu}
    server = (servers or {}).get(row["id"]) or {}
    if server.get("url") and server.get("error"):
        return {"text": f"{name} isn't working: its server doesn't answer ({server['error']}).",
                "fix": None}
    if to_cpu:
        for load in row.get("warmup") or []:
            where = str(((warmup or {}).get(load) or {}).get("where") or "")
            if where and chosen.upper() not in where.upper():
                # It still works, so this is a note, not a fix: "runs_on" is where it really runs.
                return {"text": f"The {chosen.upper()} couldn't run {name}, so it's on the CPU.",
                        "fix": {"label": "Keep it on the CPU", "values": cpu["env"]},
                        "level": "warn", "runs_on": "cpu"}
    return None


# The Protect feature behind each getInfo flag, for the preview's sentences.
FLAG_LABELS = {
    "supportRecognizeAnything": "object tags",
    "supportRetroactiveProcessing": "retroactive processing",
    "supportReverification": "fast Second Stage Verification",
    "supportPersonReId": "Person in Second Stage Verification",
    "supportImageSearch": "Find Anything",
    "supportFaceRecognition": "face recognition",
    "supportFaceEnhancement": "Face Enhance",
    "supportLicensePlateRecognition": "licence plate recognition",
    "supportAiSummary": "AI Summary",
    "supportTts": "speech to text",
    "supportDeepMode": "Deep Understanding",
}


def advertised(values, exact=False):
    """The getInfo flags these settings make the key send, by ucp4_client._feature_flags'
    rules. By default an empty value counts as unset: the catalog's values can't tell them
    apart. With `exact`, `values` is the key's real environment, read as the core reads it:
    a key that is present but blank is off, and an absent DIYKEY_VLM still offers AI Summary.
    """
    def on(key):
        if exact:
            return not config.switched_off(values.get(key))
        return not is_off(values.get(key))

    def text(key):
        return str(values.get(key) or "").strip()

    vlm_value = text("DIYKEY_VLM").lower()
    vlm = vlm_value in ("mlx", "transformers", "openai", "cloud")
    ram = on("DIYKEY_RAM_MODEL")
    if exact:
        summary = "DIYKEY_VLM" not in values or vlm
        deep = text("DIYKEY_DEEP_MODE").lower() in ("1", "true", "yes", "on")
    else:
        summary = vlm_value == "" or vlm
        deep = as_bool(values.get("DIYKEY_DEEP_MODE"), False)
    return {
        "supportRecognizeAnything": ram,
        "supportRetroactiveProcessing": ram,
        "supportReverification": ram,
        "supportPersonReId": on("DIYKEY_PERSON_REID"),
        "supportImageSearch": on("DIYKEY_CLIP"),
        "supportFaceRecognition": on("DIYKEY_FACE"),
        "supportFaceEnhancement": on("DIYKEY_FACE_ENHANCE"),
        "supportLicensePlateRecognition": on("DIYKEY_LPR"),
        "supportAiSummary": summary,
        "supportTts": text("DIYKEY_STT").lower() == "openai" and
        text("DIYKEY_STT_URL").lower().startswith(("http://", "https://")),
        "supportDeepMode": vlm and deep,
    }


def _module_states(values):
    on_by_id = {}
    for module in MODULES:
        on_by_id[module["id"]] = _enable(module, values, on_by_id)
    return on_by_id


def preview(values, edits, hw=None):
    """What saving `edits` over the current `values` would do, before it is saved.

    Returns {"lines": [{"key", "value", "secret"}], "effects": [str], "errors": [str]}:
    one line per key the save would change (value None removes the line, as envfile.write
    does), and what follows from it in plain words.
    """
    hw = hardware() if hw is None else hw
    after = dict(values)
    lines, errors = [], []
    for key, raw in (edits or {}).items():
        clean, error = validate(key, raw)
        if error:
            errors.append(error)
            continue
        current, bad = validate(key, values.get(key))
        # A secret is never compared with the stored one: that would tell a caller
        # without the access token whether a guess is right.
        if not SETTINGS[key]["secret"] and \
                clean == (str(values.get(key) or "").strip() if bad else current):
            continue
        after[key] = clean
        lines.append({"key": key, "value": clean if clean != "" else None,
                      "secret": bool(SETTINGS[key]["secret"])})
    lines.sort(key=lambda line: line["key"])
    effects = []
    if not lines:
        return {"lines": lines, "effects": effects, "errors": errors}
    effects.append("Nothing changes until the key restarts: it reads diykey.env when it "
                   "starts.")
    changed = {line["key"] for line in lines}
    flags_before, flags_after = advertised(values), advertised(after)
    before_on, after_on = _module_states(values), _module_states(after)
    # Speech to text runs only with a URL, which the module switch alone doesn't show.
    before_on["stt"], after_on["stt"] = flags_before["supportTts"], flags_after["supportTts"]
    for module in MODULES:
        mid = module["id"]
        if before_on[mid] == after_on[mid]:
            continue
        verb = "on" if after_on[mid] else "off"
        if module.get("follows"):
            leader = MODULE_BY_ID[module["follows"]]["name"]
            effects.append(f"{module['name']} turns {verb} with {leader}.")
        else:
            effects.append(f"Turns {verb} {module['name']}.")
    for flag, label in FLAG_LABELS.items():
        if flags_before[flag] != flags_after[flag]:
            effects.append(("Protect starts offering " if flags_after[flag]
                            else "Protect stops offering ") + label + ".")
    if flags_before["supportPersonReId"] != flags_after["supportPersonReId"]:
        effects.append("On Protect 7.3, reload the Protect page to see Person in Second Stage "
                       "Verification change.")
    if flags_after["supportDeepMode"] and not flags_before["supportDeepMode"]:
        effects.append("While Protect's Deep Understanding is on, it stops asking this key "
                       "for tags.")
    for module in MODULES:
        device = DEVICES.get(module["id"])
        if device is None or not changed.intersection(device["keys"]):
            continue
        now = _effective_choice(device, values, hw)
        new = _effective_choice(device, after, hw)
        if now != new:
            label = next((c["label"] for c in device["choices"] if c["id"] == new),
                         "the device set")
            effects.append(f"Loads {module['name']} on {label} when the key starts.")
    if after_on["vlm"] and str(after.get("DIYKEY_VLM") or "").strip() == "openai" and \
            not str(after.get("DIYKEY_VLM_URL") or "").lower().startswith(("http://",
                                                                           "https://")):
        effects.append("AI Summary needs a chat completions URL: without one, Protect is "
                       "offered summaries that never come.")
    if str(after.get("DIYKEY_STT") or "").strip() == "openai" and \
            not flags_after["supportTts"]:
        effects.append("Speech to text stays off until a transcription URL is set.")
    if after_on["e5"] != after_on["rerank"] and \
            (before_on["e5"], before_on["rerank"]) != (after_on["e5"], after_on["rerank"]):
        effects.append("Session search and the Reranker only work together: with one of "
                       "them, Protect finds no sessions.")
    device_keys = {k for d in DEVICES.values() for k in d["keys"]}
    tuned = [m["name"] for m in MODULES
             if any(s["key"] in changed and s["key"] not in device_keys
                    for s in m["settings"])]
    if tuned:
        effects.append("New settings for " + ", ".join(tuned) + ".")
    if any(s["key"] in changed for s in SYSTEM):
        effects.append("New key settings.")
    return {"lines": lines, "effects": effects, "errors": errors}


def describe_modules(values, exists=None, hw=None, warmup=None, sent_flags=None,
                     now_flags=None):
    """Render-ready module rows. `exists` checks a model path (os.path.exists by default); `hw`
    replaces hardware() for a test. `warmup` and `sent_flags` are the core's runtime.json
    sections; `now_flags` what the running core would send (advertised(..., exact=True))."""
    exists = exists or os.path.exists
    rows = []
    on_by_id = {}
    for module in MODULES:
        on_by_id[module["id"]] = _enable(module, values, on_by_id)
    for module in MODULES:
        settings = []
        for spec in module["settings"]:
            value = values.get(spec["key"], "")
            if spec["kind"] == "bool":
                present = as_bool(value, bool(spec["default"]))
            else:
                present = bool(str(value or "").strip())
            display = "" if value is None else str(value)
            if spec["kind"] == "select" and not display.strip():
                display = str(spec["default"])
            settings.append({
                **spec,
                "value": "" if spec["secret"] else display,
                "set": present,
                "source": "env",
            })
        ready, ready_detail = _ready(module, values, exists)
        row = {
            "id": module["id"], "name": module["name"], "what": module["what"],
            "code": module["code"], "runs": module["runs"], "needs": module["needs"],
            "build_note": module["build_note"], "settings": settings,
            "on": bool(on_by_id[module["id"]]),
            "ready": ready, "ready_detail": ready_detail,
            "enable": dict(module["enable"]), "warmup": list(module["warmup"]),
        }
        if module.get("follows"):
            row["follows"] = module["follows"]
        row["fail_reason"] = fail_reason(module, warmup)
        row["protect_flags"] = [
            {"name": name, "sent": flag_value(sent_flags, name),
             "now": (now_flags or {}).get(name)} for name in module["flags"]]
        row["protect_flag"] = row["protect_flags"][0] if row["protect_flags"] else None
        row["model_slots"] = model_slots(module, values)
        if module["enable"].get("key"):
            row["enable"]["value"] = str(values.get(module["enable"]["key"], ""))
        device = describe_device(module["id"], values, hw)
        if device is not None:
            row["device"] = device
        rows.append(row)
    return rows


def validate(key, value):
    """(normalized string or None to clear, error). Values are stored unquoted."""
    spec = SETTINGS.get(key)
    if spec is None:
        return None, f"unknown setting {key}"
    if value is None:
        return "", ""
    if isinstance(value, bool):
        value = "1" if value else "0"
    text = str(value).strip()
    kind = spec["kind"]
    if text == "":
        return "", ""
    if not _SAFE_TEXT.match(text) or len(text) > 4096:
        return None, f"{key} contains a character the env files cannot carry safely"
    if kind == "bool":
        if text.lower() not in ("0", "1", "true", "false", "yes", "no", "on", "off"):
            return None, f"{key} must be on or off"
        return ("1" if text.lower() not in OFF_VALUES else "0"), ""
    if kind == "int":
        try:
            number = int(text, 10)
        except ValueError:
            return None, f"{key} must be a whole number"
        if spec["min"] is not None and number < spec["min"]:
            return None, f"{key} must be at least {spec['min']}"
        if spec["max"] is not None and number > spec["max"]:
            return None, f"{key} must be at most {spec['max']}"
        return str(number), ""
    if kind == "float":
        try:
            number = float(text)
        except ValueError:
            return None, f"{key} must be a number"
        if not math.isfinite(number):
            return None, f"{key} must be a finite number"
        if spec["min"] is not None and number < spec["min"]:
            return None, f"{key} must be at least {spec['min']}"
        if spec["max"] is not None and number > spec["max"]:
            return None, f"{key} must be at most {spec['max']}"
        return ("%g" % number), ""
    if kind == "select":
        if text not in spec["choices"]:
            return None, f"{key} must be one of {', '.join(spec['choices'])}"
        return text, ""
    if kind == "url":
        if not text.lower().startswith(("http://", "https://")):
            return None, f"{key} must be an http(s) URL"
        return text, ""
    if kind == "csv":
        if not _CSV.match(text):
            return None, f"{key} must be comma-separated ids"
        return text, ""
    if kind == "secret":
        if not _TOKEN.match(text):
            return None, f"{key} contains a character a token cannot carry"
        return text, ""
    if kind == "path":
        if not _SAFE_TEXT.match(text):
            return None, f"{key} is not a usable path"
        return text, ""
    # text
    if not _SAFE_TEXT.match(text):
        return None, f"{key} contains a character the env files cannot carry safely"
    return text, ""
