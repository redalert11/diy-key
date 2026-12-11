# SPDX-License-Identifier: AGPL-3.0-or-later
"""Where an instance keeps its adoption state, and the one-time move out of the source tree.

Before v2 a standalone key kept its state in diykey/stage1_http/ and Linux instances in
diykey/instances/<name>/, inside the checkout. Now they live in /var/lib/diy-key/<name>
(STATE_ROOT; "default" for a standalone run), or ~/.diy-key/default/state when not root.
Docker (/state) and macOS (~/.diy-key/<instance>/state) pass their folder explicitly and are
untouched.

The token and pinned certificate are what Protect knows the key by, so the move is careful:
run_all moves an old folder once, before anything else starts, and leaves MOVED.txt behind.
A unit or script that still names the old folder follows that note. When the new folder
already holds state, or the move isn't allowed, the key keeps using the old folder and says so.
"""
import logging
import os
import shutil

from diykey.core import config

log = logging.getLogger("diykey.state")

STATE_ROOT = "/var/lib/diy-key"
LEGACY_DEFAULT = os.path.join(config.PROJECT_DIR, "stage1_http")
LEGACY_INSTANCES = os.path.join(config.PROJECT_DIR, "instances")
NOTE = "MOVED.txt"
_NOTE_KEY = "moved-to: "
# What makes a folder an instance's state; a folder with none of these has nothing to move.
_STATE_FILES = ("adopt_state.json", "server.crt", "server.key", "fw_version.json")


def default_dir(euid=None, home=None):
    """A standalone key's folder: STATE_ROOT/default as root, else under ~/.diy-key."""
    euid = os.geteuid() if euid is None else euid
    if euid == 0:
        return os.path.join(STATE_ROOT, "default")
    return os.path.join(home or os.path.expanduser("~"), ".diy-key", "default", "state")


def instance_dir(name):
    return os.path.join(STATE_ROOT, name)


def _new_home(path):
    """Where a pre-v2 folder belongs now, or None when `path` isn't one."""
    path = os.path.abspath(path)
    if path == os.path.abspath(LEGACY_DEFAULT):
        return default_dir()
    if os.path.dirname(path) == os.path.abspath(LEGACY_INSTANCES):
        return instance_dir(os.path.basename(path))
    return None


def _has_state(path):
    return any(os.path.exists(os.path.join(path, f)) for f in _STATE_FILES)


def moved_to(path):
    """The folder a MOVED.txt note in `path` points at, or None."""
    try:
        with open(os.path.join(path, NOTE), encoding="utf-8") as f:
            for line in f:
                if line.startswith(_NOTE_KEY):
                    return line[len(_NOTE_KEY):].strip() or None
    except OSError:
        return None
    return None


def current_default():
    """The standalone folder without moving anything: where settle() would put it, or the old
    folder while it still holds unmoved state (a stage run by hand before run_all moved it)."""
    followed = moved_to(LEGACY_DEFAULT)
    if followed:
        return followed
    return LEGACY_DEFAULT if _has_state(LEGACY_DEFAULT) else default_dir()


def settle(state_dir=None):
    """The folder this instance should use, moving a pre-v2 one there first when needed."""
    old = os.path.abspath(state_dir) if state_dir else os.path.abspath(LEGACY_DEFAULT)
    new = _new_home(old)
    if new is None:
        return old  # an explicit folder outside the checkout: used as given
    followed = moved_to(old)
    if followed:
        return followed
    if not _has_state(old):
        # Nothing adopted there: a fresh start goes straight to the new place, when it may.
        return new if os.path.isdir(new) or _can_create(new) else old
    if os.path.isdir(new) and os.listdir(new):
        log.warning("state is in %s and also in %s; using %s. Move one away to settle it.", old, new, old)
        return old
    try:
        os.makedirs(new, mode=0o700, exist_ok=True)
        for entry in os.listdir(old):
            shutil.move(os.path.join(old, entry), os.path.join(new, entry))
        # A systemd unit written before the move names old/diykey.env as its EnvironmentFile:
        # a link keeps it loading the settings until refresh rewrites the unit.
        if os.path.exists(os.path.join(new, "diykey.env")):
            os.symlink(os.path.join(new, "diykey.env"), os.path.join(old, "diykey.env"))
        with open(os.path.join(old, NOTE), "w", encoding="utf-8") as f:
            f.write("This instance's state moved out of the source tree (diy-key v2).\n"
                    "The key reads it from the folder below; units that still name this folder follow it.\n"
                    f"{_NOTE_KEY}{new}\n")
    except OSError as e:
        log.warning("can't move the state from %s to %s (%s); using it where it is", old, new, e)
        return old
    log.info("moved the state from %s to %s", old, new)
    return new


def _can_create(path):
    parent = os.path.dirname(path)
    while parent and not os.path.isdir(parent):
        parent = os.path.dirname(parent)
    return bool(parent) and os.access(parent, os.W_OK)
