<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
# Upgrading to 2.0

Version 2.0 reorganises the repository and works with Protect 7.4 only. The key keeps its
identity, so Protect sees no change, but some files, commands and settings moved. What changed in
full: [CHANGELOG.md](../CHANGELOG.md).

## Before you start

**Update the console to Protect 7.4 first.** Version 2.0 no longer answers Protect 7.3's Second
Stage Verification and no longer sends the flags 7.3 reads, so on 7.3 those features stop. For a
7.3 console, stay on the `v1-pre-refactor` branch.

`DIYKEY_VERIFY_OVERRIDE` is no longer read; remove it from `diykey.env` when convenient.

## Everyone

1. **Dependencies** come from `pyproject.toml` now; the `diykey/requirements*.txt` files are gone.
   In your virtual environment, from the repository root:

   ```bash
   venv/bin/pip install -e ".[lpr]"        # add clip, clip-openvino, vlm, openvino as you use them
   ```

2. **Orchestrator settings** are called `DIYKEY_ORCHESTRATOR_*` instead of `DIY_ORCHESTRATOR_*`.
   The old names still work and the key logs a reminder; rename them in `diykey.env` when
   convenient. Settings saved in the web console are not affected.

3. **The orchestrator can no longer change** the AI Summary and Speech to text backends,
   addresses or keys (`DIYKEY_VLM`, `DIYKEY_VLM_URL`, `DIYKEY_VLM_API_KEY`, `DIYKEY_STT`,
   `DIYKEY_STT_URL`, `DIYKEY_STT_API_KEY`). Change those on the key's own web console.

Every setting is described in [settings.md](settings.md), and each runtime has an example
`diykey.env` under `deploy/`.

## Docker

The compose files moved from `docker/` to `deploy/docker/`. Your local files stay where they were
until you move them:

```bash
cd deploy/docker
for f in .env diykey.env pg_superuser.secret; do [ -e ../../docker/$f ] && mv ../../docker/$f .; done
for d in models models-lib pg-ssl; do [ -d ../../docker/$d ] && mv ../../docker/$d .; done
docker compose up -d --build
```

The database and the key's state are Docker volumes, which compose finds by the project name
`diy-key` whatever folder it runs from, so adoption and search results carry over. A missing
`.env` stops compose with an error; a missing `models/` doesn't, so check the models folder moved
before you start. Model downloads moved to `tools/fetch/` and still fill `deploy/docker/models/`.

## Linux with systemd

Instance state moves out of the checkout, from `diykey/instances/<name>/` to
`/var/lib/diy-key/<name>/`:

1. Update the checkout, then restart each instance: `sudo systemctl restart
   diy-key-instance-<name>`. On that start the key moves its folder and leaves `MOVED.txt` in the
   old one, which the unit (still naming the old folder) follows from then on, and a link to the
   moved `diykey.env`, so the unit keeps its settings.
2. Then rewrite each unit with the new folder: `sudo python3 diykey/core/instance_manager.py
   refresh <name>`. The first run also moves the instance registry to
   `/var/lib/diy-key/registry.json`.

A key run by hand (`run_all.py` without `--state-dir`) moves `diykey/stage1_http/` the same way,
to `/var/lib/diy-key/default` when run as root, or `~/.diy-key/default/state` otherwise.

If the new folder already holds state, nothing is merged: the key keeps using the old folder and
says so in its log. Move one of them away to settle it. PostgreSQL setup is the same; its SQL is
in `deploy/postgres/init.sql`.

## macOS with launchd

The service scripts moved from `scripts/` to `deploy/macos/` (`launchd.sh`, `service.sh`,
`paths.sh`, `pg_init.sh`). An installed service keeps working: the old `scripts/diykey_service.sh`
path forwards to the new one. To point launchd at the new path, reinstall once:

```bash
sudo DIYKEY_INSTANCE=main deploy/macos/launchd.sh install
```

Instance folders (`~/.diy-key/<instance>/`) don't move.

## Developers

- Code imports the package: `from diykey.ai import clip_embed`. The module map is in
  [spec.md](spec.md).
- Tests: `python -m unittest discover -s diykey/tests -t .` from the repository root, or
  `docker build -f deploy/docker/Dockerfile --target test .`.
- Parts run as modules: `python -m diykey.webui.server`, `python -m diykey.protocol.ucp4.client`.
  `diykey/run_all.py` still runs by path and starts them that way. It no longer starts a gRPC
  stub; `--skip-grpc` is accepted and ignored.
- Log names are `diykey.<part>`: `DIYKEY_DEBUG_LOGGERS=diykey.ucp4` instead of `ucp4-client`.
- After adding or changing a setting, run `python3 tools/gen_env_examples.py`.
