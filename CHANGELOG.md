<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
# Changelog

## 2.0.0 (not released yet)

The repository is reorganised by what the code is for, and support narrows to Protect 7.4. The
key keeps its identity; [docs/upgrade-v2.md](docs/upgrade-v2.md) lists what existing setups need
to do.

### Changed

- `diykey/` is a Python package grouped by role: `protocol/` (discovery, adoption, ucp4, the
  nl-search socket), `ai/` (models) and `ai/handlers/` (one module per AI task), `host/`,
  `library/` (the model library), `targets/` (runtimes), `orchestrator/` and `webui/`. The
  `stage*` folders are gone, and each package imports only the ones below it.
- The 3,377-line ucp4 client is split into eighteen modules, none over 500 lines.
- The web console's server is split by API (`status_api.py`, `cloud_api.py`, `convert_api.py`),
  and its page script into one ES module per part of the page (`webui/js/`).
- The settings schema (`core/env_schema.py`) holds the data; what it means for each feature is
  in `core/features.py`.
- Log names are `diykey.<part>` (`diykey.ucp4`, `diykey.webui`, ...), for `DIYKEY_DEBUG_LOGGERS`.
- Per-runtime files moved to `deploy/` (`docker/`, `linux/`, `macos/`, `postgres/`) and tooling to
  `tools/` (`model_export/`, `fetch/`).
- `pyproject.toml` replaces the requirement files, with an extra per optional AI stack.
- Linux instance state moved to `/var/lib/diy-key/<name>`, and a standalone key's to
  `/var/lib/diy-key/default` (or `~/.diy-key/default/state` without root). The key moves an
  older folder on its first start.
- Every setting is described once, in `diykey/core/env_reference.py`. The three
  `diykey.env.example` files and `docs/settings.md` are generated from it, and a test checks the
  code reads no setting it lacks.
- The orchestrator settings are `DIYKEY_ORCHESTRATOR_*`; the old `DIY_ORCHESTRATOR_*` names still
  work.
- The orchestrator can't change the settings that decide where camera pictures and audio go.
- The web console's styles and script are files of their own, and its page allows no inline
  script.
- The Docker image has a `test` build stage, and the shipped image leaves the tests out.
- The README says which Protect version the key works with (7.4.114).

### Added

- `docs/spec.md`: the project specification.
- `CONTRIBUTING.md`: how to propose a change and what a pull request needs.
- A new README: what diy-key is and why you'd want it, how it fits into Protect, quick starts
  for Docker, Linux and macOS, and a tour of the web console. Each runtime guide opens with the
  same quick start.
- Issue and pull request templates, and `.gitattributes`. `SECURITY.md` says how to report a
  vulnerability privately.
- `docs/settings.md`, `docs/orchestrator.md`, `docs/upgrade-v2.md`, `deploy/linux/diykey.env.example`.
- Licence plates read across frames (`DIYKEY_LPR_FUSION=1`, off by default): each vehicle's
  frames, with extra sharp frames from the clip, are combined into one plate and checked against
  European plate formats. Plates the key has sent often correct one-character misreads, and a
  parked car's plate is sent once an hour (`DIYKEY_LPR_FUSION_FRAMES`, `DIYKEY_LPR_KNOWN`,
  `DIYKEY_LPR_COOLDOWN_MIN`).

### Removed

- The `:7788` model-server placeholder (stage 4): Protect's requests for it are answered inside
  the ucp4 client.
- The RKNN face pipeline (stage 5) and its converters: nothing used them.
- Protect 7.3 support: Second Stage Verification (`RequestAI second_verifier_mlabel`,
  `fastReverification`, `DIYKEY_VERIFY_OVERRIDE`) and the `supportTts` and
  `supportReverification` flags. Protect 7.4 sends none of these requests and reads
  `supportStt`. A `RequestAI` for a model the key doesn't run is logged and acknowledged.
- The gRPC stub: Protect serves its own ProtectAPI and never calls a device's. `run_all.py`
  still accepts `--skip-grpc` and ignores it.
- The lab helpers (`tools/dev/`) and `paramiko`.
- Four functions nothing called, leftover web console styles and unused imports.

## 1.0

Everything up to the reorganisation, kept on the `v1-pre-refactor` branch.
