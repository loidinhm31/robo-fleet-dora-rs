# Phase 04 Dora docs update

- `CLAUDE.md`: changed node logs to `--node`, added the dora 1.2.0 lockstep note, and described `make status` as container status.
- `ARCHITECTURE.md`: pinned the CLI install command to dora 1.2.0.
- `Makefile`: lists orchestra and rover containers separately in `status`; preserved the `gleanHub` edit.
- `SETUP_ENVIRONMENT.md`: added `nasm` to the apt install list.
- `docker/README.md`: documented `BRIDGE_ZENOH_CONFIG`, rootful Docker UID/GID mapping, and numeric rover `group_add` GIDs.
- `README.md`: no applicable outdated CLI/Rust references found. `docs/codebase-summary.md` already reflects Dora 1.2.0, Rust 1.100.1, and `BRIDGE_ZENOH_CONFIG`; no change needed.
- Follow-up review: restored original mixed line endings in untouched portions of `ARCHITECTURE.md`, `Makefile`, and `CLAUDE.md`; status banner/headings now identify containers.

Acceptance command results are recorded in the worker completion message.

Unresolved questions: none.
