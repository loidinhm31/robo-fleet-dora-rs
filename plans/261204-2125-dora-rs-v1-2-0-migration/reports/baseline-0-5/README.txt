Baseline: dora 0.5.0 workspace tests
HEAD: 7a6d04f1d52dc662fdf09dd83bfb835b004b1833
Branch: feat/dora-1-2-0-migration
Rust: rustc 1.88.0 (6b00bc388 2025-06-23)
Cargo: cargo 1.88.0 (873a06493 2025-05-10)
Date: 2026-12-05
dora CLI: not installed on host (user decision 2026-12-05: 0.5 CLI not needed; workspace pins dora-node-api/dora-core 0.5.0 per Cargo.toml)

Run 2 command: ORT_STRATEGY=system ORT_LIB_LOCATION=$PWD/models/.runtime/onnxruntime-linux-x64-1.16.3 cargo test --workspace --no-fail-fast 2>&1 | tee /tmp/capture-0-5-baseline-rerun.0xENwK/cargo-test.log
Environment: ORT_STRATEGY=system; ORT_LIB_LOCATION=$PWD/models/.runtime/onnxruntime-linux-x64-1.16.3 (path exists)
FFmpeg: /usr/bin/ffmpeg, version 7.1.5-0+deb13u1
FFprobe: /usr/bin/ffprobe, version 7.1.5-0+deb13u1
Cargo exit code: 0; tee exit code: 0
Totals (run 2): 392 passed; 0 failed; 3 ignored over 42 test binaries (including 8 doc-test targets).
run 1 (no ffmpeg, fail-fast): 158 passed/1 failed/3 ignored over 14 binaries, media_recorder ffmpeg fixture NotFound
Failures (run 2): none.
No exclusions; all workspace test binaries and doc-tests completed.
Unresolved questions: none.
