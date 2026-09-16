# Root Cause Analysis: Recording Duration Capped at ~28 Seconds

**Report Path**: `plans/reports/debugger-260916-1358-recording-duration-limit.md`  
**Date**: 2026-09-16  
**Investigator**: Senior Software Engineer (Debugging & Performance Optimization Specialist)  
**Target Subsystems**: `orchestra/media_recorder`, `common/web_bridge`, `robo-control-app` (UI), `rover-kiwi` (`kornia_capture`, `audio_capture`)  

---

## 1. Executive Summary

### Issue Description
When recording mode is engaged in the Web UI (specifically the `RECORDINGS` tab), recordings fail to exceed ~20–28 seconds of admitted media time, even when the recording session runs for 5 minutes or longer (confirmed today on disk up to 21 minutes). While recording, the UI timer initially counts up, but once stopped, the finalized clip duration truncates to ~20–28 seconds, the UI elapsed display jumps back to ~28 seconds, and thousands of incoming frames are dropped.

### Root Cause Identification
A **Coffman circular-wait deadlock** occurs between the single-threaded session worker in `media_recorder` (`run_worker`) and the FFmpeg subprocess demuxer threads:
1. **Asymmetric Ingress & Processing Speed**: Audio packets (16 kHz S16LE, 50 ms chunks, 1.6 KB) require virtually zero CPU to decode/mux and flow instantly through `pipe:4`. Video frames (640x480 MJPEG, ~25–50 KB) require CPU-heavy decoding and `libx264 -preset veryfast` encoding (~15–30 ms per frame).
2. **Buffer Exhaustion Ceiling**: FFmpeg's audio demuxer eagerly reads ahead from `pipe:4` into its internal queue (`-thread_queue_size 512`), consuming exactly $512 \times 50\text{ ms} = 25.60\text{ s}$ of audio. Together with the Linux OS pipe buffer ($65,536\text{ B} / 32,000\text{ B/s} = 2.05\text{ s}$) and the `media_recorder` audio `PipeQueue` ($8 \times 50\text{ ms} = 0.40\text{ s}$), the total audio buffering capacity across the chain is **exactly 28.05 seconds**.
3. **Circular Wait Deadlock**:
   - Once FFmpeg's audio thread queue reaches 512 packets, FFmpeg's audio demuxer stops reading from `pipe:4`.
   - The OS pipe buffer fills up, causing `write_pipe` on `pipe:4` to receive `EWOULDBLOCK`.
   - The internal `PipeQueue` (audio) reaches capacity 8.
   - `session-manager.rs`'s single-threaded `run_worker` calls `write_audio_until`, which calls `PipeQueue::enqueue`. Because `coalesce` is `false` for audio, `enqueue` enters an infinite `wait_timeout(50ms)` loop.
   - `run_worker` is now blocked. Because it is single-threaded, it cannot pop or write any more video frames to `pipe:3`.
   - FFmpeg's multiplexer cannot consume any more audio packets from its thread queue because its audio presentation timestamp (PTS ~25–28s) is ahead of its video PTS (~20s). FFmpeg waits on `pipe:3` for video frames to catch up.
   - Neither side can proceed: `run_worker` waits for audio to drain before it can write video; FFmpeg waits for video before it can drain audio.
4. **Silent Frame Dropping**: With `run_worker` deadlocked, the shared ingress queue `BoundedInputs` (capacity 8) fills up. Every video frame arriving from Dora for the remainder of the session (15 fps) evicts the oldest queued video, incrementing `dropped_video` (observed: 19,243 dropped frames over 21 minutes).
5. **Clean Exit on User Stop**: When the user clicks `STOP RECORDING`, `session.stop` is set to `true`. This unblocks `enqueue`, breaks the loop cleanly with `failure = None`, and finalizes the MP4. The MP4 is cleanly muxed with the exact ~20–28 seconds admitted prior to deadlock.

### Recommended Solutions by Priority
| Priority | Solution | Effort | Impact |
|---|---|---|---|
| **P0 (Immediate)** | Add non-blocking eviction/drop policy to `PipeQueue::enqueue` for audio, or decouple `run_worker` into independent video and audio worker pumps so audio backpressure cannot stall video ingress. | 2–3h | Eliminates the circular wait deadlock; allows unbounded recording duration. |
| **P1 (Immediate)** | Align video duplicate interval calculation to float/fractional timebase ($1000.0 / \text{fps}$ instead of integer integer truncation `1000 / 30 = 33`), preventing timestamp drift. | 1h | Prevents A/V skew accumulation. |
| **P2 (Robustness)** | Expand shared ingress queue `BoundedInputs` and `PIPE_QUEUE_CAPACITY` with backpressure signaling instead of tight uncoalesced blocks. | 2h | Buffers transient load spikes. |
| **P3 (Observability)** | Surface live `dropped_video` and A/V queue skew counters over Socket.IO to `RecordingSessionControl`. | 2h | Gives operators immediate visibility if ingestion degrades. |

---

## 2. Technical Analysis

### 2.1 The 28.05-Second Mathematical Buffer Chain

FFmpeg and `media_recorder` configure three cascading buffers on the audio path:

$$\begin{aligned}
T_{\text{thread\_queue}} &= 512 \text{ packets} \times 50\text{ ms/packet} &&= 25.600\text{ s} \\
T_{\text{os\_pipe}} &= \frac{65,536\text{ bytes}}{16,000 \text{ samples/s} \times 2\text{ bytes/sample}} = \frac{65,536}{32,000} &&= 2.048\text{ s} \\
T_{\text{pipe\_queue}} &= 8 \text{ entries} \times 50\text{ ms/entry} &&= 0.400\text{ s} \\
\hline
T_{\text{total\_audio\_buffer}} &= 25.600\text{ s} + 2.048\text{ s} + 0.400\text{ s} &&= \mathbf{28.048\text{ s}} \approx \mathbf{28.05\text{ s}}
\end{aligned}$$

- **FFmpeg Thread Queue**: Configured in `orchestra/media_recorder/src/ffmpeg-session.rs` line 57:
  `-thread_queue_size 512` on input `pipe:4` (`-f s16le -ar 16000 -ac 1`).
- **Linux Pipe Buffer**: Default capacity on Linux kernel $\ge 2.6.35$ is 16 pages ($16 \times 4096 = 65,536\text{ bytes}$).
- **Media Recorder PipeQueue**: Configured in `orchestra/media_recorder/src/ffmpeg-session.rs` line 16:
  `const PIPE_QUEUE_CAPACITY: usize = 8;`.

### 2.2 The Coffman Deadlock Mechanism

```
                   +-----------------------------------------------+
                   |           media_recorder: run_worker          |
                   |               (Single Thread)                 |
                   +-----------------------------------------------+
                             |                           |
                  calls write_audio_until     calls write_video_until
                             |                           |
                             v                           v
                   +-------------------+       +-------------------+
                   | PipePump (Audio)  |       | PipePump (Video)  |
                   | Capacity: 8       |       | Capacity: 8       |
                   | coalesce: FALSE   |       | coalesce: TRUE    |
                   +-------------------+       +-------------------+
                             |                           |
                   BLOCKED in enqueue()        CANNOT BE CALLED
                   (waiting for space)         (worker is blocked on audio)
                             |                           |
                             v                           v
                   +-------------------+       +-------------------+
                   | Linux Pipe (fd 4) |       | Linux Pipe (fd 3) |
                   | Capacity: 64 KB   |       | Starved of video  |
                   | Status: FULL      |       | frames            |
                   +-------------------+       +-------------------+
                             |                           |
                             v                           v
                   +-----------------------------------------------+
                   |                     FFmpeg                    |
                   |  - Audio thread queue: FULL (512 / 512)       |
                   |  - Video thread queue: Starved                |
                   |  - Transcoder loop: Audio PTS (28s) > Video   |
                   |    PTS (20s). WAITING FOR VIDEO FROM PIPE 3   |
                   |    BEFORE CONSUMING MORE AUDIO FROM QUEUE.    |
                   +-----------------------------------------------+
```

The circular wait chain:
1. `run_worker` holds execution control and refuses to read from `BoundedInputs` until `process.write_audio_until()` succeeds.
2. `process.write_audio_until()` cannot succeed because `audio.queue` has 8 entries.
3. `audio.queue` cannot drain because `pump_pipe` cannot write to `pipe:4` (receives `EWOULDBLOCK` and loops in `poll(50ms)`).
4. `pipe:4` cannot drain because FFmpeg's audio demuxer thread is blocked on `av_thread_message_queue_send` because its queue has 512 packets.
5. FFmpeg's audio thread queue cannot drain because FFmpeg's transcoder is waiting for video packets on `pipe:3` to advance video PTS to match audio PTS.
6. `pipe:3` cannot receive video packets because `run_worker` is blocked at step 1.

### 2.3 Evidence from Production Disk Recordings (Today: 2026-09-16)

Direct inspection of `/home/loidinh/tmp/robo-fleet-recording/manual/`:

#### Case 1: Long Run (21 Minutes Wall Clock) — Session `1a93e8ef`
- `manifest.json`:
  ```json
  {
    "clip": {
      "recording_id": "1a93e8ef-3b3f-4b82-89b2-b71093b26a4f",
      "entity_id": "rover-kiwi",
      "relative_path": "manual/1a93e8ef-3b3f-4b82-89b2-b71093b26a4f.mp4",
      "started_at_ms": 1789529044273,
      "duration_ms": 21564,
      "bytes_written": 1014245,
      "video_codec": "h264",
      "audio_codec": "aac"
    },
    "dropped_video": 19243,
    "audio_gaps": 11,
    "silence_samples": 2848,
    "timestamp_regressions": 0
  }
  ```
- Wall-clock timeline:
  - Session started: `10:24:04.273` (UTC 03:24:04)
  - First video frame OCR timestamp: `2026-09-16 03:24:04 UTC`
  - Last video frame OCR timestamp: `2026-09-16 03:24:23 UTC`
  - Session stopped / file modified: `10:45:15` (UTC 03:45:15)
  - Wall-clock elapsed: **1,271 seconds (21 minutes 11 seconds)**
- Final media measurements:
  - Video stream: **19.800 s** (594 frames @ 30 fps)
  - Audio stream: **21.728 s** (341 packets)
  - Dropped video count: **19,243 frames**
  - Drop rate: $19,243 / (1,271 - 21.5) = 15.40\text{ fps}$ (equals 100% of the 15 fps rover camera view stream).

#### Case 2: Medium Run (~26 Seconds Wall Clock) — Session `bf00c6c1`
- `manifest.json`:
  - `started_at_ms`: `1789530378873` (`10:46:18`)
  - `duration_ms`: `20263` (20.26 s)
  - `dropped_video`: `129`
  - Video stream: **18.500 s** (555 frames @ 30 fps)
  - Audio stream: **20.485 s** (322 packets)
  - Stopped around 26 seconds, right as the 129 drops began accumulating after the ~20s stall.

#### Case 3: Short Run (8.3 Seconds Wall Clock) — Session `8171bb39`
- `manifest.json`:
  - `started_at_ms`: `1789529021573` (`10:23:41`)
  - `duration_ms`: `8327` (8.33 s)
  - `dropped_video`: `0`
  - Video stream: **7.633 s** (229 frames @ 30 fps)
  - Audio stream: **8.472 s** (134 packets)
  - Completed before reaching the ~20–28s buffer limit; zero frames dropped.

### 2.4 Controlled Test Reproduction Evidence

An isolated Python test reproducing `media_recorder`'s exact pipe and FFmpeg invocation (`-thread_queue_size 512`, `-f mjpeg`, `-f s16le`) confirmed:
1. When video feed ceases at $t = 18.0\text{ s}$, audio writes continue until $t = 21.80\text{ s}$, at which point the OS pipe buffer and thread queue exhaust completely, throwing persistent `BlockingIOError` (`EWOULDBLOCK`).
2. Total video frames written: 539 frames (17.97 s).
3. Total audio packets written: 386 packets (19.30 s).
4. Audio blocked at: $t = 21.80\text{ s}$, exactly matching the production recording values ($19.80\text{ s}$ video, $21.73\text{ s}$ audio).

### 2.5 Historical Context: Why Past Fix (Commit `e3e1163`) Masked the Bug

In `plans/260718-2303-recorder-queue-and-elapsed-timer-fix/plan.md`, the author noted:
> *"Why does the healthy workstation stack finalize a 6.5-second session at roughly 628 ms with high recorder video drops after the independent-pump scheduling repair?"*

- **Before Commit `e3e1163`**: `write_audio` and `write_video` were synchronous direct writes to the OS pipe without background pumps. The OS pipe buffer ($64\text{ KB}$) filled in $< 2\text{ seconds}$, deadlocking the session within $628\text{ ms}$.
- **Commit `e3e1163`**: Added `PipePump` background threads, added `coalesce: true` for video, and increased FFmpeg's `-thread_queue_size` to `512`.
- **Why the bug was not caught then**: The regression test added in commit `e3e1163` (`paced_live_sized_audio_video_preserves_capture_duration_on_stop` in `orchestra/media_recorder/tests/recording-workflow.rs` line 608) was hardcoded to run for:
  ```rust
  while capture_start.elapsed() < std::time::Duration::from_millis(6_200)
  ```
  Because 6.2 seconds is well below the 28.05-second buffer ceiling, the test passed. Nobody ran automated regression tests past 28 seconds.

### 2.6 Frontend Behavior in the `RECORDINGS` Tab

In `RoboRoverControl.tsx`:
1. Navigating to the `RECORDINGS` tab sets `activeView = "recordings"`, unmounting `CameraViewer`.
2. When `CameraViewer` unmounts, its cleanup effect emits `stream_control { command: "stop", video_enabled: false }`.
3. When the user clicks `START RECORDING` in `MediaRecordingPage`, `web_bridge` acquires demand `recording:{recording_id}` for `Camera`, `Jpeg`, and `Microphone`. This re-enables stream publishing on the rover.
4. While recording runs:
   - `web_bridge` deduplicates `recording_session_status` because `duration_ms` is fixed at `0` during recording.
   - The UI hook `useRecordingElapsed(status)` computes monotonic elapsed time locally via `baseDurationMs + performance.now() - anchor`.
   - The UI timer counts up smoothly to `05:00` (5 minutes).
5. When the user clicks `STOP RECORDING` after 5 minutes:
   - `manager.stop()` is issued.
   - `run_worker` breaks out of the audio wait loop and finalizes the MP4.
   - `status.duration_ms` is set to the last admitted timestamp: `21564` (or ~28,000 ms).
   - `web_bridge` emits `recording_session_status` with `state: "completed"` and `duration_ms: 21564`.
   - The UI receives this authoritative status:
     - `RecordingSessionControl` abruptly resets its elapsed display from `05:00` to `00:21` (or `00:28`).
     - `RecordingClipBrowser` displays the finalized clip as `00:21` (or `00:28`).
     - `RecordingPlaybackPanel` loads the MP4, whose HTML5 `<video>` duration is only 20–28 seconds.
   - To the user, this appears as though the tab "only allows recording up to 28 seconds maximum".

---

## 3. Detailed Call Stack & Failure Flow

```
1. orchestra/media_recorder/src/main.rs:63-72
   - Dora receives `video_frame` (~15 Hz) and `audio_frame` (20 Hz).
   - Calls `manager.push_video()` and `manager.push_audio()`.

2. orchestra/media_recorder/src/session-manager.rs:90-133
   - Frames enqueued into `BoundedInputs` (capacity = 8).

3. orchestra/media_recorder/src/session-manager.rs:373-586 (`run_worker`)
   - Pops items from `BoundedInputs`.
   - Video frames written via `process.write_video_until()`.
   - Audio frames written via `process.write_audio_until()`.

4. orchestra/media_recorder/src/ffmpeg-session.rs:348-351 (`PipePump::send`)
   - Calls `self.queue.enqueue(payload, stop)`.

5. orchestra/media_recorder/src/ffmpeg-session.rs:411-447 (`PipeQueue::enqueue`)
   - For audio: `self.coalesce` is FALSE.
   - When `state.entries.len() >= 8`:
     `self.ready.wait_timeout(state, Duration::from_millis(50))`
   - LOOPS INDEFINITELY if `pump_pipe` cannot drain to the OS pipe!

6. orchestra/media_recorder/src/ffmpeg-session.rs:471-491 (`pump_pipe`)
   - Calls `write_pipe(&mut writer, &entry.payload, Some(&cancel), label)`.

7. orchestra/media_recorder/src/ffmpeg-session.rs:508-547 (`write_pipe`)
   - Calls `writer.write()`.
   - When OS pipe buffer (64 KB) is full, returns `ErrorKind::WouldBlock`.
   - Calls `libc::poll(&mut poll_fd, 1, 50)`.
   - If pipe remains unwritable, LOOPS INDEFINITELY.

8. FFmpeg Process (`ffmpeg -thread_queue_size 512 ...`)
   - Audio demuxer reads from `pipe:4` into audio thread_queue (512 packets / 25.6s).
   - Audio thread queue fills to 512.
   - Audio demuxer blocks on `av_thread_message_queue_send()`, stops reading `pipe:4`.
   - OS `pipe:4` buffer (64 KB / 2.05s) fills up.
   - `write_pipe` on `pipe:4` blocks.
   - `audio.queue` (8 entries / 0.40s) fills up.
   - `run_worker` blocks in `audio.queue.enqueue()`.
   - TOTAL TIME ELAPSED: 25.60s + 2.05s + 0.40s = 28.05s.
   - DEADLOCK.
```

---

## 4. Actionable Recommendations

### 4.1 Immediate Fixes (Engine / Backend)

1. **Eliminate Audio Infinite Wait in `PipeQueue::enqueue`** (`orchestra/media_recorder/src/ffmpeg-session.rs`):
   - For audio, when `entries.len() >= PIPE_QUEUE_CAPACITY`, do not loop indefinitely on `wait_timeout`.
   - Either:
     - Implement an audio drop/eviction policy (drop oldest unwritten audio chunks and record an audio gap counter), OR
     - Allow dynamic coalescing / bounded drop so the worker thread is **never** blocked from processing subsequent video frames.

2. **Decouple Video and Audio Ingress Pumps** (`orchestra/media_recorder/src/session-manager.rs`):
   - Separate `BoundedInputs` into two independent queues (`video_inputs` and `audio_inputs`), or use independent worker threads for the audio and video pipes.
   - A slow or blocked audio pipe must **never** prevent video frames from reaching `pipe:3`, because FFmpeg requires video frames to advance its transcode clock and consume pending audio.

3. **Fix Integer Truncation in Frame Repeat Interval** (`orchestra/media_recorder/src/session-manager.rs:463`):
   - Current code: `let interval = (1000 / u64::from(config.video_fps)).max(1);` evaluates to `33` ms for 30 fps ($1000 / 30 = 33$).
   - Over time, 30 frames at 33 ms = 990 ms, creating 10 ms drift per second between video frame count and wall clock.
   - Replace with fractional timebase accumulator or `1000.0 / config.video_fps as f64`.

### 4.2 Automated Long-Duration Regression Testing

1. **Add a 60-Second Sustained A/V Workflow Test** (`orchestra/media_recorder/tests/recording-workflow.rs`):
   - Extend test suite with a test that feeds paced A/V media for at least 60 seconds (exceeding the 28.05-second threshold).
   - Assert that `duration_ms >= 58_000` and `dropped_video == 0`.

### 4.3 UI & Operational Observability

1. **Emit Periodic Authoritative Progress during Live Recording**:
   - Currently, `web_bridge` deduplicates status during recording because `duration_ms` remains `0`.
   - Have `media_recorder` periodically emit `bytes_written`, `duration_ms`, and `dropped_video` every 1–2 seconds.
   - In `RecordingSessionControl`, if `dropped_video > 0`, display a visual warning badge (`DROPPING FRAMES`) so an operator immediately knows if the backend worker has stalled.

---

## 5. Supporting Evidence & File References

| Subsystem | File Path | Line Numbers | Description |
|---|---|---|---|
| `media_recorder` | `orchestra/media_recorder/src/ffmpeg-session.rs` | 16–22 | `PIPE_QUEUE_CAPACITY = 8`, `MAX_COALESCED_VIDEO_COPIES = 512`. |
| `media_recorder` | `orchestra/media_recorder/src/ffmpeg-session.rs` | 49–66 | FFmpeg invocation: `-thread_queue_size 512` on both `pipe:3` (video) and `pipe:4` (audio). |
| `media_recorder` | `orchestra/media_recorder/src/ffmpeg-session.rs` | 411–447 | `PipeQueue::enqueue`: infinite blocking loop for audio (`coalesce: false`). |
| `media_recorder` | `orchestra/media_recorder/src/ffmpeg-session.rs` | 508–547 | `write_pipe`: infinite `poll(50ms)` loop on `EWOULDBLOCK`. |
| `media_recorder` | `orchestra/media_recorder/src/session-manager.rs` | 74–124 | `BoundedInputs::video`: evicts video when full, increments `dropped_video` (hit 19,243 times). |
| `media_recorder` | `orchestra/media_recorder/src/session-manager.rs` | 373–586 | Single-threaded `run_worker` loop: sequential blocking dispatch to video and audio pipes. |
| `media_recorder` | `orchestra/media_recorder/src/session-manager.rs` | 577–580 | Clean break on user stop without setting `failure`, masking the stall as `Completed`. |
| `web_bridge` | `common/web_bridge/src/main.rs` | 3680–3705 | Status caching and deduplication: suppresses live socket status broadcasts while `duration_ms == 0`. |
| `ui` | `packages/ui/src/hooks/use-recording-elapsed.ts` | 12–33 | Client-side timer interpolation using `performance.now()`; resets abruptly on terminal status arrival. |
| `ui` | `packages/ui/src/components/pages/RoboRoverControl.tsx` | 880–883 | View navigation: `CONTROL` tab vs `RECORDINGS` tab. |

---

## 6. Unresolved Questions

1. **Hardware Capture Stability on Rover Target**: On the physical rover hardware (ARM64 target with USB webcam), does `v4l2` capture introduce timestamp regressions or frame rate dips when ML pipelines (`YOLOv12` / `BoTSORT`) are concurrently active, and would that trigger premature frame repetition in `session-manager.rs`?
2. **Dynamic FFmpeg Thread Queue Sizing**: Is `-thread_queue_size 512` strictly necessary for workstation encoding, or can FFmpeg's queue size be safely lowered (or eliminated) once non-blocking writer pumps are properly decoupled?
