# Power UI Wire Contract & Integration Spec (Phase 04)

- **Status**: Authoritative (matches `robo_rover_lib` & `common/web_bridge` commits `5a8a6ca`, `a4f9924`)
- **Protocol Version**: `POWER_PROTOCOL_VERSION = 1`
- **Target External UI**: `/home/loidinh/WS/glean-hub/embed-app/robo-control-app/`
- **Legacy Replacement Decision (OQ4)**: Rewrite legacy `power.ts` / `power-v1.json` / `power-fixtures.ts` / `use-power-state.*` / `lib/power-state.*` in place to this contract. Do not keep a parallel power model.

---

## 1. Transport, Auth & Scope

### 1.1 Single Socket.IO Endpoint

- Browser clients connect **only** to `web_bridge` on Socket.IO `:3030` using the existing MongoDB JWT auth flow (`auth_token`, `auth_refresh`, `auth_error`).
- `power_service` binds strictly to loopback `127.0.0.1:3031` (`POWER_SERVICE_URL`, default `http://127.0.0.1:3031`) and is consumed **only** by `common/web_bridge`.
- **No `:3031` browser endpoint** and **no wake ticket** exist.
- All `power_command` events pass `session_registry.is_valid` and `command_rate_limiter.check_command` (`RATE_LIMIT_COMMANDS_PER_SECOND`, default `100/s`). Expired tokens emit `auth_error` (`{ "reason": "token_expired" }`) and disconnect; rate-limited requests are silently dropped server-side.

### 1.2 Connection Snapshot & Live Broadcasts

- Immediately after authentication succeeds, `web_bridge` emits one `"power_state"` event per cached rover snapshot (sorted by `entity_id`).
- Whenever `power_service` SSE (`GET /v1/power/events`) publishes a validated `PowerStateSnapshot`, or a `power_command` reply includes a `snapshot`, `web_bridge` broadcasts `"power_state"` to all authenticated sockets.
- Note: `PowerClient` HTTP `POST /v1/power/cmd` uses a `185 s` timeout (`POWER_CMD_TIMEOUT`) to cover worst-case mid-cycle Wake (`~168 s`) plus `SetStandby` pre-stop drain (`<= 18 s` active recording drain + `POWER_PRE_STOP_SETTLE_MS` default `600 ms` + `100 ms` flush). UI pending-request timers MUST wait at least `190_000 ms`.

### 1.3 Single-Selected-Rover Scope (OQ1)

- `orchestra/zenoh_bridge` routes `rover_command_web`, `arm_command_web`, and `tracking_command_web` strictly to `fleet_status.selected_entity`.
- Therefore `web_bridge` rejects `set_standby`, `wake`, and `set_light_sleep` whenever `req.entity_id !== fleet_status.selected_entity`, emitting `power_command_result` with:
  - `accepted: false`
  - `reason_code: "not_selected_rover"`
  - `detail: "Only the currently selected rover is supported"`
  - `snapshot`: cached snapshot for `req.entity_id` (or `null`)
- `set_cycle_interval` and `get_state` are allowed for any valid `entity_id` in `fleet_status.fleet_roster`.

---

## 2. Exact Versioned Wire Schemas (`robo_rover_lib` & `web_bridge`)

### 2.1 Constants & Validation Rules

| Constant | Value | Meaning |
| --- | --- | --- |
| `POWER_PROTOCOL_VERSION` | `1` | Required `protocol_version` on all power messages |
| `DEFAULT_STANDBY_CYCLE_INTERVAL_SECS` | `900` | Default cycle interval (`15 min`) |
| `MIN_STANDBY_CYCLE_INTERVAL_SECS` | `300` | Minimum allowed `cycle_interval_s` (`5 min`) |
| `MAX_STANDBY_CYCLE_INTERVAL_SECS` | `86400` | Maximum allowed `cycle_interval_s` (`24 h`) |
| `DEFAULT_CYCLE_CLIP_SECONDS` | `10` | Default cycle clip duration (`1..=60 s`) |
| `MAX_CYCLE_ID_LEN` | `128` | Max byte length for `active_cycle_id` |

- `request_id`: valid UUID string (`uuid::Uuid::parse_str`).
- `entity_id`: non-empty, `<= 128` bytes, ASCII `[A-Za-z0-9._-]`, not `"."` or `".."`, no leading `'-'`, and must exist in `fleet_status.fleet_roster`.
- `boot_id` (when present): valid UUID string.

### 2.2 Enumerations (Wire Values)

All power enums use `#[serde(rename_all = "snake_case")]`. `SttState` uses `#[serde(rename_all = "lowercase")]`.

```ts
export const POWER_PROTOCOL_VERSION = 1 as const;
export const DEFAULT_STANDBY_CYCLE_INTERVAL_SECS = 900;
export const MIN_STANDBY_CYCLE_INTERVAL_SECS = 300;
export const MAX_STANDBY_CYCLE_INTERVAL_SECS = 86_400;

export type PowerRole = "orchestra" | "rover";

export type PowerMode =
  | "active"
  | "light_sleep"
  | "standby"
  | "cycle_clip"
  | "waking"
  | "unreachable"
  | "error";

export type PowerReason =
  | "manual"
  | "standby_cycle"
  | "partition_auto_wake"
  | "startup_restore"
  | "error_recovery";

export type PowerReasonCode =
  | "invalid_request"
  | "invalid_entity"
  | "invalid_interval"
  | "busy_transition"
  | "already_in_state"
  | "not_selected_rover"
  | "rover_unreachable"
  | "dora_cli_error"
  | "timeout"
  | "rover_in_standby"
  | "rover_in_light_sleep";

export type SttState = "loading" | "ready" | "standby" | "error";
```

### 2.3 Inbound `"power_command"` (`PowerCommandRequest`)

`PowerAction` uses `#[serde(tag = "action", rename_all = "snake_case")]` and is flattened (`#[serde(flatten)]`) into `PowerCommandRequest`:

```ts
export type BrowserPowerAction =
  | { action: "set_light_sleep" }
  | { action: "set_standby"; cycle_interval_s?: number | null }
  | { action: "wake" }
  | { action: "set_cycle_interval"; cycle_interval_s: number }
  | { action: "get_state" };

export type PowerCommandRequest = {
  protocol_version: typeof POWER_PROTOCOL_VERSION;
  request_id: string;
  entity_id: string;
  reason?: PowerReason | null;
} & BrowserPowerAction;
```

- `start_cycle_clip` and `stop_to_standby` are internal actions; `web_bridge` rejects them from browser sockets with `reason_code: "invalid_request"`, `detail: "internal power action is not allowed from browser"`.
- Notice the exact field name is `cycle_interval_s` (not `cycle_interval_seconds`).

### 2.4 Outbound `"power_state"` (`PowerStateSnapshot`)

```ts
export interface PowerStateSnapshot {
  protocol_version: typeof POWER_PROTOCOL_VERSION;
  entity_id: string;
  role: PowerRole;
  mode: PowerMode;
  reason: PowerReason;
  cycle_interval_s: number;
  next_cycle_at_ms: number | null;
  active_cycle_id: string | null;
  last_error: string | null;
  updated_at_ms: number;
  boot_id?: string | null;
}
```

- `boot_id` uses `skip_serializing_if = "Option::is_none"` in Rust, so it is omitted when `null`/`None` and a UUID string when set by Rover.
- `updated_at_ms` orders snapshots that share the same `boot_id` (or when `boot_id` is absent). If `boot_id` changes, accept the incoming snapshot unconditionally so a restarted rover with clock drift is never ignored.

### 2.5 Outbound `"power_command_result"` (`PowerCommandReply`)

```ts
export interface PowerCommandReply {
  protocol_version: typeof POWER_PROTOCOL_VERSION;
  request_id: string;
  accepted: boolean;
  reason_code: PowerReasonCode | null;
  detail: string | null;
  snapshot: PowerStateSnapshot | null;
}
```

- Whenever `accepted === false`, `reason_code` is always non-null.
- If a malformed `power_command` fails JSON deserialization, `web_bridge` still emits `power_command_result` with `reason_code: "invalid_request"`, `accepted: false`, and either the payload's valid UUID `request_id` or `"00000000-0000-0000-0000-000000000000"`.
- Notice the snapshot field is named `snapshot` (not `state`).

### 2.6 Outbound `"command_rejected"` (`CommandRejectedPayload`) & Gated Events

```ts
export type GatedSocketCommand =
  | "rover_command"
  | "arm_command"
  | "tracking_command"
  | "tts_command"
  | "audio_stream"
  | "voice_command_control"
  | "voice_command_audio"
  | "camera_control"
  | "audio_control"
  | "stream_control"
  | "recording_session_command";

export interface CommandRejectedPayload {
  command: GatedSocketCommand | string;
  entity_id: string;
  reason_code: PowerReasonCode;
  detail: string;
}
```

#### Mode Gating Matrix (`PowerClient::is_rover_command_blocked`)

| Power State / Gate | `reason_code` | `detail` | Notes |
| --- | --- | --- | --- |
| `pre_stopping` (during `set_standby` 5-step drain) | `"busy_transition"` | `"rover power transition in progress"` | Blocks immediately during recording drain + 600 ms settle |
| `standby`, `cycle_clip`, `waking`, `unreachable` | `"rover_in_standby"` | `"rover is in standby"` | Rover dataflow stopped or mid-cycle/waking |
| `light_sleep` | `"rover_in_light_sleep"` | `"rover is in light sleep"` | Heavy camera/audio/voice nodes unloaded |
| `active`, `error`, or no cached snapshot yet | *(allowed)* | — | Normal command routing |

#### Gated Handler Details

- **Rover-target handlers** (checked against `fleet_status.selected_entity`):
  `rover_command`, `arm_command`, `tracking_command`, `tts_command`, `audio_stream`, `voice_command_control`, `voice_command_audio`.
  - `tts_command` additionally emits `tts_command_ack` (`state: "rejected"`, `reason_code: "voice_not_ready"`, `detail`).
- **Client-media-target handlers** (checked against socket's `media_entity_id`):
  `camera_control`, `audio_control`, `stream_control`.
- **Manual recording** (`recording_session_command`):
  - `action: "start"` is gated on `command.action.entity_id`; on rejection it emits **both** `command_rejected` and `recording_session_command_result` (`accepted: false`, `reason_code: "invalid_entity"`, `detail`).
  - `action: "stop"` is **NOT** gated so operators can always stop an active session.
- **Unblocked operations during Standby / Light Sleep**:
  - `recording_clip_list`, `recording_playback_ticket`, `recording_delete` (clip browsing, playback, and deletion remain usable).
  - `fleet_select`, `power_command`, `tts_config_update` (desired config saved and replayed on wake via `voice_status`).
  - Scheduled recordings (`recording_schedule_command`, `recording_schedule_query` UI CRUD stays usable; backend `scheduled_recording_intent` `Acquire` is allowed in `light_sleep` and receives non-retryable `RecordingCoordinatorFeedback` with `reason_code: "unavailable"`, `detail: "rover_in_standby"` during `standby`/`cycle_clip`/`waking`/`pre_stopping`).

---

## 3. Golden JSON Payloads

### 3.1 Inbound `power_command` Examples

```json
{
  "protocol_version": 1,
  "request_id": "11111111-1111-4111-8111-111111111111",
  "entity_id": "rover-kiwi",
  "action": "set_light_sleep"
}
```

```json
{
  "protocol_version": 1,
  "request_id": "22222222-2222-4222-8222-222222222222",
  "entity_id": "rover-kiwi",
  "action": "set_standby",
  "cycle_interval_s": 900
}
```

```json
{
  "protocol_version": 1,
  "request_id": "33333333-3333-4333-8333-333333333333",
  "entity_id": "rover-kiwi",
  "action": "wake"
}
```

```json
{
  "protocol_version": 1,
  "request_id": "44444444-4444-4444-8444-444444444444",
  "entity_id": "rover-a",
  "action": "set_cycle_interval",
  "cycle_interval_s": 300
}
```

### 3.2 Outbound `power_state` Snapshots (All 7 Modes)

```json
{
  "active": {
    "protocol_version": 1,
    "entity_id": "rover-kiwi",
    "role": "orchestra",
    "mode": "active",
    "reason": "manual",
    "cycle_interval_s": 900,
    "next_cycle_at_ms": null,
    "active_cycle_id": null,
    "last_error": null,
    "updated_at_ms": 1720000000000,
    "boot_id": "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"
  },
  "light_sleep": {
    "protocol_version": 1,
    "entity_id": "rover-kiwi",
    "role": "orchestra",
    "mode": "light_sleep",
    "reason": "manual",
    "cycle_interval_s": 900,
    "next_cycle_at_ms": null,
    "active_cycle_id": null,
    "last_error": null,
    "updated_at_ms": 1720000010000,
    "boot_id": "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"
  },
  "standby": {
    "protocol_version": 1,
    "entity_id": "rover-kiwi",
    "role": "orchestra",
    "mode": "standby",
    "reason": "manual",
    "cycle_interval_s": 900,
    "next_cycle_at_ms": 1720000910000,
    "active_cycle_id": null,
    "last_error": null,
    "updated_at_ms": 1720000020000
  },
  "cycle_clip": {
    "protocol_version": 1,
    "entity_id": "rover-kiwi",
    "role": "orchestra",
    "mode": "cycle_clip",
    "reason": "standby_cycle",
    "cycle_interval_s": 900,
    "next_cycle_at_ms": null,
    "active_cycle_id": "cycle-1720000910000",
    "last_error": null,
    "updated_at_ms": 1720000910500,
    "boot_id": "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb"
  },
  "waking": {
    "protocol_version": 1,
    "entity_id": "rover-kiwi",
    "role": "orchestra",
    "mode": "waking",
    "reason": "manual",
    "cycle_interval_s": 900,
    "next_cycle_at_ms": null,
    "active_cycle_id": null,
    "last_error": null,
    "updated_at_ms": 1720000925000
  },
  "unreachable": {
    "protocol_version": 1,
    "entity_id": "rover-kiwi",
    "role": "orchestra",
    "mode": "unreachable",
    "reason": "standby_cycle",
    "cycle_interval_s": 900,
    "next_cycle_at_ms": 1720001825000,
    "active_cycle_id": null,
    "last_error": "rover heartbeat timed out",
    "updated_at_ms": 1720000930000
  },
  "error": {
    "protocol_version": 1,
    "entity_id": "rover-kiwi",
    "role": "orchestra",
    "mode": "error",
    "reason": "error_recovery",
    "cycle_interval_s": 900,
    "next_cycle_at_ms": null,
    "active_cycle_id": null,
    "last_error": "dora start failed: exit code 1",
    "updated_at_ms": 1720000940000
  }
}
```

### 3.3 Outbound `power_command_result` Examples

```json
{
  "accepted_standby": {
    "protocol_version": 1,
    "request_id": "22222222-2222-4222-8222-222222222222",
    "accepted": true,
    "reason_code": null,
    "detail": null,
    "snapshot": {
      "protocol_version": 1,
      "entity_id": "rover-kiwi",
      "role": "orchestra",
      "mode": "standby",
      "reason": "manual",
      "cycle_interval_s": 900,
      "next_cycle_at_ms": 1720000920000,
      "active_cycle_id": null,
      "last_error": null,
      "updated_at_ms": 1720000020000
    }
  },
  "not_selected_rover": {
    "protocol_version": 1,
    "request_id": "55555555-5555-4555-8555-555555555555",
    "accepted": false,
    "reason_code": "not_selected_rover",
    "detail": "Only the currently selected rover is supported",
    "snapshot": {
      "protocol_version": 1,
      "entity_id": "rover-a",
      "role": "orchestra",
      "mode": "active",
      "reason": "manual",
      "cycle_interval_s": 900,
      "next_cycle_at_ms": null,
      "active_cycle_id": null,
      "last_error": null,
      "updated_at_ms": 1720000000000
    }
  },
  "busy_transition": {
    "protocol_version": 1,
    "request_id": "66666666-6666-4666-8666-666666666666",
    "accepted": false,
    "reason_code": "busy_transition",
    "detail": "rover power transition in progress",
    "snapshot": null
  }
}
```

### 3.4 Outbound `command_rejected` Examples

```json
[
  {
    "command": "rover_command",
    "entity_id": "rover-kiwi",
    "reason_code": "rover_in_standby",
    "detail": "rover is in standby"
  },
  {
    "command": "voice_command_audio",
    "entity_id": "rover-kiwi",
    "reason_code": "rover_in_light_sleep",
    "detail": "rover is in light sleep"
  },
  {
    "command": "arm_command",
    "entity_id": "rover-kiwi",
    "reason_code": "busy_transition",
    "detail": "rover power transition in progress"
  }
]
```

### 3.5 Outbound `stt_status` with `"standby"`

```json
{
  "state": "standby",
  "profile": "en-vad-offline",
  "language": "en",
  "timestamp": 1720000020000,
  "error": null
}
```

---

## 4. External UI Replacement & Atomic Design Spec (`robo-control-app`)

Target repo: `/home/loidinh/WS/glean-hub/embed-app/robo-control-app/`.
Design system: Tailwind CSS v4 (`src/styles/globals.css`: `.glass-card`, `.glass-card-light`, `.btn-primary`, `.btn-secondary`, `.btn-warning`, `.btn-success`, `.btn-destructive`, `font-mono`, `text-syntax-*`).

### 4.1 Legacy File Replacement Map (OQ4)

Every legacy file and import site below MUST be rewritten cleanly to this Phase 04 contract (zero broken imports, no dual power models):

| File | Action | Notes |
| --- | --- | --- |
| `src/shared/types/power.ts` | **Rewrite** | Replace authority-epoch types with `POWER_PROTOCOL_VERSION`, `DEFAULT_STANDBY_CYCLE_INTERVAL_SECS`, `MIN_STANDBY_CYCLE_INTERVAL_SECS`, `MAX_STANDBY_CYCLE_INTERVAL_SECS`, `PowerRole`, `PowerMode`, `PowerReason`, `PowerReasonCode`, `PowerAction` / `BrowserPowerAction`, `PowerCommandRequest`, `PowerStateSnapshot`, `PowerCommandReply`, `CommandRejectedPayload`. |
| `src/shared/types/power-v1.json` | **Rewrite** | Replace legacy fixtures with Section 3 golden payloads (`commands`, `snapshots` for all 7 modes, `results`, `command_rejected`). |
| `src/shared/types/power-fixtures.ts` | **Rewrite** | Export typed fixtures backed by rewritten `power-v1.json` (`powerCommandFixtures`, `powerStateFixtures`, `powerCommandResultFixtures`, `commandRejectedFixtures`). |
| `src/shared/types/index.ts` | **Update** | Export the new `power.ts` types/constants; remove retired `PowerAuthority`, `PowerPolicy`, `PowerProfile`, `PowerState`, `PowerHistory*`, `PowerWake*`, `PowerTransition`, `PowerEvent*`. |
| `src/shared/types/socket.ts` | **Update** | Remove `power_status`, `power_transition`, `power_wake_result`, `power_history_result`, `power_policy`, `power_wake`, `power_history`. Add `power_state: (snapshot: PowerStateSnapshot) => void`, `power_command_result: (reply: PowerCommandReply) => void`, `command_rejected: (payload: CommandRejectedPayload) => void` to `ServerToClientEvents`; add `power_command: (request: PowerCommandRequest) => void` to `ClientToServerEvents`. |
| `src/shared/types/voice.ts` | **Update** | Add `"standby"` to `SttState`: `export type SttState = "loading" | "ready" | "standby" | "error";`. |
| `src/lib/power-state.ts` & `src/lib/power-state.test.ts` & `src/lib/index.ts` | **Rewrite** | Replace `comparePowerAuthority`/`PowerStatus` helpers with `shouldReplacePowerSnapshot(current, incoming)` (`boot_id` change or `updated_at_ms >= current.updated_at_ms`), `powerModeLabel(mode)`, `isRoverInteractive(mode)`, and `validateCycleIntervalSeconds(secs)` (`300..=86400`). |
| `src/hooks/use-standby-power.ts` | **Create** | Authoritative hook for Phase 04 `power_state` / `power_command` / `power_command_result` / `command_rejected`. |
| `src/hooks/use-power-state.ts` & `src/hooks/index.ts` | **Rewrite / Re-export** | Re-export `useStandbyPower` (and `usePowerState` / `UsePowerStateResult` alias if needed so barrel imports stay clean) from `./use-standby-power`. |
| `src/hooks/use-power-state.test.tsx` | **Rewrite** | Unit tests covering `power_state` ordering (`updated_at_ms` & `boot_id` change), `power_command` emission + `power_command_result` settlement, `not_selected_rover`, `command_rejected`, disconnect reset, and `190_000 ms` timeout. |

### 4.2 `useStandbyPower` Hook API (`src/hooks/use-standby-power.ts`)

```ts
export interface UseStandbyPowerResult {
  snapshotsByEntity: ReadonlyMap<string, PowerStateSnapshot>;
  snapshot: PowerStateSnapshot | null; // snapshotsByEntity.get(entityId) ?? null
  mode: PowerMode | null;              // snapshot?.mode ?? null
  isInteractive: boolean;              // mode === null || mode === "active" || mode === "error"
  pendingRequestIds: ReadonlySet<string>;
  isPending: boolean;
  lastError: string | null;
  lastRejectedCommand: CommandRejectedPayload | null;
  setLightSleep: () => boolean;
  setStandby: (cycleIntervalSeconds?: number) => boolean;
  wake: () => boolean;
  setCycleInterval: (seconds: number, targetEntityId?: string) => boolean;
  getState: (targetEntityId?: string) => boolean;
  clearError: () => void;
}

export function useStandbyPower(
  socket: StandbyPowerSocket | null,
  authenticated: boolean,
  entityId: string | null,
  selectedEntityId: string | null,
): UseStandbyPowerResult;
```

- **State rules**:
  - Reset `snapshotsByEntity`, `pendingRequestIds`, timers, `lastError`, and `lastRejectedCommand` on `disconnect` or `!authenticated`.
  - On `power_state`: store per `incoming.entity_id` using `shouldReplacePowerSnapshot`.
  - On `power_command_result`: clear matching `request_id` timer + pending entry; if `reply.snapshot` is non-null, upsert it; if `!reply.accepted`, set `lastError` to `reply.detail ?? reply.reason_code ?? "Power command rejected"`.
  - On `command_rejected`: if `payload.entity_id === entityId`, surface `lastRejectedCommand = payload` and `lastError = payload.detail`.
  - Client-side OQ1 pre-check: if `setLightSleep` / `setStandby` / `wake` is called when `entityId !== selectedEntityId`, set `lastError = "Only the currently selected rover is supported"` and return `false` without emitting. `setCycleInterval` validates `300 <= seconds <= 86400` and integer before emitting.

### 4.3 Atomic Design Component Spec

1. **Atoms (`StatusBadge` in `src/components/atoms/StatusBadge.tsx`)**:
   - Reuse existing `StatusBadge` variants (`online | offline | warning | success | tracking | disabled`) inside `PowerControlPanel` and `TranscriptionDisplay` / `VoiceCommandPanel`:
     - `active` -> `variant="online"`, `label="ACTIVE"`
     - `light_sleep` -> `variant="warning"`, `label="LIGHT SLEEP"`
     - `standby` -> `variant="disabled"`, `label="STANDBY"`
     - `cycle_clip` -> `variant="tracking"`, `label="CYCLE CLIP"`, `animated={true}`
     - `waking` -> `variant="warning"`, `label="WAKING"`, `animated={true}`
     - `unreachable` -> `variant="offline"`, `label="UNREACHABLE"`
     - `error` -> `variant="warning"`, `label="ERROR"`
2. **Voice Consumers (`VoiceControls.tsx`, `voice-command-panel.tsx`, `TranscriptionDisplay.tsx`)**:
   - Update `browserDisabledReason` in `VoiceControls.tsx` to block when `sttStatus.state === "standby"` (`"Central STT is in standby."`).
   - Update `statusLabel` in `voice-command-panel.tsx` so `status.state === "standby"` renders `"Standby"` (instead of falling through to `"Error"`).
   - Keep `TranscriptionDisplay.tsx` using `StatusBadge` `variant={sttStatus?.state === "ready" ? "online" : "offline"}` with `label={sttStatus?.state ?? "Unknown"}`.
3. **Feature (`src/components/features/power-control-panel.tsx`, exported via `src/components/features/index.ts`)**:
   - **Header**: `StatusBadge` for current `PowerMode`, current `entityId` label, and single-selected-rover badge/indicator when `entityId !== selectedEntityId` (`"Selected rover only (OQ1)"`).
   - **Action buttons**:
     - **Light Sleep** (`set_light_sleep`) — disabled if `!isConnected || !isAuthenticated || !entityId || entityId !== selectedEntityId || isPending || mode === "light_sleep" || mode === "standby" || mode === "cycle_clip" || mode === "waking"`.
     - **Standby** (`set_standby`) — disabled if `!isConnected || !isAuthenticated || !entityId || entityId !== selectedEntityId || isPending || mode === "standby" || mode === "cycle_clip" || mode === "waking"`.
     - **Wake** (`wake`) — disabled if `!isConnected || !isAuthenticated || !entityId || entityId !== selectedEntityId || isPending || mode === "active"`.
   - **Cycle Interval Picker**:
     - Presets (`5m` = `300`, `15m` = `900` default, `30m` = `1800`, `1h` = `3600`) plus custom seconds/minutes input validated to `300..=86400` s.
     - Allowed for any roster entity (`set_cycle_interval` is not OQ1-restricted).
   - **Next-Cycle Countdown & Cycle Clip Indicator**:
     - When `mode === "standby"` and `snapshot.next_cycle_at_ms !== null`, render live `mm:ss` / `hh:mm:ss` countdown updated every `1000 ms` against `Date.now()`.
     - When `mode === "cycle_clip"`, display `snapshot.active_cycle_id` and recording status cue.
   - **Feedback**:
     - Display `snapshot.last_error`, `lastError` from `power_command_result`, and `lastRejectedCommand` (`command`, `reason_code`, `detail`) in an accessible alert region (`role="alert"`).
4. **Page (`src/components/pages/RoboRoverControl.tsx`)**:
   - Note that `RoboRoverControl` tracks both `fleetStatus?.selected_entity` (global selected rover used by `web_bridge` for OQ1 and `rover`/`arm`/`tracking` commands) and `mediaEntityId` (local media viewer target). Pass `globalSelectedEntity = fleetStatus?.selected_entity ?? null` as `selectedEntityId` to `useStandbyPower`, and inspect power state for `effectiveFleetStatus?.selected_entity ?? null` (power panel) and `globalSelectedEntity` (rover/arm/voice command gating).
   - Render `<PowerControlPanel ... />` in the `control` view.
   - Compute `powerControlsDisabled = !isInteractive` (true when `mode` is `"light_sleep" | "standby" | "cycle_clip" | "waking" | "unreachable"`).
   - When `powerControlsDisabled`:
     - Disable rover joystick / `omega_z` slider, `JointControlPanel` + `HOME_POSITION()`, `CameraViewer` live camera/audio/stream toggles, `VoiceControls` mic/TTS/walkie triggers, and `MediaRecordingPage` manual **Start** button (`RecordingSessionControl` start) with a clear status cue.
     - **Keep usable**: `MediaRecordingPage` clip browsing (`recording_clip_list`), clip playback (`recording_playback_ticket`), clip deletion (`recording_delete`), `RecordingSchedulerPage` (note: backend rejects scheduler `Acquire` intents in Standby, allows in Light Sleep), `FleetSelector`, `PowerControlPanel` (`Wake`), and `[ STOP ]`.

### 4.4 Approval-Gated Verification Commands (External UI Repo)

Run inside `/home/loidinh/WS/glean-hub/embed-app/robo-control-app/` only when authorized:

```bash
pnpm type-check && pnpm lint && pnpm test:run && pnpm build
```
