# Pipeline & Model Spec

MaaFramework loads everything under `resource/` as a single resource bundle (`default`). Unlike purely declarative MAA projects where every click is chained in JSON, ArrowPetit uses compact JSON entry nodes to receive `pipeline_override` parameters and delegates 3D movement, vision loops, and cooperative pause guards to Python custom actions.

## `resource/` Directory Layout

```text
resource/
├── icon.png                     # Application & tray icon
├── i18n/
│   ├── zh_cn.json               # Simplified/Traditional Chinese UI dictionary
│   ├── en_us.json               # English (and fallback JA/KO) UI dictionary
│   └── vi_vn.json               # Vietnamese UI dictionary (community-maintained)
├── image/                       # Cropped 720p UI templates (such as bite_icon.png)
├── model/
│   ├── coastal/
│   │   ├── coastal_seg.onnx     # Coastline / water segmentation model
│   │   └── reticle_cls.onnx     # Fishing cast-reticle classifier
│   ├── fish/
│   │   └── fish_det.onnx        # Fish shadow & golden-rim detector
│   └── ocr/
│       ├── det.onnx             # PP-OCRv6 small text detection
│       ├── rec.onnx             # PP-OCRv6 small text recognition
│       └── keys.txt             # Character dictionary
└── pipeline/
    ├── common.json              # 24 nodes: task entries, main-screen OCR, message sink
    ├── exploration.json         # 18 nodes: Resident Assist entry + 17 carrier nodes
    ├── game_keys.json           # 7 nodes: configurable keybind dispatchers
    ├── runtime_options.json     # 3 nodes: FocusLost, DisplayProfile & MouseMotion carriers
    └── start_game.json          # 14 nodes: launcher & login OCR state machine
```

## Coordinate System (`720p` Short Side)

`petit_windows` sets `"display_short_side": 720` in `interface.json`. All `roi` rectangles (`[x, y, width, height]`) and template crops inside `resource/pipeline/*.json` and `resource/image/` use `1280x720` coordinates assuming a `16:9` viewport.

When `GameDisplayProfile` is switched to `Fullscreen16x10` (`ArrowPetit_DisplayProfile`), `agent/game_view.py` validates the `16:10` aspect ratio and maps UI anchor coordinates inside Python vision modules before clicking. Incompatible aspect ratios trigger `GameFrameSizeError` in `ForegroundSession.validate_frame()` before any recovery click can fire.

## Pipeline JSON Files & Node Patterns

MaaFramework merges all five `resource/pipeline/*.json` files (62 nodes total) into one flat namespace prefixed with `ArrowPetit_`:

### 1. Custom Action Entry Nodes (`common.json`, `exploration.json`, `start_game.json`)

Each user-facing task points its `entry` at a `DirectHit` node that invokes a Python `@agent_action` handler with default `custom_action_param` values and an outer `timeout` in milliseconds:

```json
{
  "ArrowPetit_CoastalFishing": {
    "recognition": "DirectHit",
    "action": "Custom",
    "custom_action": "arrowpetit.coastal_fishing",
    "custom_action_param": {
      "max_catches": 0,
      "bite_timeout": 18.0,
      "reel_timeout": 45.0,
      "auto_eat": true,
      "target_quality": "all",
      "record_harvest": true,
      "coast_offset_px": 140
    },
    "timeout": 7200000
  }
}
```

When a user changes an option in the UI, the option's `pipeline_override` overwrites specific keys inside `custom_action_param`. Inside Python, handlers read the merged dictionary with `client_config.parse_custom_param(argv.custom_action_param)`.

### 2. Settings Carrier Nodes (`runtime_options.json`, `exploration.json`)

Global options that affect every task (such as `FocusLostBehavior`, `GameDisplayProfile`, `MouseMotionSpeed`, and the 11 Resident Assist toggles) target carrier nodes bound to `"custom_action": "arrowpetit.feature_settings"`:

- `runtime_options.json`: `ArrowPetit_FocusLost` (`mode: "pause"`), `ArrowPetit_DisplayProfile` (`profile: "Windowed16x9"`), `ArrowPetit_MouseMotion` (`speed: "instant"`).
- `exploration.json`: `ArrowPetit_Assist_Dialogue`, `ArrowPetit_Assist_DialogueChoice`, `ArrowPetit_Assist_Pickup`, `ArrowPetit_Assist_PickupFilter`, `ArrowPetit_Assist_Fishing`, `ArrowPetit_Assist_AutoEat`, `ArrowPetit_Assist_AutoJump`, `ArrowPetit_Assist_AutoSprint`, `ArrowPetit_Assist_AutoCatch`, `ArrowPetit_Assist_AutoBug`, `ArrowPetit_Assist_Rhythm`, `ArrowPetit_Assist_Rhythm_Audio`, `ArrowPetit_Assist_Cooking`, `ArrowPetit_Assist_Crafting`, `ArrowPetit_Assist_Footprints`, `ArrowPetit_Assist_Encyclopedia`.

These carrier nodes return `RunResult(success=True)` if executed directly; their primary role is holding overridden `custom_action_param` JSON so any active Python session can query `client_config.node_action_params(context, "ArrowPetit_FocusLost")` via `context.get_node_data()`.

### 3. Configurable Keybind Nodes (`game_keys.json`)

`game_keys.json` defines seven key nodes (`ArrowPetit_Key_Phone`, `ArrowPetit_Key_Map`, `ArrowPetit_Key_Backpack`, `ArrowPetit_Key_Menu`, `ArrowPetit_Key_Interact`, `ArrowPetit_Key_Jump`, `ArrowPetit_Key_Skip`), all wired to `PressConfiguredKeyAction` with `{ "action": "<slot>", "key": "<default>" }`. Python helpers read or invoke these nodes so user keybind overrides apply consistently across menus and exploration.

### 4. Declarative OCR & Combinator Nodes (`common.json`, `start_game.json`)

- `common.json` provides reusable OCR probes (`ArrowPetit_Daily_OCR`, `ArrowPetit_MainDetected`, `ArrowPetit_RewardLayer`), an Escape helper (`ArrowPetit_ReturnMain`, virtual key `27`), a template recognition prototype (`ArrowPetit_UITemplate`), and `ArrowPetit_Daily_Message` (`LogMessageAction`), which Python tasks call via `context.run_task("ArrowPetit_Daily_Message", ...)` to push live `Node.Action.Starting` status lines to the client UI.
- `start_game.json` uses MaaFramework v5 `And` (`all_of`, `box_index`) and `Or` (`any_of`) recognition combinators (`ArrowPetit_StartGame_UpdateDialog`, `ArrowPetit_StartGame_UpdateConfirm`, `ArrowPetit_StartGame_UpdateNext`, `ArrowPetit_StartGame_RestartConfirm`) to detect in-game resource update prompts, click confirm buttons, and wait for login or main-screen arrival.

## Registered Custom Actions & Recognitions

All Python extensions register through decorators in `agent/registration.py` (`@agent_action` and `@agent_recognition`) when `agent/main.py` imports the 12 modules under `agent/action/` and 1 module under `agent/recognition/`.

Custom actions live in the `arrowpetit.*` namespace, beside a few PascalCase utility and placeholder actions; the table below lists them. There is one custom recognition, `arrowpetit.ui_template`.

### Custom Actions (`@agent_action`)

| Registration Name | Python Class | Source File | Flags / Telemetry | Responsibility |
| --- | --- | --- | --- | --- |
| `arrowpetit.start_game` | `StartGameAction` | `agent/action/start_game.py` | `stop_on_failure=True` | Launches official launcher/game, handles patches and login, aborts queue on failure |
| `arrowpetit.close_game` | `CloseGameAction` | `agent/action/close_game.py` | Standard | Closes game window gracefully, with optional timeout force-kill |
| `arrowpetit.claim_mail` | `ClaimMailAction` | `agent/action/claim_tasks.py` | Standard | Opens Mailbox, claims attachments, optionally deletes read mail |
| `arrowpetit.claim_events` | `ClaimEventsAction` | `agent/action/claim_tasks.py` | Standard | Claims Event Center check-ins and available event tabs |
| `arrowpetit.claim_footprints` | `ClaimFootprintsAction` | `agent/action/claim_tasks.py` | Standard | Claims Loomix Footprints daily tasks and milestone rewards |
| `arrowpetit.claim_encyclopedia` | `ClaimEncyclopediaAction` | `agent/action/claim_tasks.py` | Standard | Claims new discovery rewards across Omnidex categories |
| `arrowpetit.claim_bazaar_daily` | `ClaimBazaarDailyAction` | `agent/action/claim_tasks.py` | Standard | Travels to Galactic Bazaar and completes daily social claims |
| `arrowpetit.auto_navigate` | `AutoNavigateAction` | `agent/action/claim_tasks.py` | Standard | 3D navigation to Galactic Bazaar (via Elsasani), Elsasani, or custom Neighbor |
| `arrowpetit.redeem_codes` | `RedeemCodesAction` | `agent/action/claim_tasks.py` | Standard | Redeems built-in launch codes and user-supplied gift codes |
| `arrowpetit.coastal_fishing` | `CoastalFishingAction` | `agent/action/coastal_fishing.py` | Standard | Coastal patrol sprint, coastline segmentation, smooth 180-deg turn, `M`-map return to sea, and fishing (supports `patrol_only: true` via `ArrowPetit_CoastalPatrolTest`) |
| `arrowpetit.bazaar_bridge_fishing` | `BazaarBridgeFishingAction` | `agent/action/bazaar_bridge_fishing.py` | Standard | Galactic Bazaar H-bridge patrol fishing with player-competition avoidance |
| `arrowpetit.next.cooking_inventory_scan` | `CookingInventoryScanAction` | `agent/next/wiring/cooking_inventory_scan.py` | Standard | Refactored experimental task: opens All in Free Cook, reads each ingredient's type, stars and count page by page, and saves them to the account's cooking record; selects a stack it does not recognize to read its name and takes it out of the tray again, without using ingredients or cooking |
| `arrowpetit.next.cooking_recipe_scan` | `CookingRecipeScanAction` | `agent/next/wiring/cooking_recipe_scan.py` | Standard | Refactored experimental task: opens the four recipe tabs, names dishes from their card pictures (checking one card first), reads proficiency, and saves them to the account's cooking record without cooking |
| `arrowpetit.next.auto_cook` | `AutoCookNextAction` | `agent/next/wiring/cooking_auto_cook.py` | Standard | Auto-Cooking (`ArrowPetit_AutoCook`): cooks the selected dish or a recipe list in turn, splits the portions into rounds or stops after a number of rounds, can put chosen ingredients into slots, and checks the quality range before cooking |
| `arrowpetit.next.value_cook` | `ValueCookNextAction` | `agent/next/wiring/cooking_value_cook.py` | Standard | Best-Value Cooking (`ArrowPetit_ValueCook`): reads the ingredients the selected Perfect dish can use, cooks the combinations whose sale price gains the most from rounding first, and moves on when an ingredient runs out; can also only write the plan |
| `arrowpetit.next.album_scan` | `AlbumScanAction` | `agent/next/wiring/album_scan.py` | Standard | Used by **Sync Album** in the client: from the Omnidex home page, pages through the creature, plant, dish, furniture and outfit tabs, reads the names of collected items, and writes them to `cache/album-sync.json`; it only looks and scrolls |
| `arrowpetit.next.bag_scan` | `BagScanAction` | `agent/next/wiring/bag_scan.py` | Standard | Used by **Scan Backpack** in the client: opens the backpack, pages through the chosen tabs (`tabs`: `consumables`, `planting`, `creatures`, `clothing`, `furniture`, `others`), names items by the icons of the optional icon pack or those the client downloaded and by the pictures earlier scans kept, furniture and clothing also by their order, selects the ones left to read their names in the details, reads the number in the corner and a creature's stars, and writes them to `cache/bag-scan.json`; it only looks, scrolls, and selects items |
| `arrowpetit.exploration` | `ExplorationAction` | `agent/action/exploration.py` | Standard | Resident Assist background loop driving all 11 exploration helpers |
| `arrowpetit.feature_settings` | `FeatureSettingsAction` | `agent/action/daily_config.py` | Telemetry-silent | No-op carrier action storing `pipeline_override` settings on `ArrowPetit_FocusLost`, `ArrowPetit_DisplayProfile`, `ArrowPetit_MouseMotion`, and `ArrowPetit_Assist_*` |
| `arrowpetit.daily_module` | `DailyModuleAction` | `agent/action/daily_tasks.py` | Standard | Dispatches single `[daily]` placeholder modules (`crop_market`, `galactic_bazaar`) |
| `arrowpetit.shop_item_scan` | `ShopItemScanAction` | `agent/action/shop_item_scan.py` | Standard | Runs the Glenn's Goods item-scan key pipeline, including title/item OCR and aggregator publishing |
| `arrowpetit.game_key` | `GameKeyAction` | `agent/action/game_key.py` | Telemetry-silent | Resolves and sends configured logical game key actions |
| `PressConfiguredKeyAction` | `PressConfiguredKeyAction` | `agent/action/game_key.py` | Telemetry-silent | Sends the key configured on `ArrowPetit_Key_*` nodes in `game_keys.json` |
| `LogMessageAction` | `LogMessageAction` | `agent/action/daily_config.py` | Telemetry-silent | Writes `message` to `message_log` via `ArrowPetit_Daily_Message` |
| `DailyRoutineAction` | `DailyRoutineAction` | `agent/action/daily_tasks.py` | `stop_on_failure=True` | Orchestrator for the `[daily]` development placeholder (`ArrowPetit_DailyRoutine`) |
| `InspectUIAction` | `InspectUIAction` | `agent/action/daily_tasks.py` | Telemetry-silent | Captures tagged UI frames and OCR dumps for `inspect_daily_ui` (`developer` group) |

> [!NOTE]
> `agent/registration.py` also lists `"arrowpetit.daily_config"` in `_TELEMETRY_SILENT_ACTIONS` alongside `LogMessageAction`, `InspectUIAction`, `PressConfiguredKeyAction`, `arrowpetit.feature_settings`, and `arrowpetit.game_key` as reserved silent names. `arrowpetit.shop_item_scan` is a user-facing task and is not telemetry-silent.

### Custom Recognition (`arrowpetit.ui_template`)

`UITemplateRecognition` (`agent/recognition/ui_template.py`) performs brightness-thresholded or HSV color-filtered template matching via `cv2.matchTemplate(..., cv2.TM_CCORR_NORMED)` against assets inside `resource/image/`.

| Parameter | Type | Default | Constraints & Behavior |
| --- | --- | --- | --- |
| `roi` | `[int, int, int, int]` | Full frame | `[x, y, width, height]`; must stay within frame bounds |
| `template` | `string \| string[]` | Required | Relative path(s) inside `resource/image/` (path traversal outside `resource/image/` is rejected) |
| `threshold` | `float \| float[]` | `0.8` | Match threshold in `[0, 1]`; scalar expands to match `template` list length |
| `gray_limit` | `[int, int]` | `[210, 255]` | Binary grayscale threshold `[low, high]` (`0 <= low < high <= 255`) used when `color` is omitted |
| `color` | `[[int,int,int], [int,int,int]]` | `null` | Optional HSV bounds `[[h_low, s_low, v_low], [h_high, s_high, v_high]]` within `(180, 255, 255)` |
| `mask` | `boolean` | `false` | Uses the template PNG alpha channel as a `matchTemplate` mask |

On match, `analyze()` returns `CustomRecognition.AnalyzeResult(box=[x, y, w, h], detail={"score": ..., "template": ..., "method": 3, ...})`.

## ONNX Model Manifest & Lock Verification

`resource/model/` contains seven files across four subdirectories (all six ONNX models use Opset >= 13 and FP16-B weight storage produced by `scripts/optimize_onnx_models.py`, keeping FP32 compute and I/O):

| Path | Size (Bytes) | Runtime Engine | Role |
| --- | --- | --- | --- |
| `resource/model/ocr/det.onnx` | `5,000,578` | MaaFramework ONNX Runtime | PP-OCRv6 small text box detection |
| `resource/model/ocr/rec.onnx` | `10,627,354` | MaaFramework ONNX Runtime | PP-OCRv6 small text line recognition |
| `resource/model/ocr/keys.txt` | `93,655` | MaaFramework ONNX Runtime | PP-OCRv6 character vocabulary |
| `resource/model/fish/fish_det.onnx` | `6,390,551` | `agent/ort_ctypes.py` (`cv2.dnn` fallback) | Fish shadow bounding-box and golden-rim detection |
| `resource/model/coastal/coastal_seg.onnx` | `3,869,965` | `agent/ort_ctypes.py` (`cv2.dnn` fallback) | Walkable shoreline vs water segmentation for coastal patrol |
| `resource/model/coastal/reticle_cls.onnx` | `114,742` | `agent/coastal_ai.py` (`ort_ctypes` / `cv2.dnn`) | Cast landing reticle classification |
| `resource/model/inland/inland_seg.onnx` | `3,829,480` | `agent/inland_ai.py` (`ort_ctypes` / `cv2.dnn`) | Four-class inland water, white-line route, and tilled-soil segmentation |

### `build/resource-models.lock.json`

The three PP-OCRv6 small files from `MaaXYZ/MaaCommonAssets` (`OCR/ppocr_v6/small`, revision `dabcd4681ac990dc4361de26416d986abd80e4aa`, MIT / Apache-2.0; both `.onnx` files converted to FP16-B via `scripts/optimize_onnx_models.py`) are pinned by exact byte size and SHA-256 in `build/resource-models.lock.json`:

- `resource/model/ocr/det.onnx`: `d5608df1f49e7bce2373266127c0171cfb55bcd97d2937ef46db17eeabf5c2f6`
- `resource/model/ocr/keys.txt`: `769e7fa79bb297b5f18d8dbd149e364a45bc61f2b3f574e5ea836f0b261c23a6`
- `resource/model/ocr/rec.onnx`: `3095a0b67a50723faaa977eda5694e1c560fa472d3f4972787dff6943986fdd9`

`python scripts/release.py check` verifies both `st_size` and `sha256` of every entry in `build/resource-models.lock.json` before allowing a build or CI pass. Updating any OCR asset requires updating `build/resource-models.lock.json` and license notices in `THIRD_PARTY_NOTICES.md` in the same commit.
