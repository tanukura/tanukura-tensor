# Bento drawer + Command Center integration

tanukura-tensor's status service (`serve-status`, 127.0.0.1:8765) is the only thing that
talks to the GB10 nodes. It keeps one persistent hidden `ssh … bash -s` per GB10 node (GPU temp,
util, power, memory every 3 s; `docker ps/inspect` every 5th tick), polls TensorFold
`/health` + `/metrics` on :8888, LM Studio :1234 and nvidia-smi on the local host, and serves one
JSON snapshot. Code Puppy only does a throttled (2 s), short-timeout (0.4 s) GET of it.

## What is where (tanukura-bento-suite, `src/tanukura_bento/code_puppy/`)
| file | role |
|---|---|
| `tensor_feed.py` (new) | stdlib client of /status + pure formatting: node rows, dots, °C/°F, meters, route/compile/guard/lease/cache/router/ready lines, Command Center state |
| `tensor_panel.py` (new) | the drawer's `tensor` section, built from tanukura-tui's `TimeSeriesTile`, `DataTableTile`, `GaugeTile`, `LogStreamTile`, `solve_bento_grid`, `composite_tile_canvas`, `apply_canvas_circle_pattern` (the same wave as the dashboard) |
| `tensor_command.py` (new) | `/t tensor [status|models|plan|swap|unload|temp c|f]`; shells out (hidden) to the tensor CLI in its own venv |
| `drawer_panels.py` | `DRAWER_PANELS += "tensor"`, `PANEL_CHORDS += ("alt-y", "tensor")` |
| `chat_tui.py` | drawer sections stack in `DRAWER_PANELS` order (tensor last, takes what is left) |
| `bento_editor.py` | adds the tensor section in `current_frame()`; `alt-c` toggles °C/°F while it is shown |
| `dashboard.py` | "3: GB10 node Telemetry" reads the tensor feed first (TEMP column, `c` = °C/°F); the old telemetry.db fallback only shows rows newer than 15 min |
| `commands.py` | dispatches `/t tensor`, help line |
| `tests/conftest.py` | `TANUKURA_TENSOR_STATUS_URL=off` for every test |

From tanukura-tui: `tanukura-tensor-addon install|uninstall|status` fetches and installs this repo.

## Keys
- `alt+y` show/hide the tensor section (`ctrl+y` is pax's redo).
- `alt+c` °C/°F (saved as `settings.tensor_temp_unit` in the bento config).
- Command Center: `3` GB10 node Telemetry, `c` °C/°F, `r` refresh.

## Dots
green = /health ok and /v1/models lists the deployed model · yellow = lease held (swap in
progress) or warming / model not listed yet · red = down / unreachable · grey = idle or
inactive member. TP2 members mirror their group. "node-tp2 ready: <model>" appears in the
drawer's log tile when a dot turns green.

## Environment
- `TANUKURA_TENSOR_STATUS_URL` (default `http://127.0.0.1:8765/status`, `off` disables).
- `TANUKURA_TENSOR_HOME` for `/t tensor` (default: a sibling `tanukura-tensor` checkout, else the add-on's clone in `%LOCALAPPDATA%/Tanukura/tanukura-tensor`).

Node names in the drawer come from discovery (hostname; `GB10 TP2` for a group; the local GPU under this machine's hostname), never from target ids.
