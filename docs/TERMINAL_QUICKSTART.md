# Terminal quick start

This page is for people who already have a model and want to read a running server, rerun it from a saved profile, or measure it.
To set up and serve a new model, use [`speedy launch`](TERMINAL_LAUNCH.md).

The commands use the `speedy` command from the [Terminal install](INSTALL.md#the-terminal), which carries its own Python.
In a source checkout, type `python speedy.py` in place of `speedy`, from the repository root. These commands read, prepare
and rerun a model you already have; they do not download one. All options, permissions and limits are in [TERMINAL.md](TERMINAL.md).

## Read a running server

With Speedy already serving locally, get one machine-readable snapshot:

```sh
speedy status --url http://127.0.0.1:8080 --json
```

The interactive monitor comes with the installed Terminal. Open the one-screen Overview:

```sh
speedy monitor --url http://127.0.0.1:8080
```

The Overview puts serving state, prompt and answer speed, batch/queue pressure, four selected GPU rows, requests and activity on one screen. Press `1`–`7` for the views (`7` is Connect), `Space` to freeze the display, `r` to refresh, and `q` to detach. Detach leaves the server running. On a machine without a terminal, use `status --json` or `monitor --once --json`.

For a remote server, use HTTPS or a local SSH tunnel. A saved connection stores only the credential environment variable's **name**:

```sh
speedy connection create work --url https://example.invalid --credential-env SPEEDY_TELEMETRY_KEY
speedy monitor --connection work
```

Set `SPEEDY_TELEMETRY_KEY` in the environment before connecting. Replace `example.invalid` with your own server root. The monitor client never needs a management credential.

## Prepare and rerun a local model

Use the run config written by setup. Start by reviewing its components and effective launch; neither command starts an engine:

```sh
speedy doctor --profile /absolute/path/to/strata-model.json --components --output json
speedy serve --profile /absolute/path/to/strata-model.json --plan --output json
```

For repeatable local management, create a named profile from that config. Review changes before saving them:

```sh
speedy profile create four-gpu --from-config /absolute/path/to/strata-model.json
speedy profile set four-gpu parallel=8 batch_groups=auto max_queue=32 queue_timeout=15 batch_telemetry=true --plan
speedy profile set four-gpu parallel=8 batch_groups=auto max_queue=32 queue_timeout=15 batch_telemetry=true
speedy profile show four-gpu --effective --output json
speedy runtime start --profile four-gpu --plan --output json
speedy runtime start --profile four-gpu
speedy runtime verify --profile four-gpu --output json
```

Choose slot and queue settings for the actual model and card memory. A requested `parallel=8` does not prove the engine loaded eight effective slots. Check the reported values after start. To change a running profile, save the edit, review the restart, then execute it:

```sh
speedy profile set four-gpu parallel=4 --plan
speedy profile set four-gpu parallel=4
speedy runtime restart --profile four-gpu --plan --output json
speedy runtime restart --profile four-gpu
```

The restart is an explicit operation. `profile set` alone does not restart or retune a running model. `runtime stop --profile four-gpu` stops only the owned instance; `q` in Monitor does not. The desktop app starts its models through the same runtime host on every system.

## Check cards, calibrate and benchmark

Read installed components without launching the engine. The `--live` forms also probe host GPUs:

```sh
speedy components verify --profile four-gpu --output json
speedy doctor --profile four-gpu --live --output json
```

Calibration is separate from serving. Review the plan and measure a decode sweep only when the selected devices are available for exclusive use. Measuring writes a report but does not apply settings:

```sh
speedy engine calibrate --profile four-gpu --plan --output json
speedy engine calibrate --profile four-gpu --measure --exclusive --out /absolute/path/to/calibration.json
speedy engine calibrate --profile four-gpu --review-result /absolute/path/to/calibration.json --output json
```

After reviewing the report, applying and rolling back remain separate explicit actions. Both require exclusive device access:

```sh
speedy engine calibrate --profile four-gpu --apply-result /absolute/path/to/calibration.json --exclusive
speedy engine calibrate --profile four-gpu --review-rollback /absolute/path/to/calibration.json --output json
speedy engine calibrate --profile four-gpu --rollback-result /absolute/path/to/calibration.json --exclusive
```

Check the candidate report and owner state before either action. The full preconditions and rollback behavior are in [TERMINAL.md](TERMINAL.md).

After the model is loaded, save an explicit serving benchmark report:

```sh
speedy bench run --profile four-gpu --suite serving-smoke --concurrency 4 --out /absolute/path/to/new-bench-report
```

The benchmark writes into a new output directory and does not publish its result. Synthetic screenshots and local fake-engine tests do not establish performance on a four-card host. Capture the exact GPU generation, model, driver and workload before comparing real runs.
