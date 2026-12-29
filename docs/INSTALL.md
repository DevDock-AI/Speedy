# Install Speedy

> **Speedy 0.8.1:** its releases have no installer for the app or the Terminal, and `speedy launch` cannot download an engine ("The engine could not be installed").
> Install and start models with `./setup.sh` in the source folder (Windows: `START-HERE.bat`); `speedy` is `bin/speedy` there.

This page is for anyone installing or updating Speedy (version 0.2.5). Use the **desktop app** for a graphical
interface, or the **Terminal** for `speedy launch` and coding tools. Both use released engine packages. A normal
install does not need a source checkout or a startup `.bat` file.

## Quick start

| I want | Do this |
| --- | --- |
| Speedy on Linux or a Mac | `git clone https://github.com/DevDock-AI/Speedy.git speedy && cd speedy`, then `./setup.sh` |
| Speedy on Windows | Unpack the *source code* zip of the [latest release](https://github.com/DevDock-AI/Speedy/releases/latest), then run `START-HERE.bat` |
| DeepSeek V4.1-Flash | `./setup.sh --family deepseek41` ([model page](MODELS.md#deepseek-v41-flash)) |

[Requirements](#what-you-need) · [Desktop app](#the-app) · [Terminal](#the-terminal) ·
[Update](#updating) · [Files and folders](#where-things-are-stored) · [Build from source](SOURCE_INSTALL.md)

## What you need

| Computer | Guide |
| --- | --- |
| Windows 10/11 or Linux x86-64 with an NVIDIA RTX GPU | Use the app or the Terminal. The engine for your card is downloaded for you. [Older NVIDIA cards](OLDER_GPUS.md) use the CUDA 12 engine. DeepSeek V4.1-Flash runs on RTX 30, 40 and 50 cards in the app and the Terminal. |
| Windows or Linux x86-64 with a supported AMD Radeon | [AMD guide](AMD_HIP.md), including the card-to-package table. DeepSeek V4.1-Flash runs on the Radeon AI PRO R9700 under Linux, in the app and the Terminal. |
| Linux x86-64 with Intel Arc | [Intel Arc guide](INTEL_ARC.md); install the driver/compute runtime and check model preparation requirements |
| Apple Silicon Mac, macOS 15 or newer | [Mac guide](MAC.md). Intel Macs are not supported by the Mac package. |
| AMD Ryzen AI Max / Strix Halo | [Strix Halo guide](STRIX_HALO.md) |
| NVIDIA DGX Spark (Linux ARM64) | [DGX Spark guide](DGX_SPARK_LINUX.md). Use the Terminal; there is no desktop app for ARM64 Linux. |

Memory and disk needs depend on the **model, quantization, context and enabled features**. Check
[which model fits](MODELS.md#pick-by-memory); download size is not the same as RAM use. Unified memory counts once.
Use an SSD and leave room for helper files and model preparation. The Terminal's `--plan` prints what is missing.

Install a graphics driver that supports the package you choose. CUDA 13 packages require NVIDIA driver 580 or newer;
older NVIDIA cards use CUDA 12. AMD and Intel requirements are in their guides. Packaged GPU runtimes do not replace
hardware drivers. Models and updates need an internet connection to download.

## The app

Our releases have no installer for the desktop app. The server that setup starts has a chat page of its own at `http://127.0.0.1:8080`.

The first launch can take time to check and prepare large model files. Watch its progress and logs; there is no fixed
startup time for every model or computer. Closing the desktop app stops its managed engine.

The provider order recommended here is **ISTA-DASLab, Unsloth, Gyro, then others**, when a compatible pack fits.
Current app recommendations can differ; choose the model explicitly when you want a particular provider.

## The Terminal

It is in the source folder:

```sh
git clone https://github.com/DevDock-AI/Speedy.git speedy && cd speedy
bin/speedy --version
```

Use the address printed by Speedy; the default local endpoint is `http://127.0.0.1:8080`.
The Terminal opens a browser only when you add `--open`.

For a script or AI agent:

```sh
./setup.sh --family qwen4 --yes --dry-run
./setup.sh --family qwen4 --yes
./setup.sh --port 8080
```

If a model is already running with different settings, add `--restart` to replace that run; `--yes` alone does not
restart it. A restart interrupts current answers. See [all launch options](TERMINAL_LAUNCH.md),
[advanced Terminal commands](TERMINAL.md), and [agent setup](AI_SETUP.md).

## Updating

Stop the model first, then:

```sh
git pull && ./setup.sh --update
```

Windows: unpack the source code zip of the new release over the folder, then run `UPDATE.bat`.

Use `speedy components rollback` to return to the previous engine. See [update details](../packaging/UPDATES.md).
Source checkouts have a [separate update workflow](SOURCE_INSTALL.md#updating).

## Where things are stored

| Item | Default location |
| --- | --- |
| Desktop chats and host state | `~/.strata` (or `SPEEDY_HOME`) |
| Engine components, Windows | `%LOCALAPPDATA%\Speedy\components` |
| Engine components, Linux / Mac | `$XDG_DATA_HOME/speedy/components`, normally `~/.local/share/speedy/components` |
| Terminal files | The `terminal` folder beside `components`; the installer prints the exact path |
| Models | The folder chosen in the app or launch screens; an existing model library is reused |

The desktop app normally proposes `Documents/Speedy/Models` for a new library. The Terminal discovers saved
folders from earlier installs. Use the path shown by the app or `speedy models list`, not an assumed folder name.
`--data-dir` changes where new downloads go; it does not move existing models unless you add `--move-data`.
See [model discovery](TERMINAL_LAUNCH.md#models-you-already-have).

## More options

- [Docker](DOCKER.md)
- [Build or run from a source checkout](SOURCE_INSTALL.md)
- [Multiple GPUs](MULTI_GPU.md)
- [Troubleshooting and logs](TROUBLESHOOTING.md)
- [Model compatibility](MODELS.md)
