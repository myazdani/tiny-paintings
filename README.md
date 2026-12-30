# Tiny Paintings

How few learned numbers does it take to paint an image from coordinates alone?

Codex proposes a network, PyTorch fits it, and an independent NumPy process reconstructs the entire image from a compressed package. Two leaderboards reward fewer parameters and fewer bytes. The winner paints the image again, one neuron at a time.

## Eight-hour Crossing run

[Open the interactive report](https://myazdani.github.io/tiny-paintings/results/crossing-8h/reveal/) to compare the target and reconstructions, step through the first layer and inspect both architectures.

The [saved run](results/crossing-8h) includes the reference and 48 completed challengers. [Trial 45](results/crossing-8h/0045/result.json) met both quality thresholds with **456 parameters**, down from 3,363. [Trial 23](results/crossing-8h/0023/result.json) set the **1,795-byte** confirmed record. Its smallest passing [package](results/crossing-8h/best-bytes.tp) is 1,782 bytes.

![Parameter records over eight hours](results/crossing-8h/progress.png)

[Compare reconstructions](results/crossing-8h/contact.png) · [Watch the reveal](results/crossing-8h/reveal/reveal.mp4) · [View the leaderboard](results/crossing-8h/leaderboard.json)

## Overnight on macOS

Use Python 3.12 and an authenticated Codex CLI (`codex login status`). From the cloned repository, plug in power and leave the lid open.

```bash
caffeinate -i bash run.sh search --minutes 480
```

The launcher creates a local virtual environment and installs dependencies on first use. The eight-hour clock starts after setup and includes three reference fits, Codex calls, training, scoring and confirmations. Final chart and video export can run briefly after the deadline. Apple Silicon uses MPS when available. Add `--device cpu` to force CPU. On Intel use Python 3.10–3.12. If needed, install Python with `brew install python@3.12`.

The default subject is **Crossing**, an original geometric benchmark generated locally. To use a painting instead, run this alternative command with a local image you have permission to use.

```bash
caffeinate -i bash run.sh search --minutes 480 --image "$HOME/Pictures/painting.jpg" --out runs/painting
```

Each output directory is one frozen benchmark. Repeating search continues that directory for another budget. Use a fresh directory for a new target or training cap. Keep the same --out on subsequent commands. No automatic Git commits or pushes. Runs and inputs are ignored. Codex calls use your configured account and quota. The prompt contains numeric results and proposals. The harness supplies no image to Codex.

## Watch and resume

```bash
open runs/main/progress.png
open runs/main/reveal/index.html
caffeinate -i bash run.sh resume --minutes 480
```

Charts refresh after each completed proposal. Videos and the standalone HTML report are built at exit or on Ctrl-C after the baseline. The report opens with the completed painting. Choose **Start at 0**, then use **Next**, **Previous** or the slider to change one first-layer neuron at a time. An interrupted seed is rerun from scratch. Completed seeds and saved proposals survive. Resume adds the requested time. A lock prevents competing writers. If the agent or trainer fails three times consecutively, inspect the numbered directories for codex.log, answer.txt, train.log and result.json before resuming.

| Command | Purpose |
| --- | --- |
| `bash run.sh pilot` | Quick 96 px CPU or MPS pipeline test with fixed controls, no Codex calls, separate runs/pilot |
| `bash run.sh report` | Rebuild the charts, leaderboard and interactive report from saved results without encoding videos |
| `bash run.sh render` | Recheck both winning packages and export the native reveal and record evolution |
| `bash run.sh render --greedy` | Export a second cut that picks the next neuron by full-image MSE, with quadratic cost in width |
| `.venv/bin/python -m unittest -v` | Test byte decoding, gating, confirmation, deadlines, cached seeds and the CLI contract with a stub |

### Example progress chart

![Low resolution pipeline check](examples/progress.png)

This is a real one-second-per-seed CPU smoke test with two fixed controls. It tests reporting and produces a deliberately weak reference. Do not use its reductions as research findings.

## How the experiment works

1. The target is frozen as an RGB PNG with a 512-pixel long side. The reference has four 32-unit ReLU layers, RGB output, 3,363 scalars and five minutes per seed. Inspect contact.png to judge whether the reference captures the forms you care about. Use --seconds to change the per-seed cap for a fresh run.
2. The median full-image PSNR minus 0.25 dB and median RGB SSIM minus 0.005 define fixed floors. Both must pass on the same decoded image. There is no held-out split in single-image compression.
3. Each Codex call sees the record history and recent failures. It returns a hypothesis and a bounded JSON configuration. It can vary depth, widths, nonlinearity, sine frequency, Fourier bands, storage precision, loss, learning rate, batch size and decay. The runner never executes generated Python. To expand the search space, extend train.py, decoder.py, validation, counting and proposal.md, then start a fresh benchmark. This design replaces the worktree and unrestricted code-editing idea in the original [research brief](program.md).
4. Trial zero defines the benchmark. Every challenger starts with seed 0. A promising result triggers seeds 1 and 2. Records require two passing seeds out of three. If baseline medians split across metrics and only one seed passes both, the baseline is marked reference-only. Noncompetitive trials can stop after screening. A smaller model can therefore be missed if seed 0 is unlucky.
5. Count weights and biases, plus one scale per int8 tensor. Fixed Fourier features have no learned parameters. Count exact zlib package bytes including decoder source, configuration, scales and weights, excluding Python and NumPy. The byte record is the second-smallest passing package so that two seeds support it. The exported artifact is the smallest passing one. Equal parameter counts break ties by confirmed bytes.
6. Each proposal gets a numbered directory. Its result.json is the atomic ledger entry. benchmark.json stores the image and code hashes. Fits are time-based and step counts can vary across machines. The stored packages reproduce the scored output without retraining.

## Outputs under runs/main

- **progress.png**, **bytes.png**, **quality.png** and **contact.png** show the two record histories, all seed scores, the target, records and a near miss. Red crosses indicate errors.
- **leaderboard.json**, **best-params.tp** and **best-bytes.tp** contain the leaders and independently decodable packages.
- **reveal/index.html** embeds the images, architecture diagrams, parameter and byte savings, quality scores and manual neuron controls. The kept model is the parameter winner. The byte leader is reported separately.
- **reveal/reveal.mp4** and **reveal/*.png** start with a uniform image and activate one first-layer channel per step. The final PNG must exactly equal the scored reconstruction. The MP4 is a viewing copy.
- **evolution.mp4** shows parameter records in chronological order. **greedy/** holds the optional second reveal.

Decode a saved package to an RGB NumPy array with `.venv/bin/python decoder.py runs/main/best-params.tp output.npy`.

Inspired by [Lev Manovich](https://www.linkedin.com/feed/update/urn:li:activity:7543653572865933312/), [Cifaraki](https://github.com/anadim/cifaraki) and [autoresearch](https://github.com/karpathy/autoresearch).
