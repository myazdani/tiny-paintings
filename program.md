# Tiny Paintings

> Original design brief. See README.md for the implemented interface and experimental controls. Codex proposes validated configurations instead of editing executable code.

## Assignment for Codex

Find the smallest neural network you can that paints one specified image from coordinates alone, at the visual quality of a 3,363-parameter reference model. Then reveal the painting one neuron at a time. Build a reproducible experiment harness first. Use it to run a short pilot before starting any overnight search.

The central question is how much of the reference network can disappear before the painting visibly changes. Report the smallest verified model found within the budget. A global minimum is unknown.

## Freeze the benchmark

Use a supplied painting or an openly reusable reproduction with documented provenance. A geometric abstract painting is a useful first subject. If no painting is available, test the pipeline on a generated geometric fixture and clearly separate those tests from painting results.

1. Convert to sRGB, composite alpha on white, preserve aspect ratio, and resize the long side to 512 pixels with Lanczos. Save a lossless RGB target, source credit, preprocessing settings and SHA-256. Never change the target during a run.
2. Map pixel centers to [-1,1] on each axis. Fit RGB in [0,1]. This is single-image compression. All pixels may be used for training. Measure the entire image after decoding, clipping and rounding to 8-bit RGB.
3. Start with a fully connected 2 → 32 → 32 → 32 → 32 → 3 model with biases, ReLU hidden units and a linear output. Assert 3,363 scalars. Train with Adam, sampled pixels and MSE. Start at learning rate 0.001 and batch size 4096. Record exact settings and device.
4. Run seeds 0, 1 and 2 for the same training budget. Freeze the median PSNR and median SSIM as references. Use RGB PSNR with peak 255 and scikit-image SSIM with channel_axis=-1, data_range=255 and win_size=7. Save a reference contact sheet. If the baseline misses major forms, flag it before committing overnight compute.
5. A render qualifies only if PSNR ≥ reference PSNR − 0.25 dB and SSIM ≥ reference SSIM − 0.005. These are starting tolerances. Freeze them before search. Never trade a failed threshold for a smaller model.

## Two records worth keeping

**Primary record — fewest parameters.** Count all independent stored model scalars, including biases, learned feature frequencies, scales, embeddings and image-specific constants. Count tied values once. Count dense zeros unless actually pruned. Use a fixed catalog of allowed operations and a canonical model description. Record sparsity indices and topology in the byte score. Break ties by bytes, then SSIM.

**Secondary record — fewest bytes.** Measure the exact length of a deterministic compressed package containing inference source, architecture, all weights, decoding metadata and any required image-specific data. Freeze the runtime, allowed dependencies and compression settings. Exclude training code and the generic animation player. Include custom feature generators and decoders. Report model-only bytes too. Quantization can win this track without changing the parameter count.

Require a clean offline process to render from the package alone using a fixed runtime and coordinates. Score that render. Disallow access to target pixels, cached outputs, raster or vector copies, lookup images, external assets and hidden image-specific code. All coordinate paths must pass through the gated first hidden layer. Audit each record for shortcuts.

## Build the harness

Provide a pinned environment, README, tests and a single command for each of pilot, search, resume, report and render. Support CPU and Apple Silicon MPS with a CPU evaluation path. Implement these interfaces or document the equivalent.

    python run.py pilot --image painting.png
    python run.py search --minutes 480 --agent codex
    python run.py resume --minutes 480 --agent codex
    python run.py report
    python run.py render --trial best-params

Keep the evaluator, packaging rules, timer, target, baseline and chart generator fixed. Let Codex edit only candidate definitions and training code. Use an isolated Git worktree per proposal. Keep trial artifacts and the append-only ledger outside disposable worktrees. Never reset unrelated work. Save candidate source and commit IDs, including rejected trials.

Pilot the baseline, a narrower model, a quantized model and an intentionally invalid decoder. Verify that the last one is rejected. Test interruption and resume. Do not launch the eight-hour run as part of setup.

## Autonomous search loop

Use a five-minute training cap per seed on one fixed device, including optimization and any fine-tuning. Record evaluation and agent overhead separately. Enforce a total elapsed-time deadline including confirmations. If necessary shorten the per-seed cap for the pilot and rerun the reference under the production cap.

1. Read the current records, recent failures and size–quality frontier. Write one falsifiable hypothesis and a short chart label before coding.
2. Branch from a promising prior trial. Change one idea at a time initially. Run seed 0. Reject invalid, timed-out or nonfinite outputs and log why.
3. If it passes both floors and could beat either record, repeat with seeds 1 and 2. Require at least two of three seeds to pass both floors together. Rank by the median size across the three runs, requiring fixed parameter count for each architecture. For the byte record require two passing packages at or below the claimed size. Publish a passing package that supports the reported record.
4. Promote verified improvements independently in each track. Keep near misses for analysis. When a smaller model fails, try recovering quality before shrinking again.
5. Append the result, refresh both plots and atomically checkpoint state. Continue until the deadline or manual stop. Resume pending confirmations first. Never count an incomplete confirmation as a win.

Log trial number, parent, hypothesis, commit, configuration, seeds, device, elapsed seconds, parameters, package bytes, PSNR, SSIM, both record flags, status, rejection reason and artifact paths. Preserve per-seed values. Record one chart point per proposal.

## First experiments

- Sweep hidden width at fixed depth, then depth at similar parameter counts. Try a wide first layer and narrow later layers to retain many reveal steps.
- Compare ReLU with sine activations and small Fourier feature banks. Charge learned frequencies to the model. Check whether sharper edges introduce ringing.
- Try structured pruning followed by fine-tuning, low-rank layers and repeated layers with shared weights. Charge every stored factor.
- Try residual-based pixel sampling and coarse-to-fine training. Keep full-image evaluation identical.
- For byte savings, compare float16, int8 and lower-bit quantization with retraining. Include scales and packing overhead. Always score the unpacked model.

## Progress figures

Regenerate progress.png from the ledger after every trial. Follow the visual grammar of Karpathy’s [progress chart](https://github.com/karpathy/autoresearch/blob/master/progress.png).

- Horizontal axis is proposal number, including failed attempts. Vertical axis is parameter count, lower is better. Start with the reference at trial zero.
- Use faint gray dots for qualifying non-records, hollow orange marks for quality failures, and green dots joined by a descending step line for confirmed records. Label green dots with the actual innovation. Put crashes and pending trials in a separate strip. Never plot a crash as zero.
- Title the figure with the painting, trial count, number of improvements and best confirmed size. Print both quality floors. Show the verified percentage reduction from 3,363.
- Generate bytes.png independently for compressed package bytes. Add a size–quality scatter plot with the passing region marked and a contact sheet showing the target, reference, every major record and one instructive failure. Do not fabricate progress before trials exist.

## Animate the winning network

Load the published parameter winner with frozen weights. For first-layer activations h of width W, render each frame by evaluating the whole network with h multiplied by a binary mask. Start with all gates off. Enable exactly one additional neuron per step until all W are active. Use native index order first. Save W+1 lossless frames. No retraining, image blending or crossfades.

Verify that frame zero is spatially uniform and the final frame is pixel-identical to the scored reconstruction. Intermediate frames may get worse. Export a silent MP4 with a one-second opening hold, roughly eight seconds of reveals and a two-second final hold. Provide a standalone HTML scrubber showing active neurons, total neurons and current PSNR. Keep a clean art-only display option.

As a second cut, greedily enable the remaining neuron that most reduces full-image MSE at each step, breaking ties by index. If all choices worsen MSE, take the least harmful one. Save the order as presentation metadata. Compare both sequences with the same final model. If the smallest model has too few steps for an interesting reveal, also animate a qualifying wider model and label it separately.

## Finish

Rebuild the figures solely from the ledger. Independently decode both winners and rerun metric and animation checks. Summarize the actual budget, reference, quality floors, best sizes, reductions, strongest intervention, failed ideas and visual compromises. Include exact reproduction commands. If nothing smaller passes, report that result and show the reference animation.

### Inspiration

- [Lev Manovich’s neuron reveal](https://www.linkedin.com/feed/update/urn:li:activity:7543653572865933312/)
- [Cifaraki’s code-plus-weights objective](https://github.com/anadim/cifaraki)
- [Karpathy’s autonomous experiment loop](https://github.com/karpathy/autoresearch/blob/master/program.md)
