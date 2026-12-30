import base64, io, json, shutil, subprocess, sys, time
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from decoder import unpack
from research import best, read, save, scores, decode, qualifies


def directory(root, r):
    return root / f"{r['id']:04d}"


def image(root, r):
    return Image.open(directory(root, r) / f"{r['seed']}.png")


def rows_at(root):
    return [read(f) for f in sorted(root.glob("[0-9]*/result.json"))]


def plots(root, rows):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {"text.parse_math": False, "axes.spines.top": False, "axes.spines.right": False}
    )
    f = rows[0]["floors"]
    for k, name, label in [
        ("params", "progress", "Parameters"),
        ("bytes", "bytes", "Package bytes"),
    ]:
        fig, ax = plt.subplots(figsize=(12, 5), layout="constrained")
        records = [r for r in rows if k in r["records"]]
        for status, color, desc in [
            ("other", "#bbbfc1", "Other"),
            ("quality", "#de8024", "Below quality floor"),
        ]:
            group = [
                r
                for r in rows
                if k in r
                and k not in r["records"]
                and (r["status"] == "quality") == (status == "quality")
            ]
            ax.scatter(
                [r["id"] for r in group],
                [r[k] for r in group],
                s=20,
                edgecolors=color,
                facecolors="none" if status == "quality" else color,
                label=desc,
            )
        x = [r["id"] for r in records]
        y = [r[k] for r in records]
        ax.step(x + [len(rows) - 1], y + [y[-1]], where="post", color="#178461", lw=1.3)
        ax.scatter(x, y, color="#178461", s=30, label="Record")
        for r in records:
            ax.annotate(
                r["label"][:23],
                (r["id"], r[k]),
                xytext=(3, 6),
                textcoords="offset points",
                rotation=28,
                fontsize=8,
                color="#126647",
            )
        for r in rows:
            if r["status"] == "failed":
                ax.plot(r["id"], 0.01, "rx", transform=ax.get_xaxis_transform())
        ax.margins(x=0.15, y=0.35)
        from matplotlib.ticker import MaxNLocator

        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_xlim(-0.4, len(rows) + max(0.4, len(rows) * 0.1))
        ax.set(xlabel="Experiment", ylabel=label + "  (lower is better)")
        ax.set_title(
            f"{read(root/'benchmark.json')['title']}   /   {len(rows)-1} trials   /   {len(records)-1} improvements   /   best {y[-1]:,}  ({1-y[-1]/y[0]:.1%} smaller)\nPSNR ≥ {f['psnr']:.2f} dB    SSIM ≥ {f['ssim']:.4f}",
            loc="left",
            pad=16,
        )
        ax.legend(loc="upper right", frameon=False)
        ax.grid(axis="y", alpha=0.18)
        fig.savefig(root / (name + ".png"), dpi=130)
        plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for ax, k in zip(axes, f):
        for r in rows:
            for s in r.get("seeds", []):
                ax.scatter(
                    r["params"],
                    s[k],
                    color="#178461" if qualifies(s, f) else "#de8024",
                    s=14,
                )
        ax.axhline(f[k], ls="--", color="gray")
        ax.axhspan(f[k], ax.get_ylim()[1], color="#178461", alpha=0.08)
        ax.set(xlabel="Parameters", ylabel=k.upper())
    fig.savefig(root / "quality.png")
    plt.close(fig)
    entries = [("Target", Image.open(root / "target.png"))] + [
        (f"#{r['id']}   {r['params']} params", image(root, r))
        for r in rows
        if r["records"]
    ]
    misses = [r for r in rows if r["status"] == "quality"]
    if misses:
        miss = max(misses, key=lambda r: r["seeds"][0]["psnr"])
        entries.append((f"Miss #{miss['id']}", image(root, miss)))
    sheet = Image.new(
        "RGB", (244 * min(len(entries), 4), 264 * ((len(entries) + 3) // 4)), "#f6f4ef"
    )
    for i, (label, im) in enumerate(entries):
        im.thumbnail((228, 228))
        x, y = (i % 4) * 244, (i // 4) * 264
        sheet.paste(im, (x + (244 - im.width) // 2, y + 8))
        ImageDraw.Draw(sheet).text((x + 8, y + 240), label, fill="black")
    sheet.save(root / "contact.png")
    for k in ["params", "bytes"]:
        r = best(rows, k)
        shutil.copyfile(directory(root, r) / f"{r['seed']}.tp", root / f"best-{k}.tp")
    save(root / "leaderboard.json", {k: best(rows, k) for k in ["params", "bytes"]})


def video(paths, dest):
    import imageio_ffmpeg

    cmd = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-loglevel",
        "error",
        "-y",
        "-f",
        "image2pipe",
        "-framerate",
        "24",
        "-vcodec",
        "png",
        "-i",
        "-",
        "-vf",
        "pad=ceil(iw/2)*2:ceil(ih/2)*2",
        "-pix_fmt",
        "yuv420p",
        "-c:v",
        "libx264",
        "-crf",
        "16",
        str(dest),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as p:
        for i, path in enumerate(paths):
            n = (
                24
                if i == 0
                else (
                    48 if i == len(paths) - 1 else max(1, round(192 / (len(paths) - 1)))
                )
            )
            p.stdin.write(path.read_bytes() * n)
    if p.returncode:
        raise RuntimeError("ffmpeg failed")


def render(root, rows, greedy=False, *, videos=True):
    ref = np.asarray(Image.open(root / "target.png"))
    for k in ("params", "bytes"):
        r = best(rows, k)
        blob = (root / f"best-{k}.tp").read_bytes()
        result = decode(blob, time.monotonic() + 60)
        if not np.array_equal(result, np.asarray(image(root, r))) or not qualifies(
            scores(ref, result), r["floors"]
        ):
            raise ValueError("verification failed")
    cfg, paint = unpack((root / "best-params.tp").read_bytes())
    out = root / ("greedy" if greedy else "reveal")
    out.mkdir(exist_ok=True)
    width = cfg["widths"][0]
    mask = np.zeros(width, "f")
    if videos:
        for stale in out.glob("[0-9][0-9][0-9].png"):
            stale.unlink()
    paths, frames, order = [], [], []
    for i in range(width + 1):
        if i:
            if greedy:

                def error(j):
                    trial = mask.copy()
                    trial[j] = 1
                    return np.mean((paint(trial).astype(float) - ref) ** 2)

                j = int(min(np.flatnonzero(mask == 0), key=error))
            else:
                j = i - 1
            mask[j] = 1
            order.append(j)
        a = paint(mask)
        if i == 0 and not (a == a[0, 0]).all():
            raise ValueError("nonuniform start")
        png = io.BytesIO()
        Image.fromarray(a).save(png, format="PNG")
        if videos:
            path = out / f"{i:03}.png"
            path.write_bytes(png.getvalue())
            paths.append(path)
        frames.append([
            round(scores(ref, a)["psnr"], 2),
            base64.b64encode(png.getvalue()).decode(),
        ])
    if not np.array_equal(a, np.asarray(image(root, best(rows, "params")))):
        raise ValueError("endpoint mismatch")
    write_report(root, out, rows, frames, order)
    if not videos:
        return
    save(out / "order.json", order)
    video(paths, out / "reveal.mp4")
    if not greedy:
        video(
            [
                directory(root, r) / f"{r['seed']}.png"
                for r in rows
                if "params" in r["records"]
            ],
            root / "evolution.mp4",
        )


def write_report(root, out, rows, frames, order):
    initial, final, compact = rows[0], best(rows, "params"), best(rows, "bytes")

    def summary(row):
        seed = next(s for s in row["seeds"] if s["seed"] == row["seed"])
        return {
            **{k: row[k] for k in ("id", "config", "params", "bytes", "status")},
            "sample": seed,
            "passes": sum(qualifies(s, initial["floors"]) for s in row["seeds"]),
        }

    def png(path):
        return base64.b64encode(path.read_bytes()).decode()

    data = dict(
        benchmark=read(root / "benchmark.json"),
        trials=len(rows) - 1,
        progress=[
            dict(
                id=r["id"],
                label=r.get("label", "Failed trial"),
                params=r.get("params"),
                status=r["status"],
                record="params" in r["records"],
            )
            for r in rows
        ],
        seconds=sum(r["elapsed"] for r in rows),
        fits=sum(len(r.get("seeds", [])) for r in rows),
        floors=initial["floors"],
        initial=summary(initial),
        final=summary(final),
        compact=summary(compact),
        target=png(root / "target.png"),
        reference=png(directory(root, initial) / f"{initial['seed']}.png"),
        frames=frames,
        order=order,
    )
    template = Path(__file__).with_name("report.html").read_text(encoding="utf-8")
    payload = json.dumps(data, separators=(",", ":")).replace("<", r"\u003c")
    (out / "index.html").write_text(template.replace("__DATA__", payload), encoding="utf-8")
