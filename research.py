import hashlib, io, json, math, os, signal, subprocess, sys, tempfile, time, zlib
from pathlib import Path
import numpy as np
from PIL import Image, ImageCms, ImageOps, ImageDraw
from skimage.metrics import structural_similarity
from train import BASE, validate

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text())


def save(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False))
    tmp.replace(path)


def target(path, side):
    if path:
        im = ImageOps.exif_transpose(Image.open(path))
        if im.info.get("icc_profile"):
            alpha = im.convert("RGBA").getchannel("A")
            im = ImageCms.profileToProfile(
                im,
                ImageCms.ImageCmsProfile(io.BytesIO(im.info["icc_profile"])),
                ImageCms.createProfile("sRGB"),
                outputMode="RGB",
            )
            im.putalpha(alpha)
        im = Image.alpha_composite(
            Image.new("RGBA", im.size, "white"), im.convert("RGBA")
        ).convert("RGB")
    else:
        # "Crossing", an original geometric benchmark.
        im = Image.new("RGB", (1600, 1800), "#ede4cb")
        d = ImageDraw.Draw(im)
        d.ellipse((190, 150, 1140, 1100), "#e4ae36")
        d.polygon([(0, 1360), (1600, 590), (1600, 1500), (0, 1690)], "#174786")
        d.polygon([(245, 0), (585, 0), (1130, 1800), (770, 1800)], "#bb3926")
        d.polygon([(170, 1170), (1330, 295), (1410, 405), (250, 1280)], "#20251f")
        d.rectangle((1110, 955, 1410, 1800), "#698872")
        d.ellipse((1080, 1020, 1300, 1240), "#f4ead1")
    size = tuple(round(x * side / max(im.size)) for x in im.size)
    if min(size) < 7:
        raise ValueError("target too narrow for SSIM")
    return im.resize(size, Image.Resampling.LANCZOS)


def scores(a, b):
    if a.shape != b.shape or b.dtype != np.uint8:
        raise ValueError("bad reconstruction")
    err = np.mean((a.astype(float) - b) ** 2)
    return dict(
        psnr=10 * math.log10(255**2 / max(err, 1e-15)),
        ssim=float(
            structural_similarity(a, b, data_range=255, channel_axis=-1, win_size=7)
        ),
    )


class Deadline(Exception):
    pass


def invoke(args, deadline, cap, **kw):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise Deadline
    p = subprocess.Popen(
        args, start_new_session=True, stdout=subprocess.PIPE, text=True, **kw
    )
    try:
        out = p.communicate(timeout=min(remaining, cap))[0]
    except BaseException as e:
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        p.wait()
        p.stdout.close()
        if isinstance(e, subprocess.TimeoutExpired) and remaining <= cap:
            raise Deadline from e
        raise
    if p.returncode:
        raise RuntimeError(f"{args[0]} exited {p.returncode}, see log")
    return out


def decode(blob, deadline):
    with tempfile.TemporaryDirectory() as name:
        tmp = Path(name)
        src, _, _ = zlib.decompress(blob).split(b"\0", 2)
        if src != (HERE / "decoder.py").read_bytes():
            raise ValueError("foreign decoder")
        (tmp / "decoder.py").write_bytes(src)
        (tmp / "model").write_bytes(blob)
        invoke(
            [sys.executable, "-I", "decoder.py", "model", "out.npy"],
            deadline,
            60,
            cwd=tmp,
        )
        return np.load(tmp / "out.npy", allow_pickle=False)


def measure(root, d, seed, deadline):
    if (d / f"{seed}.json").exists():
        return read(d / f"{seed}.json")
    meta = read(root / "benchmark.json")
    print(f'{d.name} · seed {seed} · {read(d/"proposal.json")["label"]}', flush=True)
    with (d / "train.log").open("a") as log:
        stats = json.loads(
            invoke(
                [sys.executable, str(HERE / "train.py"), str(root), str(d), str(seed)],
                deadline,
                meta["seconds"] + 90,
                stderr=log,
            )
        )
    blob = (d / f"{seed}.tp").read_bytes()
    out = decode(blob, deadline)
    Image.fromarray(out).save(d / f"{seed}.png")
    stats.update(
        scores(np.asarray(Image.open(root / "target.png")), out),
        seed=seed,
        bytes=len(blob),
        sha256=hashlib.sha256(blob).hexdigest(),
    )
    save(d / f"{seed}.json", stats)
    return stats


def count(c):
    dims = [2 + 4 * c["bands"]] + c["widths"] + [3]
    return sum((a + 1) * b for a, b in zip(dims, dims[1:])) + (
        2 * (len(dims) - 1) if c["bits"] == 8 else 0
    )


def qualifies(s, f):
    return all(s[k] >= v for k, v in f.items())


def best(rows, key):
    return next(r for r in reversed(rows) if key in r["records"])


def evaluate(root, d, rows, deadline):
    p = read(d / "proposal.json")
    n = count(p["config"])
    seeds = [measure(root, d, 0, deadline)]
    if (
        not rows
        or qualifies(seeds[0], rows[0]["floors"])
        and (
            n <= best(rows, "params")["params"]
            or seeds[0]["bytes"] <= best(rows, "bytes")["bytes"]
        )
    ):
        for i in (1, 2):
            seeds.append(measure(root, d, i, deadline))
    floors = (
        rows[0]["floors"]
        if rows
        else {
            k: float(np.median([s[k] for s in seeds])) - v
            for k, v in [("psnr", 0.25), ("ssim", 0.005)]
        }
    )
    passed = sorted(
        [s for s in seeds if qualifies(s, floors)], key=lambda s: s["bytes"]
    )
    verified = len(passed) >= 2
    # A baseline defines the reference even in the rare case of split metric medians.
    if not rows and not passed:
        raise ValueError("baseline unstable across seeds, start a new benchmark")
    chosen = passed[0] if passed else seeds[0]
    r = dict(
        **p,
        id=len(rows),
        params=n,
        bytes=(passed[1] if verified else chosen)["bytes"],
        seed=chosen["seed"],
        seeds=seeds,
        floors=floors,
        status=(
            "verified"
            if verified
            else ("screened" if len(seeds) == 1 and passed else "quality")
        ),
        records=[],
    )
    if not rows and not verified:
        r["status"] = "reference-only"
        r["records"] = ["params", "bytes"]
        print(
            "Split baseline medians. Using the sole jointly passing seed as a reference only.",
            flush=True,
        )
    if verified:
        for k in ("params", "bytes"):
            if (
                not rows
                or r[k] < best(rows, k)[k]
                or (
                    k == "params"
                    and (n, r["bytes"]) < (best(rows, k)[k], best(rows, k)["bytes"])
                )
            ):
                r["records"].append(k)
    return r


def propose(root, d, rows, deadline):
    history = [
        {
            k: r.get(k)
            for k in [
                "id",
                "config",
                "records",
                "params",
                "bytes",
                "status",
                "label",
                "error",
            ]
        }
        | {
            "scores": [
                [round(s["psnr"], 3), round(s["ssim"], 5)] for s in r.get("seeds", [])
            ]
        }
        for r in rows
    ]
    prompt = (
        (HERE / "proposal.md").read_text()
        + "\nReference floors "
        + json.dumps(rows[0]["floors"])
        + "\nHistory "
        + json.dumps([r for r in history[:-32] if r["records"]] + history[-32:])
    )
    with tempfile.TemporaryDirectory() as tmp, (d / "codex.log").open("a") as log:
        invoke(
            [
                "codex",
                "exec",
                "--skip-git-repo-check",
                "--sandbox",
                "read-only",
                "-o",
                "answer.json",
                prompt,
            ],
            deadline,
            150,
            cwd=tmp,
            stderr=log,
            stdin=subprocess.DEVNULL,
        )
        raw = (Path(tmp) / "answer.json").read_text()
        (d / "answer.txt").write_text(raw)
        p = json.loads(raw.strip().removeprefix("```json").removesuffix("```").strip())
    if (
        set(p) != {"parent", "hypothesis", "label", "config"}
        or type(p["parent"]) != int
        or not 0 <= p["parent"] < len(rows)
    ):
        raise ValueError("invalid proposal")
    if not all(isinstance(p[k], str) and p[k].strip() for k in ["label", "hypothesis"]):
        raise ValueError("invalid text")
    validate(p["config"])
    if any(p["config"] == r.get("config") and r["status"] != "failed" for r in rows):
        raise ValueError("duplicate proposal")
    return p
