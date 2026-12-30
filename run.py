import argparse, fcntl, hashlib, shutil, subprocess, time, sys
from pathlib import Path
import torch
from research import BASE, Deadline, read, save, target, evaluate, propose, HERE
from report import rows_at, plots, render


def setup(a, root):
    path = root / "benchmark.json"
    pilot = a.action == "pilot"
    if path.exists():
        m = read(path)
        if (
            m["pilot"] != pilot
            or a.seconds
            and a.seconds != m["seconds"]
            or a.device
            and a.device != m["device"]
        ):
            raise SystemExit("Different benchmark. Use a new --out directory.")
        if a.image and target(a.image, m["side"]).tobytes() != target_cached(root):
            raise SystemExit("Target changed. Set a different --out.")
        if (
            hashlib.sha256((root / "target.png").read_bytes()).hexdigest()
            != m["sha256"]
        ):
            raise SystemExit("Frozen image changed")
        if m["torch"] != str(torch.__version__):
            raise SystemExit("Torch version changed. Use a new --out.")
        if m["code"] != fingerprint():
            raise SystemExit("Scoring/training code changed. Use a new --out.")
        return
    if a.action == "resume":
        raise SystemExit("No existing run")
    side = 96 if pilot else 512
    im = target(a.image, side)
    im.save(root / "target.png")
    cfg = dict(
        title=Path(a.image).stem if a.image else "Crossing",
        side=side,
        pilot=pilot,
        device=a.device or ("mps" if torch.backends.mps.is_available() else "cpu"),
        seconds=a.seconds or (1 if pilot else 300),
        sha256=hashlib.sha256((root / "target.png").read_bytes()).hexdigest(),
        code=fingerprint(),
        torch=str(torch.__version__),
    )
    save(path, cfg)


def target_cached(root):
    from PIL import Image

    return Image.open(root / "target.png").tobytes()


def fingerprint():
    return hashlib.sha256(
        b"".join(
            (HERE / file).read_bytes()
            for file in ["research.py", "train.py", "decoder.py"]
        )
    ).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "action", choices=["pilot", "search", "resume", "report", "render"]
    )
    parser.add_argument("--out")
    parser.add_argument("--image")
    parser.add_argument("--minutes", type=float, default=480)
    parser.add_argument("--seconds", type=float)
    parser.add_argument("--device", choices=["cpu", "mps"])
    parser.add_argument("--greedy", action="store_true")
    parser.add_argument("--agent", choices=["codex"], default="codex")
    a = parser.parse_args()
    if not 0 < a.minutes <= 100000 or a.seconds != None and not 0 < a.seconds <= 3600:
        parser.error("Invalid budget")
    pilot = a.action == "pilot"
    root = Path(a.out or ("runs/pilot" if pilot else "runs/main")).resolve()
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / "lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit("Run already active")
    rows = rows_at(root)
    if a.action in ("report", "render"):
        if not rows:
            raise SystemExit("No baseline yet")
        plots(root, rows)
        if a.action == "render":
            render(root, rows, a.greedy)
        return
    if not pilot:
        if not shutil.which("codex"):
            raise SystemExit("Install the Codex CLI and run codex login")
        subprocess.run(["codex", "login", "status"], check=True, timeout=20)
    setup(a, root)
    meta = read(root / "benchmark.json")
    if rows:
        plots(root, rows)
    print(root, meta, flush=True)
    deadline = time.monotonic() + 60 * a.minutes
    failures = 0
    try:
        while time.monotonic() < deadline and (not pilot or len(rows) < 3):
            i = len(rows)
            d = root / f"{i:04d}"
            d.mkdir(exist_ok=True)
            start = time.monotonic()
            try:
                if not (d / "proposal.json").exists():
                    if not i or pilot:
                        c = [BASE, dict(BASE, widths=[20] * 4), dict(BASE, bits=8)][i]
                        p = dict(
                            config=c,
                            label=["Baseline", "Narrow", "Int8"][i],
                            parent=0,
                            hypothesis="Reference or pilot control",
                        )
                    else:
                        p = propose(root, d, rows, deadline)
                    save(d / "proposal.json", p)
                r = evaluate(root, d, rows, deadline)
                failures = 0
            except (Deadline, KeyboardInterrupt):
                raise
            except Exception as e:
                if not i:
                    raise
                failures += 1
                r = dict(id=i, status="failed", records=[], error=str(e)[:300])
                print("Failed:", r["error"], flush=True)
            r["elapsed"] = time.monotonic() - start
            save(d / "result.json", r)
            rows.append(r)
            print(
                i,
                r["status"],
                r.get("params"),
                r.get("bytes"),
                r["records"],
                flush=True,
            )
            plots(root, rows)
            if failures >= 3:
                raise SystemExit(f"Three consecutive errors. Inspect {d} and resume.")
    except (Deadline, KeyboardInterrupt):
        print("Stopped. Completed seeds are saved.", flush=True)
    if rows:
        plots(root, rows)
        render(root, rows)
        print("Results:", root / "progress.png", root / "reveal/index.html")


if __name__ == "__main__":
    main()
