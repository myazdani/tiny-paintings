import time, json, zlib, sys
from pathlib import Path
import torch
from torch import nn
import numpy as np
from PIL import Image

BASE = dict(
    widths=[32] * 4,
    activation="relu",
    omega=1,
    bands=0,
    bits=32,
    lr=0.001,
    batch=4096,
    loss="mse",
    decay=False,
)


def validate(c):
    if set(c) != set(BASE):
        raise ValueError("wrong configuration keys")

    def integer(x, a, b):
        return type(x) == int and a <= x <= b

    if not (
        type(c["widths"]) == list
        and 1 <= len(c["widths"]) <= 8
        and all(integer(x, 2, 64) for x in c["widths"])
        and c["activation"] in ["relu", "sine", "abs", "tanh", "softplus"]
        and integer(c["bands"], 0, 6)
        and integer(c["omega"], 1, 20)
        and c["bits"] in [8, 16, 32]
        and c["batch"] in [512, 1024, 2048, 4096, 8192]
        and type(c["lr"]) in (int, float)
        and 0.00001 <= c["lr"] <= 0.02
        and type(c["decay"]) == bool
        and c["loss"] in ["mse", "l1", "huber"]
    ):
        raise ValueError("invalid hyperparameters")


def package(model, c, size):
    header = {k: c[k] for k in ["widths", "activation", "omega", "bands", "bits"]}
    header["size"] = size
    data = (
        Path(__file__).with_name("decoder.py").read_bytes()
        + b"\0"
        + json.dumps(header, sort_keys=True, separators=(",", ":")).encode()
        + b"\0"
    )
    for p in model.parameters():
        v = p.detach().cpu().numpy()
        if c["bits"] == 8:
            scale = np.float32(max(abs(v).max(), 1e-9) / 127)
            data += (
                scale.tobytes()
                + np.rint(v / scale).clip(-127, 127).astype("i1").tobytes()
            )
        else:
            data += v.astype("<f2" if c["bits"] == 16 else "<f4").tobytes()
    return zlib.compress(data, 9)


def train(c, target, seed, seconds, device):
    validate(c)
    torch.manual_seed(seed)
    h, w = target.shape[:2]
    t = torch.tensor(target.reshape(-1, 3), device=device, dtype=torch.float32) / 255
    y, x = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    a = torch.stack([(x + 0.5) * 2 / w - 1, (y + 0.5) * 2 / h - 1], -1).reshape(-1, 2)
    if c["bands"]:
        f = a[:, :, None] * (2.0 ** torch.arange(c["bands"])) * torch.pi
        a = torch.cat([a, f.sin().flatten(1), f.cos().flatten(1)], 1)
    a = a.to(device)
    dims = [a.shape[1]] + c["widths"] + [3]
    net = nn.ModuleList(nn.Linear(n, m) for n, m in zip(dims, dims[1:])).to(device)
    if c["activation"] == "sine":
        for layer in list(net)[1:]:
            b = (6 / layer.in_features) ** 0.5 / c["omega"]
            nn.init.uniform_(layer.weight, -b, b)
    act = {
        "relu": torch.relu,
        "tanh": torch.tanh,
        "abs": torch.abs,
        "sine": lambda x: torch.sin(x * c["omega"]),
        "softplus": nn.Softplus(10),
    }[c["activation"]]
    lossfn = {
        "mse": nn.MSELoss(),
        "l1": nn.L1Loss(),
        "huber": nn.SmoothL1Loss(beta=0.05),
    }[c["loss"]]
    opt = torch.optim.Adam(net.parameters(), lr=c["lr"])

    def predict(v):
        for layer in list(net)[:-1]:
            v = act(layer(v))
        return net[-1](v)

    probe = torch.randperm(len(a))[:8192].to(device)
    best = float("inf")
    steps = 0
    start = time.monotonic()
    while True:
        elapsed = time.monotonic() - start
        if steps and elapsed >= seconds:
            break
        if c["decay"]:
            opt.param_groups[0]["lr"] = c["lr"] * (
                0.05 + 0.95 * (1 - elapsed / seconds) ** 2
            )
        idx = torch.randint(len(t), (c["batch"],), device=device)
        loss = lossfn(predict(a[idx]), t[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        steps += 1
        if steps == 1 or steps % 100 == 0:
            with torch.no_grad():
                err = (predict(a[probe]).clamp(0, 1) - t[probe]).square().mean().item()
                if not np.isfinite(err):
                    raise ValueError("unstable fit")
                if err < best:
                    best = err
                    blob = package(net, c, [w, h])
    with torch.no_grad():
        if (predict(a[probe]).clamp(0, 1) - t[probe]).square().mean().item() < best:
            blob = package(net, c, [w, h])
    return blob, steps, time.monotonic() - start


if __name__ == "__main__":
    root, folder, seed = sys.argv[1:]
    folder = Path(folder)
    meta = json.loads((Path(root) / "benchmark.json").read_text())
    c = json.loads((folder / "proposal.json").read_text())["config"]
    blob, n, elapsed = train(
        c,
        np.array(Image.open(Path(root) / "target.png")),
        int(seed),
        meta["seconds"],
        meta["device"],
    )
    (folder / (seed + ".tp")).write_bytes(blob)
    print(json.dumps(dict(steps=n, training_seconds=elapsed)))
