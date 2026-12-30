"""Inference source bundled verbatim with each model. Needs only NumPy."""

import json, zlib, sys
import numpy as np


def unpack(blob):
    source, header, raw = zlib.decompress(blob).split(b"\0", 2)
    cfg = json.loads(header)
    w, h = cfg["size"]
    y, x = np.indices((h, w), dtype=np.float32)
    a = np.stack([(x + 0.5) * 2 / w - 1, (y + 0.5) * 2 / h - 1], -1).reshape(-1, 2)
    if cfg["bands"]:
        f = a[:, :, None] * (2.0 ** np.arange(cfg["bands"], dtype="f")) * np.pi
        a = np.column_stack(
            [a, np.sin(f).reshape(len(a), -1), np.cos(f).reshape(len(a), -1)]
        )
    layers = []
    n = a.shape[1]
    for m in cfg["widths"] + [3]:
        vals = []
        for count in [n * m, m]:
            dt = {8: "i1", 16: "<f2", 32: "<f4"}[cfg["bits"]]
            scale = 1
            if cfg["bits"] == 8:
                scale = np.frombuffer(raw, "<f4", 1)[0]
                raw = raw[4:]
            arr = np.frombuffer(raw, dt, count)
            raw = raw[arr.nbytes :]
            vals.append(arr.astype("f") * scale)
        layers.append((vals[0].reshape(m, n).T, vals[1]))
        n = m
    if raw:
        raise ValueError("trailing data")

    def render(mask=None):
        out = np.empty((len(a), 3), "u1")
        for j in range(0, len(a), 16384):
            v = a[j : j + 16384]
            for i, (weight, bias) in enumerate(layers):
                v = v @ weight + bias
                if i < len(layers) - 1:
                    act = cfg["activation"]
                    if act == "relu":
                        v = np.maximum(v, 0)
                    elif act == "sine":
                        v = np.sin(v * cfg["omega"])
                    elif act == "tanh":
                        v = np.tanh(v)
                    elif act == "softplus":
                        v = np.logaddexp(v * 10, 0) / 10
                    elif act == "abs":
                        v = np.abs(v)
                    else:
                        raise ValueError(act)
                    if i == 0 and mask is not None:
                        v = v * mask
            if not np.isfinite(v).all():
                raise ValueError("nonfinite inference")
            out[j : j + len(v)] = np.rint(v.clip(0, 1) * 255)
        return out.reshape(h, w, 3)

    return cfg, render


if __name__ == "__main__":
    np.save(sys.argv[2], unpack(open(sys.argv[1], "rb").read())[1]())
