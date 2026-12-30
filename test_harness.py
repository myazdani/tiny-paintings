import os, sys, tempfile, time, unittest, zlib, json
from unittest.mock import patch
from pathlib import Path
import numpy as np
from research import (
    BASE,
    Deadline,
    invoke,
    count,
    evaluate,
    decode,
    save,
    propose,
    measure,
    target,
)
from train import train
from decoder import unpack
from report import rows_at, write_report


class Tests(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.d = Path(t.name)

    def test_codec(self):
        self.assertEqual(count(BASE), 3363)
        a = np.asarray(target(None, 24))
        for bits in (8, 16, 32):
            c = dict(BASE, bits=bits, widths=[8, 5], bands=2)
            blob, _, _ = train(c, a, 0, 0.02, "cpu")
            cfg, f = unpack(blob)
            self.assertEqual(cfg["bits"], bits)
            zero = f(np.zeros(8, "f"))
            self.assertTrue((zero == zero[0, 0]).all())
            self.assertTrue(
                np.array_equal(f(np.ones(8, "f")), decode(blob, time.monotonic() + 20))
            )
        with self.assertRaises(ValueError):
            decode(zlib.compress(b"wrong source\0{}\0bad"), time.monotonic() + 1)

    def test_confirmation(self):
        def score(seed, b, p):
            return dict(seed=seed, bytes=b, psnr=p, ssim=0.91)

        def trial(c, history, samples):
            save(self.d / "proposal.json", dict(config=c, label="test"))
            with patch("research.measure", side_effect=samples):
                return evaluate(self.d, self.d, history, 0)

        baseline = trial(
            BASE, [], [score(0, 100, 30), score(1, 99, 31), score(2, 98, 29)]
        )
        self.assertEqual(baseline["floors"]["psnr"], 29.75)
        c = dict(BASE, widths=[4])
        bad = trial(
            c, [baseline], [score(0, 50, 31), score(1, 40, 29), score(2, 30, 28)]
        )
        self.assertFalse(bad["records"])
        winner = trial(
            c, [baseline], [score(0, 50, 31), score(1, 60, 30), score(2, 30, 28)]
        )
        self.assertEqual(winner["records"], ["params", "bytes"])
        self.assertEqual(winner["bytes"], 60)

    def test_interactive_report(self):
        root = Path(__file__).parent / "results" / "crossing-8h"
        rows = rows_at(root)
        with patch("report.read", return_value={"title": "</script>"}):
            write_report(root, self.d, rows, [[12, "example"]], [])
        html = (self.d / "index.html").read_text()
        data = json.loads(html.split('type="application/json">')[1].split("</script>")[0])
        self.assertEqual(data["benchmark"]["title"], "</script>")
        self.assertEqual(data["initial"]["params"], 3363)
        self.assertEqual(data["final"]["config"]["widths"], [11, 12, 9])
        self.assertEqual(data["final"]["passes"], 2)
        self.assertEqual(data["final"]["bytes"], 2098)
        self.assertEqual(data["final"]["sample"]["bytes"], 2094)
        self.assertEqual(data["compact"]["id"], 23)
        progress = data["progress"]
        self.assertEqual(len(progress), 49)
        records = [r for r in progress if r["record"]]
        self.assertEqual(len(records), 15)
        self.assertEqual(records[-1]["id"], data["final"]["id"])
        self.assertFalse(progress[23]["record"])
        self.assertEqual(progress[46]["status"], "quality")
        self.assertNotIn("setInterval", html)

    def test_cli_protocol(self):
        script = self.d / "codex"
        proposal = dict(
            config=dict(BASE, bits=16),
            parent=0,
            label="fp16",
            hypothesis="smaller bytes",
        )
        script.write_text(
            '#!/bin/sh\nwhile [ "$1" != "-o" ]; do shift; done\necho '
            + "'"
            + json.dumps(proposal)
            + "'"
            + ' > "$2"\n'
        )
        script.chmod(0o700)
        rows = [dict(config=BASE, floors={}, status="verified")]
        with patch.dict(os.environ, PATH=str(self.d) + ":" + os.environ["PATH"]):
            self.assertEqual(
                propose(self.d, self.d, rows, time.monotonic() + 10), proposal
            )
            rows.append(dict(proposal, status="quality"))
            with self.assertRaises(ValueError):
                propose(self.d, self.d, rows, time.monotonic() + 10)

    def test_deadline_and_resume(self):
        with self.assertRaises(Deadline):
            invoke(
                [sys.executable, "-c", "import time; time.sleep(10)"],
                time.monotonic() + 0.1,
                20,
            )
        save(self.d / "0.json", {"seed": 0})
        self.assertEqual(measure(self.d, self.d, 0, 0), {"seed": 0})
