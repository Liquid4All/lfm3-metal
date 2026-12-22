"""Exercise the chat transport without model weights or a Metal device."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

with patch.dict(sys.modules, lfm=unittest.mock.Mock()):
    import chat


class WorkerTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        engine = Path(directory.name) / "lfm"
        engine.write_text(f"""#!{sys.executable}
import os, sys
assert sys.argv[1:] == ["model", "--chat"]
for line in sys.stdin:
    if line == "fail\\n":
        sys.exit("failed request")
    assert line.startswith("--tokens\\t")
    print(os.getpid())
    print(42)
    print("timing", file=sys.stderr)
    print("done", flush=True)
""")
        engine.chmod(0o700)
        chat.lfm.ENGINE = str(engine)
        self.worker = chat.Worker("model")
        self.addCleanup(self.worker.close)

    def request(self):
        tokens = []
        self.assertEqual(self.worker.generate(["--tokens", "1,2"], tokens.append), "timing\n")
        self.assertEqual(tokens[1:], [42])
        return tokens[0]

    def test_reuse_and_restart(self):
        pid = self.request()
        self.assertEqual(self.request(), pid)
        self.worker.close()
        self.assertNotEqual(self.request(), pid)

    def test_error_and_interrupt(self):
        with self.assertRaisesRegex(RuntimeError, "failed request"):
            self.worker.generate(["fail"], self.fail)
        self.request()
        with self.assertRaises(KeyboardInterrupt):
            self.worker.generate(["--tokens", "3"], unittest.mock.Mock(side_effect=KeyboardInterrupt))
        self.assertIsNone(self.worker.process)
        self.request()
