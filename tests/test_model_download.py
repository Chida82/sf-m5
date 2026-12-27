#!/usr/bin/env python3
"""Offline checks for the Mistral 5 downloader.

The downloader must never place a GGUF inside the repository: the Hugging Face
CLI owns the shared cache and download.sh only links into it (SPEC.md §C). The
fake `hf` here behaves like the real one without --local-dir: it materializes
the file in a cache directory and prints that path.
"""
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
NANO_REPO = "antirez/mistral-5-nano-gguf"
FLASH_REPO = "antirez/mistral-5-flash-gguf"
LIVE_REPO = "chida82/mistral-5-flash-live-gguf"
NANO_BEST = "NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4.gguf"
FLASH_BEST = "NemoChonk-Flash-422B-A24B-Preview-Q8_0-MXFP4.gguf"
LINK = "mistral5.gguf"
# component -> (repo, file, size, sha256), as download.sh hardcodes them.
COMPONENTS = {
    "nano-best": (NANO_REPO, NANO_BEST, 58510837120,
                  "e48b54426894d4eb86e13927a19609d6bfef94aacf197681c86a90a049e66d6b"),
    "nano-balanced": (NANO_REPO, "NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4-Q2_K.gguf", 49023321472,
                      "e935991be58f1984d767266063a83bf953249ddfc07d1a5d473ca23afb7dd42a"),
    "nano-compact": (NANO_REPO, "NemoChonk-Nano-95B-A7B-Preview-Q8_0-Q2_K.gguf", 39535805824,
                     "24db6b0a66070b27be69cdd73a6a8604e86de53a7bc2af3f26129d45223ba2b2"),
    "nano-tq2": (NANO_REPO, "NemoChonk-Nano-95B-A7B-Preview-Q8_0-TQ2-TQ2_5-block.gguf", 36251665792,
                 "f7a93bd187730be9dc06eb809030b7d6fa70901f02431083f95b95ebf1770101"),
    "nano-smallest": (NANO_REPO, "NemoChonk-Nano-95B-A7B-Preview-Q8_0-IQ2_XXS-Q2_K.gguf", 36251665792,
                      "9c5a7cecf1d1e9fa289a086d7d9408991cb4bfe457b981a2d6983582dfe2d6cb"),
    "flash-live": (LIVE_REPO, "NemoChonk-Flash-422B-A24B-Preview-Q8_0-MXFP4-live.gguf", 211983762816,
                   "37cafdd696bfd5af7a528f1656a64a92f03e176310838b11e3590521009beb70"),
    "flash-best": (FLASH_REPO, FLASH_BEST, 243008308608,
                   "2014790432c82d61df1ee5089be0dfc91ac8685097d6c4e8cdfa54726241b519"),
    "flash-balanced": (FLASH_REPO, "NemoChonk-Flash-422B-A24B-Preview-Q8_0-Q2_K.gguf", 158274979200,
                       "83381daff64de58265787abe2f41cb5ce6aac0e5bd5daba342931fcb008ea470"),
    "flash-tq2": (FLASH_REPO, "NemoChonk-Flash-422B-A24B-Preview-Q8_0-TQ2-TQ2_5-layer.gguf", 143609595264,
                  "95aef41ac83616e5e6bc51611539b3a4a114448b9f9ac4dbfef3e16db35a45c2"),
    "flash-smallest": (FLASH_REPO, "NemoChonk-Flash-422B-A24B-Preview-Q8_0-IQ2_XXS-Q2_K.gguf", 143609595264,
                       "82751e3a9b1fb5b5f7520e633ebb6ec414adb2e40539d7017aecdfc0e2b7e5f6"),
}

STEERED = "NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4-xylolabs-s130.gguf"
STEERED_SHA = "3b3d8c48dda9e063bdc8108e11863afccfe9fcfbe314b672e13ddb48756d35ed"


def payload(name):
    return (name + "\n").encode()


class DownloadTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / "source tree"
        self.root.mkdir()
        self.bin = self.root / "bin"
        self.bin.mkdir()
        self.cache = Path(self.tmp.name) / "hub cache"
        self.out = self.root / "gguf files"
        self.script = self.root / "download.sh"
        text = (ROOT / "download.sh").read_text()
        steered = (None, STEERED, COMPONENTS["nano-best"][2], STEERED_SHA)
        for _, name, size, sha in (*COMPONENTS.values(), steered):
            data = payload(name)
            # Some files share their size: replace it together with the checksum.
            identity = f"EXPECTED_BYTES={size}; EXPECTED_SHA={sha}"
            self.assertIn(identity, text)
            text = text.replace(
                identity, f"EXPECTED_BYTES={len(data)}; EXPECTED_SHA={hashlib.sha256(data).hexdigest()}")
        self.script.write_text(text)
        repos = {name: repo for repo, name, _, _ in COMPONENTS.values()}
        hf = self.bin / "hf"
        hf.write_text("""#!/usr/bin/env python3
import os
from pathlib import Path
import sys
args = sys.argv[1:]
repos = %r
assert args[0] == 'download' and args[1] == repos[args[2]], args[:3]
assert '--local-dir' not in args, 'download.sh must not copy the GGUF into the repository'
assert '--token' not in args, 'the token must not appear in argv'
if os.environ.get('FAKE_HF_EXPECT_TOKEN'):
    assert os.environ.get('HF_TOKEN') == os.environ['FAKE_HF_EXPECT_TOKEN'], 'token not passed in HF_TOKEN'
cache = Path(os.environ['FAKE_HF_CACHE'])
cache.mkdir(parents=True, exist_ok=True)
path = cache / args[2]
path.write_bytes((args[2] + '\\n').encode())
if os.environ.get('FAKE_HF_AGENT'):
    print('Hint: a skill is not installed.')
    print(f'path={path}')
else:
    print(path)
""" % (repos,))
        hf.chmod(0o755)
        self.env = dict(os.environ, HOME=str(self.root / "home"), HF_TOKEN="",
                        PATH=str(self.bin) + os.pathsep + os.environ["PATH"],
                        FAKE_HF_CACHE=str(self.cache),
                        DS4_GGUF_DIR=str(self.out))

    def run_download(self, target, ok=True):
        result = subprocess.run(["sh", str(self.script), target], env=self.env,
                                text=True, capture_output=True, timeout=30)
        self.assertEqual(result.returncode == 0, ok, result.stdout + result.stderr)
        return result.stdout + result.stderr

    def test_every_component_is_verified_and_linked(self):
        for component, (_, name, _, _) in COMPONENTS.items():
            with self.subTest(component=component):
                self.assertIn("Verifying SHA-256", self.run_download(component))
                self.assertEqual((self.out / name).resolve(), (self.cache / name).resolve())
                self.assertIn("Already downloaded", self.run_download(component))

    def test_nano_best_is_the_default_link(self):
        self.run_download("nano-best")
        self.assertEqual((self.root / LINK).resolve(), (self.out / NANO_BEST).resolve())

    def test_agent_mode_output_is_linked(self):
        self.env["FAKE_HF_AGENT"] = "1"
        self.run_download("flash-best")
        self.assertEqual((self.out / FLASH_BEST).resolve(), (self.cache / FLASH_BEST).resolve())

    def test_token_goes_through_the_environment(self):
        self.env["FAKE_HF_EXPECT_TOKEN"] = "secret-token"
        result = subprocess.run(["sh", str(self.script), "nano-compact", "--token", "secret-token"],
                                env=self.env, text=True, capture_output=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_repository_only_gains_symlinks(self):
        self.run_download("nano-best")
        linked = self.out / NANO_BEST
        self.assertTrue(linked.is_symlink(), "gguf/ entry must be a symlink")
        self.assertEqual(linked.resolve(), (self.cache / NANO_BEST).resolve())
        self.assertTrue((self.root / LINK).is_symlink())
        strays = [p for p in self.root.rglob("*.gguf") if not p.is_symlink()]
        self.assertEqual(strays, [], "a real GGUF was copied into the repository")

    def test_corrupt_model_is_rejected(self):
        self.cache.mkdir(parents=True, exist_ok=True)
        (self.cache / FLASH_BEST).write_bytes(b"bad")
        self.out.mkdir(parents=True, exist_ok=True)
        (self.out / FLASH_BEST).symlink_to(self.cache / FLASH_BEST)
        self.assertIn("Incorrect file size", self.run_download("flash-best", ok=False))

    def test_flash_leaves_the_default_link_alone(self):
        self.run_download("nano-best")
        text = self.run_download("flash-balanced")
        self.assertIn("--ssd-streaming", text)
        self.assertEqual((self.root / LINK).resolve(), (self.cache / NANO_BEST).resolve())

    def test_other_components_create_no_default_link(self):
        self.assertIn("-m ", self.run_download("nano-smallest"))
        self.assertFalse((self.root / LINK).exists())

    def test_local_steered_model_is_verified_and_linked(self):
        self.assertIn("com-steering/README.md", self.run_download("nano-steered", ok=False))
        built = self.root / "home/.sf/m5/models" / STEERED
        built.parent.mkdir(parents=True)
        built.write_bytes(b"x" * len(payload(STEERED)))
        self.assertIn("Checksum mismatch", self.run_download("nano-steered", ok=False))
        self.assertFalse((self.out / STEERED).is_symlink())
        built.write_bytes(payload(STEERED))
        self.run_download("nano-steered")
        self.assertEqual((self.out / STEERED).resolve(), built.resolve())
        self.assertFalse((self.root / LINK).exists())

    def test_help_and_invalid_target(self):
        help_text = self.run_download("--help")
        for component in COMPONENTS:
            self.assertIn(component, help_text)
        self.assertIn("Unknown component", self.run_download("other", ok=False))


if __name__ == "__main__":
    unittest.main()
