"""Build deterministic C++ workers or reuse the tools installed in the Docker image."""

import hashlib
import os
from pathlib import Path
import subprocess
import tempfile

SOURCE = Path(__file__).resolve().parent
NAMES = ("elf_search", "elf_polish", "elf_merge")


def executables(root=Path(".")):
    if "ELF_BIN" in os.environ:
        folder = Path(os.environ["ELF_BIN"])
    else:
        key = hashlib.sha256()
        key.update(subprocess.check_output(["g++", "--version"]))
        for name in NAMES:
            key.update((SOURCE / f"{name}.cpp").read_bytes())
        folder = Path(root) / "build" / key.hexdigest()[:16]
        folder.mkdir(parents=True, exist_ok=True)
        for name in NAMES:
            if (folder / name).exists():
                continue
            with tempfile.TemporaryDirectory(dir=folder) as tmp:
                path = Path(tmp) / name
                subprocess.run(
                    [
                        "g++",
                        "-O3",
                        "-std=c++17",
                        "-fopenmp",
                        str(SOURCE / f"{name}.cpp"),
                        "-o",
                        str(path),
                    ],
                    check=True,
                )
                path.replace(folder / name)
    workers = tuple((folder / name).resolve() for name in NAMES)
    if not all(os.access(p, os.X_OK) for p in workers):
        raise FileNotFoundError(f"Missing native workers under {folder}")
    return workers
