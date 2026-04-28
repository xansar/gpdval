"""Sandbox for safe execution of LLM-generated Python code with openpyxl."""

from __future__ import annotations

import os
import shutil
import stat
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class ExecutionResult:
    stdout: str
    stderr: str
    returncode: int
    output_files: dict[str, bytes] = field(default_factory=dict)
    timed_out: bool = False


class Sandbox:
    """Isolated execution environment for openpyxl-based Python code.

    Creates a temp directory with:
      - inputs/  — reference files copied in (read-only)
      - outputs/ — writable directory for generated deliverable files

    The code string is written to a .py file and executed via subprocess.
    """

    def __init__(
        self,
        workspace: str | Path,
        reference_files: list[str | Path],
        timeout: int = 60,
    ):
        self.workspace = Path(workspace)
        self.timeout = timeout
        self._tmpdir: str | None = None
        self._input_dir: str | None = None
        self._output_dir: str | None = None

        self.workspace.mkdir(parents=True, exist_ok=True)
        self._tmpdir = tempfile.mkdtemp(dir=str(self.workspace))
        self._input_dir = os.path.join(self._tmpdir, "inputs")
        self._output_dir = os.path.join(self._tmpdir, "outputs")

        os.makedirs(self._input_dir, exist_ok=True)
        os.makedirs(self._output_dir, exist_ok=True)

        # Copy reference files into inputs/ as read-only
        for src in reference_files:
            src_path = Path(src)
            if src_path.exists():
                dst = os.path.join(self._input_dir, src_path.name)
                shutil.copy2(str(src_path), dst)
                os.chmod(dst, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
            else:
                print(f"[sandbox] Warning: reference file not found: {src_path}")

    @property
    def input_dir(self) -> str:
        assert self._input_dir is not None
        return self._input_dir

    @property
    def output_dir(self) -> str:
        assert self._output_dir is not None
        return self._output_dir

    @property
    def tmpdir(self) -> str:
        assert self._tmpdir is not None
        return self._tmpdir

    def execute(self, code: str) -> ExecutionResult:
        """Execute Python code in the sandbox and return results."""
        assert self._tmpdir is not None

        # Write code to a temp script
        script_path = os.path.join(self._tmpdir, "_script.py")
        with open(script_path, "w") as f:
            f.write(code)

        env = os.environ.copy()
        env["INPUT_DIR"] = self._input_dir or ""
        env["OUTPUT_DIR"] = self._output_dir or ""

        timed_out = False
        stdout = ""
        stderr = ""

        try:
            proc = subprocess.run(
                [sys.executable, script_path],
                capture_output=True,
                text=True,
                timeout=self.timeout,
                cwd=self._tmpdir,
                env=env,
            )
            stdout = proc.stdout or ""
            stderr = proc.stderr or ""
            returncode = proc.returncode
        except subprocess.TimeoutExpired:
            timed_out = True
            stdout = ""
            stderr = f"[Execution timed out after {self.timeout}s]"
            returncode = -1

        # Collect output files
        output_files: dict[str, bytes] = {}
        output_dir = self._output_dir
        if output_dir and os.path.isdir(output_dir):
            for fname in os.listdir(output_dir):
                fpath = os.path.join(output_dir, fname)
                if os.path.isfile(fpath):
                    with open(fpath, "rb") as f:
                        output_files[fname] = f.read()

        return ExecutionResult(
            stdout=stdout,
            stderr=stderr,
            returncode=returncode,
            output_files=output_files,
            timed_out=timed_out,
        )

    def cleanup(self):
        """Remove the temp directory."""
        if self._tmpdir and os.path.isdir(self._tmpdir):
            shutil.rmtree(self._tmpdir, ignore_errors=True)
