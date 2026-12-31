"""Milestone 2 code sandbox: hidden tests run inside Docker only (docs/m2-protocol.md, 6).

Code is graded pass@1: q = 1 when every hidden test of the task passes, else 0. A timeout,
a crash, a memory kill, a missing code block and a refused import all count as fail.

Model code NEVER runs on the host. That is structural, not a setting:
- the only process runner, ``DockerCLI``, starts nothing but the ``docker`` binary, with a
  whitelisted subcommand; any other program is refused (``HostExecutionRefused``);
- every ``docker run`` is checked against the isolation policy before it starts: ``--network
  none``, CPU, memory (swap = memory), pids limits, ``--read-only`` root, the task files mounted
  read-only, a non-root user, ``--cap-drop ALL`` and ``no-new-privileges``; options outside the
  whitelist (``--privileged``, ``-v``, ``--cap-add``, ...) are refused;
- there is no fallback: with no Docker daemon, grading refuses (``DockerUnavailable``) with a
  message that says what to do. ``make_sandbox`` accepts the ``docker`` backend only.

Two hidden-test formats sit behind one small interface (``HiddenTests``), because the code
dataset is chosen later (configs/m2.yaml ``datasets.code.name``):
- ``AssertTests``: Python test code run after the solution, in the same namespace (MBPP+,
  ``evalplus/mbppplus`` fields ``test_imports`` + ``test``; its ``test`` code imports numpy);
- ``StdioTests``: (stdin, expected stdout) cases (LiveCodeBench ``code_generation_lite``,
  ``public_test_cases`` + ``private_test_cases``, testtype ``stdin`` only).

Image. The base is pinned by digest: ``python:3.12-slim`` index digest read on 2026-12-30 with
``docker buildx imagetools inspect python:3.12-slim`` (linux/amd64 = 3.12.16-slim-trixie). The
MBPP+ tests need numpy, which the slim image does not have, so the sandbox image is built from
that pinned base plus numpy 2.6.0 pinned by wheel hash (https://pypi.org/pypi/numpy/json, read
2026-12-30; cp312 manylinux x86_64 and aarch64). Build once, with network (free, public):
``Sandbox().build_image()`` or ``docker build -t <IMAGE> -`` fed ``DOCKERFILE``. Runs use
``--pull never``, so a run never touches the network and the image is fixed.

Rule 3: results and errors carry status codes and counts only, never code, test text or output.
The harness inside the container checks results with per-run random nonces, so model code that
exits early (``sys.exit(0)``, ``os._exit(0)``) cannot pass. This defends against accidents, not
against code written to attack the harness; the container limits are the security boundary.
"""

from __future__ import annotations

import ast
import base64
import io
import json
import logging
import os
import pickle
import re
import secrets
import shutil
import subprocess
import tempfile
import time
import zlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

log = logging.getLogger(__name__)

# docker buildx imagetools inspect python:3.12-slim (2026-12-30): OCI index digest.
BASE_IMAGE = (
    "python:3.12-slim@sha256:df5f432ededef71dda688441d1e57f631b2427541ac6cce5cf65da41745d3f76"
)
BASE_IMAGE_SOURCE = "docker buildx imagetools inspect python:3.12-slim (read 2026-12-30)"
# https://pypi.org/pypi/numpy/json (read 2026-12-30): numpy 2.6.0 cp312 manylinux wheels.
NUMPY_REQUIREMENT = (
    "numpy==2.6.0"
    " --hash=sha256:9c1737987e8ec612b39a357447e3a6a4d5dbb385b05aa234ea913b2dacd3ecf4"
    " --hash=sha256:15da4b65ce6dec765761d0c82586a3af717ea968b87b7bc7c1e86652245508e4"
)
IMAGE = "ecoroute-m2-sandbox:py3.12-slim-df5f432e-numpy2.6.0"
SANDBOX_USER = "65534:65534"  # nobody:nogroup in the Debian base
DOCKERFILE = f"""FROM {BASE_IMAGE}
RUN printf '%s\\n' '{NUMPY_REQUIREMENT}' > /tmp/req.txt \\
 && pip install --no-cache-dir --no-deps --only-binary=:all: --require-hashes -r /tmp/req.txt \\
 && rm /tmp/req.txt
USER {SANDBOX_USER}
"""

DOCKER = "docker"
TASK_MOUNT = "/task"
STATUSES = ("pass", "fail", "timeout", "error", "no_code")
_DOCKER_SUBCOMMANDS = ("info", "image", "build", "run", "kill", "rm")


class SandboxError(RuntimeError):
    """The sandbox could not grade (an infrastructure problem, not a model failure)."""


class DockerUnavailable(SandboxError):
    """No Docker CLI, no daemon or no sandbox image: grading is refused, never run on the host."""


class HostExecutionRefused(SandboxError):
    """Something asked to run a program outside the isolated Docker container."""


class TestFormatError(ValueError):
    """A dataset row's hidden tests could not be parsed into a supported format."""

    __test__ = False  # not a pytest class


_NO_DAEMON = (
    "Docker daemon is not running or not reachable (`docker info` failed). Model code runs only "
    "inside Docker and never on this machine, so code grading is refused. Start Docker Desktop "
    "(or dockerd), check that `docker info` works, then build the sandbox image once with "
    "Sandbox().build_image()."
)
_NO_CLI = (
    "Docker CLI not found on PATH. Model code runs only inside Docker and never on this machine, "
    "so code grading is refused. Install Docker, start the daemon, check `docker info`."
)


# ---------------------------------------------------------------- limits


@dataclass(frozen=True)
class Limits:
    """Container limits. The wall time of one run scales with the number of test cases."""

    cpus: float = 1.0
    memory_mb: int = 512
    pids: int = 64
    tmpfs_mb: int = 64
    case_timeout_s: float = 10.0  # one stdin case, or the whole assert test file
    startup_s: float = 20.0  # container start and interpreter start
    max_wall_s: float = 900.0

    def __post_init__(self) -> None:
        for name in ("cpus", "case_timeout_s", "startup_s", "max_wall_s"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not value > 0:
                raise ValueError(f"{name} must be a positive number")
        for name in ("memory_mb", "pids", "tmpfs_mb"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.memory_mb < 6:
            raise ValueError("memory_mb must be at least 6 (Docker's minimum)")

    def wall_timeout(self, n_cases: int) -> float:
        return min(self.max_wall_s, self.startup_s + self.case_timeout_s * max(1, n_cases))


# ---------------------------------------------------------------- hidden-test formats


@runtime_checkable
class HiddenTests(Protocol):
    """A task's hidden tests: the files written to the read-only task mount."""

    kind: str

    def n_cases(self) -> int: ...

    def files(self) -> dict[str, str]: ...


@dataclass(frozen=True)
class AssertTests:
    """Python test code (asserts) run after the solution in the same namespace (MBPP+)."""

    code: str
    kind: str = "assert"

    def __post_init__(self) -> None:
        if not isinstance(self.code, str) or not self.code.strip():
            raise TestFormatError("assert tests must be non-empty Python code")

    def n_cases(self) -> int:
        return 1

    def files(self) -> dict[str, str]:
        return {"tests.py": self.code}


@dataclass(frozen=True)
class StdioCase:
    input: str
    output: str


@dataclass(frozen=True)
class StdioTests:
    """(stdin, expected stdout) cases; every case must match (LiveCodeBench, stdin tests)."""

    cases: tuple[StdioCase, ...]
    kind: str = "stdio"

    def __post_init__(self) -> None:
        if not self.cases:
            raise TestFormatError("stdio tests need at least one case")
        for case in self.cases:
            if not isinstance(case, StdioCase) or not isinstance(case.input, str) or not (
                isinstance(case.output, str)
            ):
                raise TestFormatError("each stdio case needs a string input and output")

    def n_cases(self) -> int:
        return len(self.cases)

    def files(self) -> dict[str, str]:
        cases = [{"input": c.input, "output": c.output} for c in self.cases]
        return {"cases.json": json.dumps(cases)}


def parse_mbppplus(row: Mapping[str, Any]) -> AssertTests:
    """MBPP+ (evalplus/mbppplus): hidden tests = ``test_imports`` + ``test`` (the plus inputs)."""
    test = row.get("test")
    if not isinstance(test, str) or not test.strip():
        raise TestFormatError("mbppplus row has no `test` code")
    imports = row.get("test_imports") or []
    if not isinstance(imports, (list, tuple)) or not all(isinstance(i, str) for i in imports):
        raise TestFormatError("mbppplus `test_imports` must be a list of strings")
    return AssertTests(code="\n".join([*imports, test]) + "\n")


class _PlainDataUnpickler(pickle.Unpickler):
    """Unpickles plain data only: any class or function reference is refused (no code runs)."""

    def find_class(self, module: str, name: str) -> Any:
        raise TestFormatError("pickled test data may contain plain data only")


def _decode_lcb_cases(value: Any) -> list:
    if value is None or value == "":
        return []
    if isinstance(value, list):
        return value
    if not isinstance(value, str):
        raise TestFormatError("livecodebench test cases must be a JSON string or a list")
    try:
        decoded = json.loads(value)
    except json.JSONDecodeError:
        # private_test_cases: base64(zlib(pickle(json string))). Unpickled without globals.
        try:
            raw = zlib.decompress(base64.b64decode(value, validate=True))
            inner = _PlainDataUnpickler(io.BytesIO(raw)).load()
        except TestFormatError:
            raise
        except (ValueError, TypeError, EOFError, IndexError, KeyError, AttributeError,
                zlib.error, pickle.UnpicklingError):  # fmt: skip
            raise TestFormatError("livecodebench test cases could not be decoded") from None
        if isinstance(inner, bytes):
            inner = inner.decode("utf-8")
        if not isinstance(inner, str):
            raise TestFormatError("livecodebench private cases must decode to a JSON string")
        try:
            decoded = json.loads(inner)
        except json.JSONDecodeError:
            raise TestFormatError("livecodebench private cases are not valid JSON") from None
    if not isinstance(decoded, list):
        raise TestFormatError("livecodebench test cases must be a list")
    return decoded


def parse_livecodebench(row: Mapping[str, Any]) -> StdioTests:
    """LiveCodeBench code_generation_lite: all public + private cases, stdin tests only."""
    cases = []
    for field_name in ("public_test_cases", "private_test_cases"):
        for case in _decode_lcb_cases(row.get(field_name)):
            if not isinstance(case, Mapping):
                raise TestFormatError("each livecodebench case must be an object")
            if case.get("testtype", "stdin") != "stdin":
                raise TestFormatError(
                    "livecodebench functional (call-based) tests are not supported: stdin only"
                )
            inp, out = case.get("input"), case.get("output")
            if not isinstance(inp, str) or not isinstance(out, str):
                raise TestFormatError("each livecodebench case needs string input and output")
            cases.append(StdioCase(inp, out))
    if not cases:
        raise TestFormatError("livecodebench row has no test cases")
    return StdioTests(tuple(cases))


PARSERS = {"mbppplus": parse_mbppplus, "livecodebench": parse_livecodebench}


def parse_tests(dataset: str, row: Mapping[str, Any]) -> HiddenTests:
    """Hidden tests of one dataset row; ``dataset`` is a configs/m2.yaml code choice."""
    try:
        parser = PARSERS[dataset]
    except KeyError:
        raise TestFormatError(f"unknown code dataset {dataset!r}; choices: {sorted(PARSERS)}")
    return parser(row)


_FENCE = re.compile(r"```[ \t]*([A-Za-z0-9_+.-]*)[^\n]*\n(.*?)```", re.DOTALL)
_PYTHON_TAGS = ("python", "py", "python3", "")


def extract_code(answer: str) -> str | None:
    """The first Python (or untagged) fenced code block of an answer, or None."""
    if not isinstance(answer, str):
        return None
    for match in _FENCE.finditer(answer):
        if match.group(1).lower() in _PYTHON_TAGS and match.group(2).strip():
            return match.group(2)
    return None


# ---------------------------------------------------------------- runners (docker only)


@dataclass(frozen=True)
class RunOutput:
    returncode: int
    stdout: str
    stderr: str


class RunnerTimeout(Exception):
    """The docker client process passed its time limit (the container may still be running)."""


class Runner(Protocol):
    def run(
        self, argv: Sequence[str], *, timeout: float, input: str | None = None
    ) -> RunOutput: ...


_RUN_VALUE_OPTIONS = frozenset(
    {"--name", "--network", "--cpus", "--memory", "--memory-swap", "--pids-limit", "--tmpfs",
     "--user", "--cap-drop", "--security-opt", "--pull", "--mount", "--workdir", "--env",
     "--entrypoint"}
)  # fmt: skip
_RUN_FLAG_OPTIONS = frozenset({"--rm", "-i", "--read-only"})


def check_run_command(argv: Sequence[str]) -> None:
    """Refuse any ``docker run`` that does not meet the isolation policy (HostExecutionRefused)."""

    def refuse(why: str) -> None:
        raise HostExecutionRefused(f"docker run refused: {why}")

    if len(argv) < 3 or argv[0] != DOCKER or argv[1] != "run":
        refuse("not a docker run command")
    opts: dict[str, list[str]] = {}
    flags: set[str] = set()
    i = 2
    while i < len(argv) and argv[i].startswith("-"):
        tok = argv[i]
        if tok in _RUN_FLAG_OPTIONS:
            flags.add(tok)
            i += 1
        elif tok in _RUN_VALUE_OPTIONS and i + 1 < len(argv):
            opts.setdefault(tok, []).append(argv[i + 1])
            i += 2
        else:
            refuse(f"option {tok.split('=')[0]!r} is not allowed")
    if i >= len(argv):
        refuse("no image")

    def one(name: str) -> str:
        values = opts.get(name, [])
        if len(values) != 1:
            refuse(f"{name} must be given exactly once")
        return values[0]

    if one("--network") != "none":
        refuse("--network must be none")
    for name in ("--cpus", "--memory", "--memory-swap", "--pids-limit"):
        if not one(name):
            refuse(f"{name} must be set")
    if one("--memory-swap") != one("--memory"):
        refuse("--memory-swap must equal --memory (no swap)")
    if not {"--rm", "--read-only"} <= flags:
        refuse("--rm and --read-only are required")
    user = one("--user")
    if user.split(":")[0] in ("", "0", "root"):
        refuse("the container user must not be root")
    if one("--cap-drop") != "ALL":
        refuse("--cap-drop ALL is required")
    if "no-new-privileges" not in opts.get("--security-opt", []):
        refuse("--security-opt no-new-privileges is required")
    if one("--pull") != "never":
        refuse("--pull never is required")
    mount = one("--mount").split(",")
    if f"target={TASK_MOUNT}" not in mount or "readonly" not in mount or "type=bind" not in mount:
        refuse(f"the task files must be a read-only bind mount at {TASK_MOUNT}")


class DockerCLI:
    """The one real runner: it runs the ``docker`` binary and nothing else."""

    def __init__(self, binary: str = DOCKER):
        if binary != DOCKER:
            raise HostExecutionRefused("the runner starts the docker CLI only")

    def run(self, argv: Sequence[str], *, timeout: float, input: str | None = None) -> RunOutput:
        argv = list(argv)
        if not argv or argv[0] != DOCKER:
            raise HostExecutionRefused(
                "refused to run a program on the host: only the docker CLI may be started"
            )
        if len(argv) < 2 or argv[1] not in _DOCKER_SUBCOMMANDS:
            raise HostExecutionRefused("refused: docker subcommand not allowed")
        if argv[1] == "run":
            check_run_command(argv)
        path = shutil.which(DOCKER)
        if path is None:
            raise DockerUnavailable(_NO_CLI)
        try:
            done = subprocess.run(  # argv[0] is the docker CLI, checked above
                [path, *argv[1:]], input=input, capture_output=True, text=True,
                encoding="utf-8", errors="replace", timeout=timeout, check=False,
            )  # fmt: skip
        except subprocess.TimeoutExpired:
            raise RunnerTimeout(argv[1]) from None
        except OSError:
            raise DockerUnavailable(_NO_CLI) from None
        return RunOutput(done.returncode, done.stdout or "", done.stderr or "")


def make_sandbox(backend: str = "docker", **kwargs: Any) -> Sandbox:
    """The sandbox for a backend name. Only ``docker`` exists: no host execution backend."""
    if backend != "docker":
        raise HostExecutionRefused(
            f"backend {backend!r} refused: model code runs only inside Docker, never on the host"
        )
    return Sandbox(**kwargs)


# ---------------------------------------------------------------- the harness (in the container)

# Runs as the container's main process. It is trusted code; the model's code only ever runs in
# child processes it starts, with a fresh nonce per child, inside the same container.
HARNESS = r'''
import json, os, secrets, signal, subprocess, sys
from decimal import Decimal, InvalidOperation

TASK = "/task"
CHILD_ENV = {"PATH": "/usr/local/bin:/usr/bin:/bin", "HOME": "/tmp", "LANG": "C.UTF-8",
             "PYTHONDONTWRITEBYTECODE": "1", "PYTHONHASHSEED": "0"}
ASSERT_RUNNER = """
import os, sys
nonce = sys.stdin.readline().strip()
sys.stdin.close()
sys.stdin = open(os.devnull)
src = open("/task/solution.py", encoding="utf-8").read()
tests = open("/task/tests.py", encoding="utf-8").read()
ns = {"__name__": "__solution__", "__builtins__": __builtins__}
try:
    exec(compile(src, "solution.py", "exec"), ns)
    exec(compile(tests, "tests.py", "exec"), ns)
except BaseException:
    os._exit(1)
sys.stdout.flush()
os.write(1, ("\\n" + nonce + "\\n").encode())
os._exit(0)
"""


def _tokens(text):
    return [line.split() for line in text.strip().splitlines()]


def same_output(got, expected):
    """Line by line, whitespace-separated tokens; numeric tokens compare as decimals."""
    a, b = _tokens(got), _tokens(expected)
    if len(a) != len(b):
        return False
    for la, lb in zip(a, b):
        if len(la) != len(lb):
            return False
        for x, y in zip(la, lb):
            if x == y:
                continue
            try:
                if Decimal(x) != Decimal(y):
                    return False
            except (InvalidOperation, ValueError):
                return False
    return True


def run_child(argv, stdin_text, timeout):
    proc = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.DEVNULL, cwd="/tmp", env=CHILD_ENV,
                            start_new_session=True)
    try:
        out, _ = proc.communicate(stdin_text.encode("utf-8"), timeout=timeout)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except OSError:
            pass
        proc.kill()
        proc.communicate()
        return "timeout", b""
    return proc.returncode, out


def grade(spec):
    timeout = spec["case_timeout_s"]
    if spec["kind"] == "assert":
        nonce = secrets.token_hex(16)
        rc, out = run_child([sys.executable, "-I", "-c", ASSERT_RUNNER], nonce + "\n", timeout)
        if rc == "timeout":
            return "timeout", 0, 1
        ok = rc == 0 and out.rstrip().endswith(nonce.encode())
        return ("pass" if ok else "fail"), int(ok), 1
    with open(os.path.join(TASK, "cases.json"), encoding="utf-8") as f:
        cases = json.load(f)
    passed = 0
    for case in cases:
        rc, out = run_child([sys.executable, "-I", os.path.join(TASK, "solution.py")],
                            case["input"], timeout)
        if rc == "timeout":
            return "timeout", passed, len(cases)
        if rc != 0 or not same_output(out.decode("utf-8", "replace"), case["output"]):
            return "fail", passed, len(cases)
        passed += 1
    return "pass", passed, len(cases)


def main():
    nonce = sys.stdin.readline().strip()
    with open(os.path.join(TASK, "spec.json"), encoding="utf-8") as f:
        spec = json.load(f)
    try:
        status, passed, total = grade(spec)
    except Exception:
        status, passed, total = "error", 0, 0
    sys.stdout.write(json.dumps({"nonce": nonce, "status": status, "cases_passed": passed,
                                 "cases": total}) + "\n")
    sys.stdout.flush()


if __name__ == "__main__":
    main()
'''


# ---------------------------------------------------------------- the sandbox (host side)


@dataclass(frozen=True)
class SandboxResult:
    """pass@1 of one solution. Holds status codes and counts only (rule 3)."""

    status: str
    cases_passed: int = 0
    cases: int = 0
    wall_s: float = 0.0

    def __post_init__(self) -> None:
        if self.status not in STATUSES:
            raise ValueError(f"unknown sandbox status {self.status!r}")

    @property
    def passed(self) -> bool:
        return self.status == "pass"

    @property
    def q(self) -> float:
        return 1.0 if self.passed else 0.0


class Sandbox:
    """Grades code against hidden tests in an isolated Docker container (never on the host)."""

    def __init__(
        self, runner: Runner | None = None, *, image: str = IMAGE, limits: Limits | None = None
    ):
        self.runner: Runner = runner if runner is not None else DockerCLI()
        self.image = image
        self.limits = limits if limits is not None else Limits()
        self.image_id: str | None = None

    # -- availability

    def _docker(self, *args: str, timeout: float = 60.0, input: str | None = None) -> RunOutput:
        try:
            return self.runner.run([DOCKER, *args], timeout=timeout, input=input)
        except RunnerTimeout:
            raise DockerUnavailable(f"`docker {args[0]}` timed out. {_NO_DAEMON}") from None

    def daemon_ok(self) -> bool:
        """``docker info`` succeeds. A missing CLI raises DockerUnavailable with its own message."""
        argv = [DOCKER, "info", "--format", "{{.ServerVersion}}"]
        try:
            return self.runner.run(argv, timeout=30).returncode == 0
        except RunnerTimeout:
            return False

    def check(self) -> str:
        """Refuse cleanly unless the daemon is up and the sandbox image exists; its image id."""
        if self.image_id is not None:
            return self.image_id
        if not self.daemon_ok():
            raise DockerUnavailable(_NO_DAEMON)
        out = self._docker("image", "inspect", "--format", "{{.Id}}", self.image, timeout=30)
        if out.returncode != 0 or not out.stdout.strip():
            raise DockerUnavailable(
                f"sandbox image {self.image} not found. Build it once (pulls the pinned base "
                f"{BASE_IMAGE} and numpy; free, needs network): Sandbox().build_image(), or "
                f"`docker build -t {self.image} -` with ecoroute.m2.sandbox.DOCKERFILE on stdin."
            )
        self.image_id = out.stdout.strip()
        return self.image_id

    def build_image(self, timeout: float = 900.0) -> str:
        """Build the sandbox image from the pinned base (network at build time only)."""
        if not self.daemon_ok():
            raise DockerUnavailable(_NO_DAEMON)
        out = self._docker("build", "-t", self.image, "-", timeout=timeout, input=DOCKERFILE)
        if out.returncode != 0:
            raise SandboxError(f"docker build of {self.image} failed (exit {out.returncode})")
        self.image_id = None
        return self.check()

    # -- running

    def command(self, task_dir: str, name: str) -> list[str]:
        """The full ``docker run`` command line (checked by check_run_command)."""
        if "," in task_dir or "=" in task_dir:
            raise SandboxError("the task directory path must not contain ',' or '='")
        lim = self.limits
        argv = [
            DOCKER, "run", "--rm", "-i", "--name", name,
            "--network", "none",
            "--cpus", f"{lim.cpus:g}",
            "--memory", f"{lim.memory_mb}m", "--memory-swap", f"{lim.memory_mb}m",
            "--pids-limit", str(lim.pids),
            "--read-only", "--tmpfs", f"/tmp:rw,nosuid,nodev,size={lim.tmpfs_mb}m",
            "--user", SANDBOX_USER,
            "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
            "--pull", "never",
            "--mount", f"type=bind,source={task_dir},target={TASK_MOUNT},readonly",
            "--workdir", "/tmp",
            "--env", "PYTHONDONTWRITEBYTECODE=1",
            "--entrypoint", "python",
            self.image, "-I", f"{TASK_MOUNT}/harness.py",
        ]  # fmt: skip
        check_run_command(argv)
        return argv

    def _remove(self, name: str) -> None:
        """Kill and remove a container that did not stop; refuse to continue if it survives."""
        try:
            self._docker("kill", name, timeout=30)
        except DockerUnavailable:
            pass
        out = self._docker("rm", "-f", name, timeout=30)
        if out.returncode != 0 and "no such container" not in out.stderr.lower():
            raise SandboxError(f"container {name} could not be removed; remove it by hand")

    def run_tests(self, code: str | None, tests: HiddenTests) -> SandboxResult:
        """pass@1 of ``code`` against ``tests``, inside Docker. No daemon: DockerUnavailable."""
        if not isinstance(tests, HiddenTests):
            raise TypeError("tests must be AssertTests or StdioTests")
        self.check()
        n = tests.n_cases()
        if code is None or not code.strip():
            return SandboxResult("no_code", 0, n)
        files = {
            "harness.py": HARNESS,
            "solution.py": code,
            "spec.json": json.dumps(
                {"kind": tests.kind, "case_timeout_s": self.limits.case_timeout_s}
            ),
            **tests.files(),
        }
        wall = self.limits.wall_timeout(n)
        name = f"ecoroute-sbx-{secrets.token_hex(8)}"
        nonce = secrets.token_hex(16)
        task_dir = tempfile.mkdtemp(prefix="ecoroute-sbx-")
        start = time.monotonic()
        try:
            for fname, content in files.items():
                path = Path(task_dir) / fname
                path.write_text(content, encoding="utf-8", newline="\n")
                os.chmod(path, 0o644)
            os.chmod(task_dir, 0o755)
            argv = self.command(task_dir, name)
            try:
                out = self.runner.run(argv, timeout=wall, input=nonce + "\n")
            except RunnerTimeout:
                self._remove(name)
                return SandboxResult("timeout", 0, n, time.monotonic() - start)
        finally:
            shutil.rmtree(task_dir, ignore_errors=True)
        elapsed = time.monotonic() - start
        if out.returncode in (125, 126, 127):
            # Docker itself failed (daemon gone, image missing, bad option): not the model's fault.
            raise SandboxError(f"docker could not run the sandbox container (exit {out.returncode})")
        report = _find_report(out.stdout, nonce)
        if report is None:
            # Harness killed (memory limit: exit 137) or output lost: the solution fails.
            return SandboxResult("error", 0, n, elapsed)
        status = report.get("status")
        if status not in ("pass", "fail", "timeout", "error"):
            status = "error"
        passed = report.get("cases_passed")
        passed = passed if isinstance(passed, int) and not isinstance(passed, bool) else 0
        return SandboxResult(status, max(0, min(passed, n)), n, elapsed)

    def grade(self, answer: str, tests: HiddenTests) -> SandboxResult:
        """pass@1 of a model answer: the first Python code block is run (protocol, 5)."""
        return self.run_tests(extract_code(answer), tests)


def _find_report(stdout: str, nonce: str) -> dict | None:
    for line in reversed(stdout.splitlines()):
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            data = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(data, dict) and data.get("nonce") == nonce:
            return data
    return None


# ---------------------------------------------------------------- D17: task validity

# Why a code task is excluded (docs/m2-protocol.md, D17), as short codes. A task is valid when its
# reference solution passes at the standard limits and its tests fail the broken solution.
VALIDITY_REASONS = (
    "timeout",  # the reference times out at the standard limits
    "memory",  # the reference fails (no timeout) at the standard limits, passes with more memory
    "reference_fail",  # the reference fails the tests (and more memory does not help)
    "reference_error",  # the reference crashes or is killed (and more memory does not help)
    "no_reference",  # the task has no reference solution
    "no_tested_function",  # no reference function is called by the first test: no broken check
    "vacuous_test",  # the tests accept the broken solution
)
# Diagnosis only (never used to grade or to decide validity): a reference that fails at the
# standard limits without a timeout is run once more with this memory, and this case timeout so
# that a slower run with more memory is not cut short, to tell a memory failure from any other.
DIAGNOSE_MEMORY_MB = 4096
DIAGNOSE_CASE_TIMEOUT_S = 60.0


def tested_function(reference: str, first_test: str) -> str | None:
    """The first top-level function of the reference that the first test calls, or None."""
    try:
        defined = {n.name for n in ast.parse(reference).body if isinstance(n, ast.FunctionDef)}
        test = ast.parse(first_test)
    except SyntaxError:
        return None
    for node in ast.walk(test):
        is_call = isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
        if is_call and node.func.id in defined:
            return node.func.id
    return None


def broken_solution(reference: str, name: str) -> str:
    """The reference plus a redefinition of the tested function that returns object()."""
    return f"{reference.rstrip()}\n\n\ndef {name}(*args, **kwargs):\n    return object()\n"


@dataclass(frozen=True)
class TaskValidity:
    """D17 check of one code task: sandbox status codes and a short reason only (rule 3)."""

    reference: str  # status of the reference solution at the standard limits
    broken: str  # status of the broken solution, or "no_tested_function"
    reason: str | None  # None: valid; else one of VALIDITY_REASONS

    def __post_init__(self) -> None:
        if self.reason is not None and self.reason not in VALIDITY_REASONS:
            raise ValueError(f"unknown validity reason {self.reason!r}")

    @property
    def valid(self) -> bool:
        return self.reason is None


def task_validity(box: Sandbox, dataset: str, private: Mapping[str, Any]) -> TaskValidity:
    """D17: run a task's reference solution and its broken solution in ``box`` (the standard
    limits). A reference that fails without a timeout is run once more with the memory raised
    to DIAGNOSE_MEMORY_MB and the case timeout to DIAGNOSE_CASE_TIMEOUT_S (every other limit and
    the isolation unchanged), only to name the reason; that run never decides validity."""
    tests = parse_tests(dataset, private)
    ref = str(private.get("reference_code") or "")
    first = (list(private.get("test_list") or []) or [""])[0]
    name = tested_function(ref, first)
    ref_status = box.run_tests(ref, tests).status
    broken = "no_tested_function" if name is None else (
        box.run_tests(broken_solution(ref, name), tests).status)  # fmt: skip
    if ref_status == "pass":
        if name is None:
            return TaskValidity(ref_status, broken, "no_tested_function")
        return TaskValidity(ref_status, broken, "vacuous_test" if broken == "pass" else None)
    if ref_status == "timeout":
        reason = "timeout"
    elif ref_status == "no_code":
        reason = "no_reference"
    else:
        more = replace(box.limits, memory_mb=max(box.limits.memory_mb, DIAGNOSE_MEMORY_MB),
                       case_timeout_s=max(box.limits.case_timeout_s, DIAGNOSE_CASE_TIMEOUT_S))
        diag = Sandbox(box.runner, image=box.image, limits=more)
        diag.image_id = box.image_id
        passed_with_more = diag.run_tests(ref, tests).status == "pass"
        reason = "memory" if passed_with_more else f"reference_{ref_status}"
    return TaskValidity(ref_status, broken, reason)


__all__ = [
    "BASE_IMAGE",
    "DIAGNOSE_CASE_TIMEOUT_S",
    "DIAGNOSE_MEMORY_MB",
    "DOCKERFILE",
    "IMAGE",
    "VALIDITY_REASONS",
    "AssertTests",
    "DockerCLI",
    "DockerUnavailable",
    "HiddenTests",
    "HostExecutionRefused",
    "Limits",
    "RunOutput",
    "Runner",
    "RunnerTimeout",
    "Sandbox",
    "SandboxError",
    "SandboxResult",
    "StdioCase",
    "StdioTests",
    "TaskValidity",
    "TestFormatError",
    "broken_solution",
    "check_run_command",
    "extract_code",
    "make_sandbox",
    "parse_livecodebench",
    "parse_mbppplus",
    "parse_tests",
    "task_validity",
    "tested_function",
]
