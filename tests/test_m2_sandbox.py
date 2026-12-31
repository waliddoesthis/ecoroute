"""Code sandbox (task 7). Unit tests use a fake runner: nothing runs, no network, no Docker.

The integration test at the end runs real containers and is skipped when `docker info` fails.
"""

import base64
import itertools
import json
import pickle
import shutil
import subprocess
import zlib

import pytest

from ecoroute.m2 import sandbox as sb
from ecoroute.m2.sandbox import (
    BASE_IMAGE,
    DOCKERFILE,
    AssertTests,
    DockerCLI,
    DockerUnavailable,
    HostExecutionRefused,
    Limits,
    RunnerTimeout,
    RunOutput,
    Sandbox,
    SandboxError,
    SandboxResult,
    StdioCase,
    StdioTests,
    TestFormatError,
    check_run_command,
    extract_code,
    make_sandbox,
    parse_livecodebench,
    parse_mbppplus,
    parse_tests,
)

ASSERT = AssertTests("assert add(1, 2) == 3\n")
STDIO = StdioTests((StdioCase("1 2\n", "3\n"), StdioCase("2 2\n", "4\n")))


class FakeRunner:
    """Records every argv; answers docker subcommands from a table. Runs nothing."""

    def __init__(self, info_rc=0, image_rc=0, run=None, rm_rc=0):
        self.calls = []
        self.info_rc, self.image_rc, self.rm_rc = info_rc, image_rc, rm_rc
        self.run_handler = run
        self.seen_files = None

    def run(self, argv, *, timeout, input=None):
        argv = list(argv)
        self.calls.append((argv, timeout, input))
        assert argv[0] == "docker", "the sandbox must only ever start the docker CLI"
        sub = argv[1]
        if sub == "info":
            return RunOutput(self.info_rc, "28.4.0\n" if self.info_rc == 0 else "", "")
        if sub == "image":
            return RunOutput(self.image_rc, "sha256:abc\n" if self.image_rc == 0 else "", "")
        if sub == "run":
            check_run_command(argv)  # the command really meets the policy
            mount = argv[argv.index("--mount") + 1]
            source = dict(p.split("=", 1) for p in mount.split(",") if "=" in p)["source"]
            from pathlib import Path

            self.seen_files = {p.name: p.read_text(encoding="utf-8") for p in Path(source).iterdir()}
            return self.run_handler(argv, timeout, input)
        if sub in ("kill", "rm"):
            return RunOutput(self.rm_rc if sub == "rm" else 0, "", "")
        raise AssertionError(f"unexpected docker subcommand {sub}")

    def subs(self):
        return [c[0][1] for c in self.calls]


def harness_says(status, cases_passed=0, cases=1, nonce_ok=True):
    def handler(argv, timeout, input):
        nonce = input.strip() if nonce_ok else "wrong"
        line = json.dumps({"nonce": nonce, "status": status, "cases_passed": cases_passed,
                           "cases": cases})  # fmt: skip
        return RunOutput(0, "noise\n" + line + "\n", "")

    return handler


# ---------------------------------------------------------------- command line


def test_command_has_network_none_and_all_limits():
    box = Sandbox(FakeRunner(), limits=Limits(cpus=1.5, memory_mb=256, pids=32, tmpfs_mb=16))
    argv = box.command("/tmp/task", "ecoroute-sbx-x")
    pairs = list(itertools.pairwise(argv))
    assert argv[:2] == ["docker", "run"]
    for pair in [("--network", "none"), ("--cpus", "1.5"), ("--memory", "256m"),
                 ("--memory-swap", "256m"), ("--pids-limit", "32"), ("--cap-drop", "ALL"),
                 ("--security-opt", "no-new-privileges"), ("--pull", "never"),
                 ("--user", "65534:65534"), ("--name", "ecoroute-sbx-x")]:  # fmt: skip
        assert pair in pairs, pair
    assert "--read-only" in argv and "--rm" in argv
    assert ("--mount", "type=bind,source=/tmp/task,target=/task,readonly") in pairs
    assert any(a == "--tmpfs" and b.startswith("/tmp:") and "size=16m" in b for a, b in pairs)
    assert sb.IMAGE in argv
    assert "--privileged" not in argv and "-v" not in argv and "--cap-add" not in argv


def test_image_base_is_pinned_by_digest():
    assert BASE_IMAGE.startswith("python:3.12-slim@sha256:") and len(BASE_IMAGE.split(":")[-1]) == 64
    assert DOCKERFILE.startswith(f"FROM {BASE_IMAGE}\n")
    assert "--require-hashes" in DOCKERFILE and "USER 65534:65534" in DOCKERFILE


@pytest.mark.parametrize(
    "edit",
    [
        lambda a: a.__setitem__(a.index("--network") + 1, "bridge"),
        lambda a: a.__setitem__(a.index("--user") + 1, "0:0"),
        lambda a: a.__setitem__(a.index("--user") + 1, "root"),
        lambda a: a.__setitem__(a.index("--cap-drop") + 1, "NET_RAW"),
        lambda a: a.__setitem__(a.index("--memory-swap") + 1, "4g"),
        lambda a: a.remove("--read-only"),
        lambda a: a.insert(2, "--privileged"),
        lambda a: a.__setitem__(slice(2, 2), ["-v", "/:/host"]),
        lambda a: a.insert(2, "--cap-add=SYS_ADMIN"),
        lambda a: a.__setitem__(a.index("--mount") + 1, "type=bind,source=/x,target=/task"),
        lambda a: a.__setitem__(a.index("--pull") + 1, "always"),
        lambda a: a.__setitem__(slice(2, 2), ["--network", "host"]),
    ],
)
def test_policy_refuses_weakened_commands(edit):
    argv = Sandbox(FakeRunner()).command("/tmp/task", "n")
    edit(argv)
    with pytest.raises(HostExecutionRefused):
        check_run_command(argv)


def test_limits_validate_and_wall_scales():
    lim = Limits(case_timeout_s=2, startup_s=10, max_wall_s=30)
    assert lim.wall_timeout(1) == 12 and lim.wall_timeout(5) == 20 and lim.wall_timeout(100) == 30
    for bad in ({"cpus": 0}, {"memory_mb": 0}, {"pids": -1}, {"case_timeout_s": float("nan")},
                {"memory_mb": 1.5}, {"pids": True}):  # fmt: skip
        with pytest.raises(ValueError):
            Limits(**bad)


# ---------------------------------------------------------------- refusals


def test_no_daemon_refuses_cleanly_and_runs_nothing():
    runner = FakeRunner(info_rc=1)
    box = Sandbox(runner)
    with pytest.raises(DockerUnavailable) as exc:
        box.run_tests("def add(a, b): return a + b", ASSERT)
    msg = str(exc.value)
    assert "docker info" in msg and "never on this machine" in msg and "Docker Desktop" in msg
    assert "run" not in runner.subs()
    assert box.daemon_ok() is False


def test_info_timeout_is_no_daemon():
    class Hang(FakeRunner):
        def run(self, argv, *, timeout, input=None):
            if argv[1] == "info":
                raise RunnerTimeout("info")
            return super().run(argv, timeout=timeout, input=input)

    with pytest.raises(DockerUnavailable):
        Sandbox(Hang()).check()


def test_missing_image_refuses_with_build_instructions():
    runner = FakeRunner(image_rc=1)
    with pytest.raises(DockerUnavailable) as exc:
        Sandbox(runner).run_tests("x = 1", ASSERT)
    assert "build_image" in str(exc.value) and BASE_IMAGE in str(exc.value)
    assert "run" not in runner.subs()


def test_missing_cli_refuses(monkeypatch):
    monkeypatch.setattr(sb.shutil, "which", lambda name: None)
    monkeypatch.setattr(sb.subprocess, "run", _no_subprocess)
    with pytest.raises(DockerUnavailable, match="Docker CLI not found"):
        Sandbox().check()


def _no_subprocess(*args, **kwargs):
    raise AssertionError("subprocess must not be started")


@pytest.mark.parametrize("backend", ["host", "subprocess", "local", "python", ""])
def test_host_backends_are_refused(backend):
    with pytest.raises(HostExecutionRefused):
        make_sandbox(backend)


def test_make_sandbox_docker_only():
    assert isinstance(make_sandbox("docker", runner=FakeRunner()), Sandbox)


@pytest.mark.parametrize(
    "argv",
    [
        ["python", "-c", "print(1)"],
        ["sh", "-c", "echo hi"],
        ["/usr/bin/docker", "run", "x"],
        ["docker", "exec", "c", "sh"],
        ["docker", "run", "python:3.12-slim", "python", "-c", "1"],  # no isolation flags
        [],
    ],
)
def test_runner_refuses_host_execution(monkeypatch, argv):
    monkeypatch.setattr(sb.subprocess, "run", _no_subprocess)
    with pytest.raises(HostExecutionRefused):
        DockerCLI().run(argv, timeout=5)


def test_runner_binary_is_docker_only():
    with pytest.raises(HostExecutionRefused):
        DockerCLI("python")


def test_runner_passes_checked_docker_command(monkeypatch):
    seen = {}

    def fake_run(argv, **kwargs):
        seen["argv"], seen["kw"] = argv, kwargs
        return subprocess.CompletedProcess(argv, 0, "ok", "")

    monkeypatch.setattr(sb.shutil, "which", lambda name: "/usr/bin/docker")
    monkeypatch.setattr(sb.subprocess, "run", fake_run)
    out = DockerCLI().run(["docker", "info"], timeout=7)
    assert out == RunOutput(0, "ok", "")
    assert seen["argv"] == ["/usr/bin/docker", "info"] and seen["kw"]["timeout"] == 7
    assert "shell" not in seen["kw"]


def test_runner_timeout_becomes_runner_timeout(monkeypatch):
    def fake_run(argv, **kwargs):
        raise subprocess.TimeoutExpired(argv, kwargs["timeout"])

    monkeypatch.setattr(sb.shutil, "which", lambda name: "/usr/bin/docker")
    monkeypatch.setattr(sb.subprocess, "run", fake_run)
    with pytest.raises(RunnerTimeout):
        DockerCLI().run(["docker", "info"], timeout=1)


# ---------------------------------------------------------------- grading with a fake runner


def test_pass_and_files_written_read_only_mount():
    runner = FakeRunner(run=harness_says("pass", 1, 1))
    res = Sandbox(runner).run_tests("def add(a, b):\n    return a + b\n", ASSERT)
    assert res.passed and res.q == 1.0 and res.status == "pass" and res.cases == 1
    files = runner.seen_files
    assert set(files) == {"harness.py", "solution.py", "spec.json", "tests.py"}
    assert files["tests.py"] == ASSERT.code
    assert json.loads(files["spec.json"]) == {"kind": "assert", "case_timeout_s": 10.0}
    _argv, timeout, stdin = runner.calls[-1]
    assert timeout == Limits().wall_timeout(1) and len(stdin.strip()) == 32


def test_stdio_files_and_partial_fail():
    runner = FakeRunner(run=harness_says("fail", 1, 2))
    res = Sandbox(runner).run_tests("print(sum(map(int, input().split())))", STDIO)
    assert not res.passed and res.q == 0.0 and (res.cases_passed, res.cases) == (1, 2)
    assert json.loads(runner.seen_files["cases.json"]) == [
        {"input": "1 2\n", "output": "3\n"}, {"input": "2 2\n", "output": "4\n"}]  # fmt: skip


def test_task_dir_is_removed_after_run():
    holder = {}

    def handler(argv, timeout, input):
        mount = argv[argv.index("--mount") + 1]
        holder["dir"] = dict(p.split("=", 1) for p in mount.split(",") if "=" in p)["source"]
        return harness_says("pass")(argv, timeout, input)

    Sandbox(FakeRunner(run=handler)).run_tests("x = 1", ASSERT)
    from pathlib import Path

    assert not Path(holder["dir"]).exists()


def test_container_timeout_is_fail_and_container_is_killed_and_removed():
    def hang(argv, timeout, input):
        raise RunnerTimeout("run")

    runner = FakeRunner(run=hang)
    res = Sandbox(runner, limits=Limits(case_timeout_s=1, startup_s=1)).run_tests("x=1", ASSERT)
    assert res.status == "timeout" and not res.passed and res.q == 0.0
    name = runner.calls[2][0][runner.calls[2][0].index("--name") + 1]
    assert runner.calls[2][1] == 2  # wall = startup + case timeout
    assert [c[0] for c in runner.calls[3:]] == [["docker", "kill", name], ["docker", "rm", "-f", name]]


def test_container_that_cannot_be_removed_raises():
    def hang(argv, timeout, input):
        raise RunnerTimeout("run")

    with pytest.raises(SandboxError, match="could not be removed"):
        Sandbox(FakeRunner(run=hang, rm_rc=1)).run_tests("x=1", ASSERT)


def test_harness_timeout_is_fail():
    res = Sandbox(FakeRunner(run=harness_says("timeout", 0, 1))).run_tests("while 1: pass", ASSERT)
    assert res.status == "timeout" and res.q == 0.0


def test_forged_or_missing_report_is_fail():
    # A report without the run's nonce (e.g. printed by model code) is ignored.
    res = Sandbox(FakeRunner(run=harness_says("pass", nonce_ok=False))).run_tests("x", ASSERT)
    assert res.status == "error" and not res.passed
    oom = Sandbox(FakeRunner(run=lambda a, t, i: RunOutput(137, "", "")))
    assert oom.run_tests("x", ASSERT).status == "error"


def test_docker_failure_is_not_a_model_fail():
    box = Sandbox(FakeRunner(run=lambda a, t, i: RunOutput(125, "", "daemon error")))
    with pytest.raises(SandboxError, match="exit 125"):
        box.run_tests("x = 1", ASSERT)


def test_no_code_block_is_fail_without_running():
    runner = FakeRunner(run=harness_says("pass"))
    res = Sandbox(runner).grade("I cannot help with that.", ASSERT)
    assert res.status == "no_code" and res.q == 0.0 and "run" not in runner.subs()


def test_grade_runs_first_python_block():
    runner = FakeRunner(run=harness_says("pass"))
    answer = "Here:\n```bash\nls\n```\n```python\ndef add(a, b):\n    return a + b\n```\n```py\nx\n```"
    assert Sandbox(runner).grade(answer, ASSERT).passed
    assert runner.seen_files["solution.py"] == "def add(a, b):\n    return a + b\n"


def test_result_holds_no_text():
    with pytest.raises(ValueError):
        SandboxResult("maybe")
    assert set(SandboxResult.__dataclass_fields__) == {"status", "cases_passed", "cases", "wall_s"}


def test_build_image_feeds_dockerfile():
    runner = FakeRunner()
    runner_run = runner.run

    def run(argv, *, timeout, input=None):
        if argv[1] == "build":
            runner.calls.append((list(argv), timeout, input))
            return RunOutput(0, "", "")
        return runner_run(argv, timeout=timeout, input=input)

    runner.run = run
    assert Sandbox(runner).build_image() == "sha256:abc"
    build = next(c for c in runner.calls if c[0][1] == "build")
    assert build[0] == ["docker", "build", "-t", sb.IMAGE, "-"] and build[2] == DOCKERFILE


# ---------------------------------------------------------------- formats and parsing


def test_extract_code():
    assert extract_code("```python\nprint(1)\n```") == "print(1)\n"
    assert extract_code("```\nx = 2\n```") == "x = 2\n"
    assert extract_code("```js\nx\n```\n```Python3\ny\n```") == "y\n"
    assert extract_code("no code") is None and extract_code(None) is None
    assert extract_code("```python\n\n```") is None


def test_parse_mbppplus_row():
    row = {"task_id": 2, "test_imports": ["import math"], "test_list": ["assert f(1) == 1"],
           "test": "import numpy as np\ninputs = [[1]]\nfor i in inputs: assert f(*i) == 1\n"}
    tests = parse_tests("mbppplus", row)
    assert isinstance(tests, AssertTests) and tests.kind == "assert" and tests.n_cases() == 1
    assert tests.code.startswith("import math\nimport numpy as np\n")
    assert "test_list" not in tests.code and set(tests.files()) == {"tests.py"}
    for bad in ({}, {"test": ""}, {"test": "x", "test_imports": "import os"}):
        with pytest.raises(TestFormatError):
            parse_mbppplus(bad)


def _private_blob(cases):
    return base64.b64encode(zlib.compress(pickle.dumps(json.dumps(cases)))).decode()


def test_parse_livecodebench_row_public_and_private():
    public = [{"input": "1 2\n", "output": "3\n", "testtype": "stdin"}]
    private = [{"input": "5 5\n", "output": "10\n", "testtype": "stdin"}]
    row = {"public_test_cases": json.dumps(public), "private_test_cases": _private_blob(private)}
    tests = parse_tests("livecodebench", row)
    assert isinstance(tests, StdioTests) and tests.kind == "stdio" and tests.n_cases() == 2
    assert tests.cases == (StdioCase("1 2\n", "3\n"), StdioCase("5 5\n", "10\n"))
    # Plain JSON private cases and already-decoded lists work too.
    row2 = {"public_test_cases": public, "private_test_cases": json.dumps(private)}
    assert parse_livecodebench(row2).n_cases() == 2


def test_parse_livecodebench_refuses_functional_and_empty():
    functional = [{"input": "[1]", "output": "1", "testtype": "functional"}]
    with pytest.raises(TestFormatError, match="functional"):
        parse_livecodebench({"public_test_cases": json.dumps(functional)})
    with pytest.raises(TestFormatError):
        parse_livecodebench({"public_test_cases": "[]", "private_test_cases": ""})
    with pytest.raises(TestFormatError):
        parse_livecodebench({"public_test_cases": "not json, not base64 !!"})


class _Evil:
    def __reduce__(self):
        return (print, ("pwned",))


def test_livecodebench_private_pickle_with_code_is_refused(capsys):
    blob = base64.b64encode(zlib.compress(pickle.dumps(_Evil()))).decode()
    with pytest.raises(TestFormatError, match="plain data"):
        parse_livecodebench({"public_test_cases": "[]", "private_test_cases": blob})
    assert "pwned" not in capsys.readouterr().out


def test_unknown_dataset_and_wrong_tests_type():
    with pytest.raises(TestFormatError):
        parse_tests("humaneval", {})
    with pytest.raises(TypeError):
        Sandbox(FakeRunner()).run_tests("x", {"code": "assert 1"})
    with pytest.raises(TestFormatError):
        StdioTests(())


def test_harness_output_comparison():
    # Only the harness's comparison function is loaded (trusted code, no model code runs).
    ns = {"__name__": "harness_under_test"}
    exec(compile(sb.HARNESS, "harness.py", "exec"), ns)  # noqa: S102 - trusted harness only
    same = ns["same_output"]
    assert same("3\n", "3") and same("1 2  3\n\n", "1 2 3")
    assert same("1.0\n", "1.00") and not same("1.0", "1.01")
    assert not same("3\n4\n", "3") and not same("a b", "a") and not same("x", "y")


# ---------------------------------------------------------------- D17: task validity

REF = "def add(a, b):\n    return a + b\n"
ROW = {"test_list": ["assert add(1, 2) == 3"], "test_imports": [],
       "test": "assert add(2, 2) == 4\n", "reference_code": REF}  # fmt: skip


def by_solution(status_of):
    """A fake harness whose status depends on the solution and the --memory limit."""

    def handler(argv, timeout, input):
        nonce = input.strip()
        memory_mb = int(argv[argv.index("--memory") + 1].rstrip("m"))
        solution = runner.seen_files["solution.py"]
        status = status_of(solution, memory_mb)
        return RunOutput(0, json.dumps({"nonce": nonce, "status": status, "cases_passed": 0,
                                        "cases": 1}) + "\n", "")  # fmt: skip

    runner = FakeRunner(run=handler)
    return runner


def test_tested_function_and_broken_solution():
    assert sb.tested_function(REF, "assert add(1, 2) == 3") == "add"
    two = "def helper(x):\n    return x\n\ndef add(a, b):\n    return helper(a) + b\n"
    assert sb.tested_function(two, "assert add(1, 2) == 3") == "add"
    assert sb.tested_function(REF, "assert sub(1, 2) == -1") is None
    assert sb.tested_function("def (", "assert add(1, 2) == 3") is None
    broken = sb.broken_solution(REF, "add")
    assert broken.startswith(REF.rstrip()) and broken.endswith("    return object()\n")
    # Read, never run on the host: the last definition of add returns object().
    import ast

    last = [n for n in ast.parse(broken).body if isinstance(n, ast.FunctionDef)][-1]
    assert last.name == "add" and ast.unparse(last.body[0]) == "return object()"


@pytest.mark.parametrize(
    "status_of, want",
    [
        # Valid: the reference passes, the broken solution fails.
        (lambda s, m: "fail" if "object()" in s else "pass", (None, "pass", "fail")),
        # The tests accept the broken solution.
        (lambda s, m: "pass", ("vacuous_test", "pass", "pass")),
        # The reference times out at the standard limits.
        (lambda s, m: "timeout" if "object()" not in s else "fail", ("timeout", "timeout", "fail")),
        # The reference fails at 512 MB and passes when only the memory is raised.
        (lambda s, m: "fail" if "object()" in s else ("pass" if m >= 4096 else "error"),
         ("memory", "error", "fail")),
        # More memory does not help: the reference simply fails or crashes.
        (lambda s, m: "fail", ("reference_fail", "fail", "fail")),
        (lambda s, m: "error" if "object()" not in s else "fail",
         ("reference_error", "error", "fail")),
    ],
)
def test_task_validity_reasons(status_of, want):
    runner = by_solution(status_of)
    box = Sandbox(runner)
    v = sb.task_validity(box, "mbppplus", ROW)
    assert (v.reason, v.reference, v.broken) == want
    assert v.valid is (want[0] is None)
    runs = [c[0] for c in runner.calls if c[0][1] == "run"]
    memories = [r[r.index("--memory") + 1] for r in runs]
    # The standard limits for the reference and the broken solution; only a failing reference
    # that is not a timeout gets one diagnosis run with more memory (same other limits).
    extra = ["4096m"] if want[0] in ("memory", "reference_fail", "reference_error") else []
    assert memories == ["512m", "512m", *extra]
    assert box.limits == Limits()  # the box itself is never changed
    for r in runs:
        check_run_command(r)  # every run, the diagnosis included, meets the isolation policy


def test_task_validity_without_tested_function_or_reference():
    runner = by_solution(lambda s, m: "pass")
    row = dict(ROW, test_list=["assert sub(1, 2) == -1"])
    v = sb.task_validity(Sandbox(runner), "mbppplus", row)
    assert (v.reason, v.reference, v.broken) == ("no_tested_function", "pass", "no_tested_function")
    v = sb.task_validity(Sandbox(by_solution(lambda s, m: "pass")), "mbppplus",
                         dict(ROW, reference_code=""))  # fmt: skip
    assert v.reason == "no_reference" and v.reference == "no_code"
    with pytest.raises(ValueError, match="unknown validity reason"):
        sb.TaskValidity("pass", "fail", "slow")
    assert set(sb.VALIDITY_REASONS) >= {"timeout", "memory", "vacuous_test"}


def test_task_validity_holds_no_text():
    v = sb.task_validity(Sandbox(by_solution(lambda s, m: "pass")), "mbppplus", ROW)
    blob = json.dumps(v.__dict__)
    assert "add" not in blob and "assert" not in blob


# ---------------------------------------------------------------- integration (real Docker)


def _docker_up():
    if shutil.which("docker") is None:
        return False
    try:
        return subprocess.run(
            ["docker", "info"], capture_output=True, timeout=30, check=False
        ).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


@pytest.mark.skipif(not _docker_up(), reason="`docker info` failed: no Docker daemon")
def test_integration_known_good_and_known_bad_tasks():
    box = Sandbox(limits=Limits(case_timeout_s=5, startup_s=30))
    try:
        box.check()
    except DockerUnavailable:
        box.build_image()  # pulls the pinned public base image and numpy (free)
    mbpp = AssertTests("import numpy as np\nassert add(1, 2) == 3\nassert np.isclose(add(.1, .2), .3)\n")
    assert box.run_tests("def add(a, b):\n    return a + b\n", mbpp).passed
    assert not box.run_tests("def add(a, b):\n    return a - b\n", mbpp).passed
    assert box.run_tests("import sys\nsys.exit(0)\n", mbpp).status == "fail"
    lcb = StdioTests((StdioCase("1 2\n", "3\n"), StdioCase("4 5\n", "9\n")))
    good = "a, b = map(int, input().split())\nprint(a + b)\n"
    assert box.run_tests(good, lcb).passed
    assert box.run_tests("print(3)\n", lcb).status == "fail"
    hang = box.run_tests("while True:\n    pass\n", lcb)
    assert hang.status == "timeout" and not hang.passed
    net = ("import socket\nsocket.create_connection(('1.1.1.1', 80), timeout=2)\n"
           "a, b = map(int, input().split())\nprint(a + b)\n")  # fmt: skip
    assert box.run_tests(net, lcb).status == "fail"  # --network none
    write = "open('/task/x', 'w')\n" + good
    assert box.run_tests(write, lcb).status == "fail"  # read-only mount


@pytest.mark.skipif(not _docker_up(), reason="`docker info` failed: no Docker daemon")
def test_integration_d17_task_validity_in_real_docker():
    """D17 on our own tiny fixture tasks (no dataset text), in real containers: a valid task,
    a vacuous test, a timeout and a memory failure that only more memory fixes."""
    box = Sandbox(limits=Limits(case_timeout_s=3, startup_s=30))
    try:
        box.check()
    except DockerUnavailable:
        box.build_image()
    assert sb.task_validity(box, "mbppplus", ROW).reason is None
    vacuous = dict(ROW, test="for x in [1, 2]:\n    add(x, x)\n")
    assert sb.task_validity(box, "mbppplus", vacuous).reason == "vacuous_test"
    slow = dict(ROW, reference_code="import time\n\ndef add(a, b):\n    time.sleep(6)\n"
                                    "    return a + b\n")  # fmt: skip
    assert sb.task_validity(box, "mbppplus", slow).reason == "timeout"
    hog = dict(ROW, reference_code="def add(a, b):\n    block = bytearray(800 * 2**20)\n"
                                   "    return a + b + block[0]\n")  # fmt: skip
    v = sb.task_validity(box, "mbppplus", hog)
    assert v.reason == "memory" and v.reference in ("fail", "error")
