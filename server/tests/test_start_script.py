import importlib.util
import os
import sys
import time
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "start.py"
# what uvicorn was asked to serve
SERVED: dict = {}

LOCK = """
version = 1

[[package]]
name = "forge"
version = "0.1.0"
source = { editable = "." }

[[package]]
name = "torch"
version = "2.13.0"
source = { registry = "https://pypi.org/simple" }

[[package]]
name = "torchvision"
version = "0.28.0"

[[package]]
name = "nvidia-cudnn-cu13"
version = "9.1.0"

[[package]]
name = "peft"
version = "0.22.0"

[[package]]
name = "numpy"
version = "2.3.0"
resolution-markers = [
    "python_full_version < '3.12' and sys_platform == 'win32'",
    "python_full_version < '3.12' and sys_platform != 'win32'",
]

[[package]]
name = "numpy"
version = "2.4.1"
resolution-markers = [
    "python_full_version >= '3.12'",
]
"""

OLD_PYTHON = (
    "(python_full_version < '3.12' and sys_platform == 'win32') or "
    "(python_full_version < '3.12' and sys_platform != 'win32')"
)


def load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture()
def start(monkeypatch):
    module = load("forge_start_script")
    import uvicorn

    served = SERVED
    served.clear()
    # the tests never install anything
    monkeypatch.setattr(module, "setup", lambda: sys.executable)
    monkeypatch.setattr(module, "migrate", lambda: None)
    monkeypatch.setattr(module, "build_interface", lambda force=False: None)
    monkeypatch.setattr(uvicorn, "run", lambda app, **kwargs: served.update(kwargs))
    monkeypatch.chdir(os.getcwd())
    # main sets it; this puts back what was there after the test
    monkeypatch.setenv("FORGE_TOKEN", "")
    monkeypatch.delenv("FORGE_TOKEN")
    for name in ("SSH_CONNECTION", "DISPLAY", "WAYLAND_DISPLAY"):
        monkeypatch.delenv(name, raising=False)
    return module


@pytest.fixture()
def script(monkeypatch, tmp_path):
    """The start script with its folders in a temp place, and nothing run for real."""
    module = load("forge_start_setup")
    ran: list[list[str]] = []
    monkeypatch.setattr(module, "ran", ran, raising=False)
    monkeypatch.setattr(module, "attempt", lambda command, cwd, env=None: ran.append(command) or 1)
    monkeypatch.setattr(module, "SERVER", tmp_path)
    monkeypatch.setattr(module, "WEB", tmp_path / "web")
    monkeypatch.setattr(module, "ENV", tmp_path / ".venv")
    monkeypatch.setattr(module, "NODE_HOME", tmp_path / ".node")
    monkeypatch.setattr(module.tempfile, "gettempdir", lambda: str(tmp_path))
    (tmp_path / "uv.lock").write_text(LOCK, encoding="utf-8")
    return module


def launch(start, monkeypatch, *argv):
    monkeypatch.setattr(sys, "argv", ["start.py", *argv])
    start.main()
    return SERVED


def test_loopback_and_screens_are_told_apart(start, monkeypatch):
    assert start.loopback("127.0.0.1") and start.loopback("localhost") and start.loopback("::1")
    assert not start.loopback("0.0.0.0") and not start.loopback("lab-server")
    monkeypatch.setenv("SSH_CONNECTION", "10.0.0.2 5000 10.0.0.1 22")
    assert start.headless()
    monkeypatch.delenv("SSH_CONNECTION")
    monkeypatch.setattr(sys, "platform", "linux")
    assert start.headless()
    monkeypatch.setenv("DISPLAY", ":0")
    assert not start.headless()


def test_over_ssh_it_prints_the_tunnel_and_a_link_with_a_token(start, monkeypatch, capsys):
    monkeypatch.setenv("SSH_CONNECTION", "10.0.0.2 5000 10.0.0.1 22")
    opened = []
    monkeypatch.setattr(start.webbrowser, "open", opened.append)
    served = launch(start, monkeypatch, "--port", "8123")
    said = capsys.readouterr().out
    assert "ssh -L 8123:localhost:8123 " in said
    token = os.environ["FORGE_TOKEN"]
    assert len(token) > 20 and f"http://localhost:8123/?token={token}" in said
    assert served == {"host": "127.0.0.1", "port": 8123, "log_level": "warning"}
    assert opened == []


def test_another_host_gets_a_token_and_dev_stays_on_this_computer(start, monkeypatch, capsys):
    served = launch(start, monkeypatch, "--host", "0.0.0.0", "--no-open")
    assert served["host"] == "0.0.0.0"
    assert f"?token={os.environ['FORGE_TOKEN']}" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="--dev only works on this computer"):
        launch(start, monkeypatch, "--dev", "--host", "0.0.0.0")


def test_on_this_computer_there_is_no_token(start, monkeypatch, capsys):
    # a screen, or linux with none (like the test runner) counts as a server
    monkeypatch.setenv("DISPLAY", ":0")
    launch(start, monkeypatch, "--no-open")
    assert "FORGE_TOKEN" not in os.environ
    assert "http://localhost:8000 " in capsys.readouterr().out


def test_without_npm_it_says_how_to_get_the_interface(script, monkeypatch):
    monkeypatch.setattr(script.shutil, "which", lambda name: None)
    monkeypatch.setattr(script, "get_node", lambda: None)
    with pytest.raises(SystemExit, match="copy the web/dist folder"):
        script.build_interface()


def test_it_sees_what_a_python_has_without_loading_it(script):
    seen = script.look(sys.executable)
    assert set(seen) == {"missing", "torch", "cuda"}
    assert "fastapi" not in seen["missing"]
    # a python that is not there has nothing
    assert script.look("no-such-python")["missing"] == script.NEEDED


def test_setup_installs_only_when_something_is_missing(script, monkeypatch):
    full = {"missing": [], "torch": "2.13.0", "cuda": None}
    bare = {"missing": ["torch", "lm_eval"], "torch": None, "cuda": None}
    own = str(script.env_python())
    did: list[str] = []
    answers: dict[str, list[dict]] = {}
    monkeypatch.setattr(script, "look", lambda python: answers[python].pop(0))
    monkeypatch.setattr(script, "make_env", lambda: did.append("make"))
    monkeypatch.setattr(script, "install", lambda python, seen: did.append("install"))
    monkeypatch.setattr(script, "fit_torch", lambda python, seen: did.append("fit"))

    # this python has everything: nothing is touched
    answers.update({sys.executable: [full]})
    assert script.setup() == sys.executable and did == []

    # it lacks things and Forge has no python of its own yet: make one and fill it
    answers.update({sys.executable: [bare], own: [bare, full]})
    assert script.setup() == own and did == ["make", "install", "fit"]

    # Forge's own python is there and complete: use it as it is
    script.env_python().parent.mkdir(parents=True)
    script.env_python().touch()
    did.clear()
    answers.update({sys.executable: [bare], own: [full]})
    assert script.setup() == own and did == ["fit"]

    # the install did not bring everything
    answers.update({sys.executable: [bare], own: [bare, bare]})
    with pytest.raises(SystemExit, match="Could not install: torch, lm_eval"):
        script.setup()


def test_the_locked_versions_are_what_gets_installed(script):
    versions = script.locked()
    # forge itself is left out
    assert [name for name, _, _ in versions] == [
        "numpy",
        "numpy",
        "nvidia-cudnn-cu13",
        "peft",
        "torch",
        "torchvision",
    ]
    # a package locked at two versions says which python each is for
    numpy = [
        f"numpy==2.3.0 ; {OLD_PYTHON}",
        "numpy==2.4.1 ; (python_full_version >= '3.12')",
    ]
    everything = script.pins(versions, keep_torch=True).read_text().splitlines()
    assert everything == [
        *numpy,
        "nvidia-cudnn-cu13==9.1.0",
        "peft==0.22.0",
        "torch==2.13.0",
        "torchvision==0.28.0",
    ]
    # a PyTorch that is already there keeps its own version and its own card parts
    kept = script.pins(versions, keep_torch=False).read_text().splitlines()
    assert kept == [*numpy, "peft==0.22.0"]


@pytest.mark.parametrize(
    ("windows", "card", "build", "pinned"),
    [
        # PyPI's PyTorch on Windows has no card support, so the card build comes first
        (True, (13, 5), "cu130", False),
        (False, (12, 9), "cu126", False),
        # on Linux PyPI's own build is the newest card build
        (False, (13, 1), None, True),
        (True, None, None, True),
    ],
)
def test_a_first_install_gets_the_pytorch_for_the_card(
    script, monkeypatch, windows, card, build, pinned
):
    got: list[tuple] = []
    installed: list[tuple] = []
    monkeypatch.setattr(script, "WINDOWS", windows)
    monkeypatch.setattr(script, "card_cuda", lambda: card)
    monkeypatch.setattr(
        script, "get_torch", lambda python, version, tag: got.append((version, tag))
    )
    monkeypatch.setattr(script, "pip_install", lambda python, *what: installed.append(what) or 1)
    monkeypatch.setattr(script, "look", lambda python: {"missing": [], "torch": "2.13.0+x"})

    script.install("py", {"missing": ["torch"], "torch": None, "cuda": None})

    assert got == ([("2.13.0", build)] if build else [])
    (what,) = installed
    assert what[:3] == ("-e", ".[prepare,train,hub,lora,bench]", "-c")
    assert ("torch==2.13.0" in Path(what[3]).read_text().split()) is pinned


def test_pytorch_is_swapped_only_when_the_card_cannot_run_it(script, monkeypatch, capsys):
    got: list[tuple] = []
    monkeypatch.setattr(
        script, "get_torch", lambda python, version, tag: got.append((version, tag))
    )

    def fit(card, torch, cuda):
        got.clear()
        monkeypatch.setattr(script, "card_cuda", lambda: card)
        script.fit_torch("py", {"missing": [], "torch": torch, "cuda": cuda})
        return list(got)

    # the build runs on this driver: left alone
    assert fit((13, 5), "2.13.0+cu130", "13.0") == []
    assert fit((13, 1), "2.14.1+cu126", "12.6") == []
    # no nvidia card, or no PyTorch yet
    assert fit(None, "2.13.0", None) == []
    assert fit((13, 5), None, None) == []
    # the build is newer than the driver
    assert fit((12, 9), "2.13.0+cu130", "13.0") == [("2.13.0", "cu126")]
    # a processor-only build on a computer with a card
    assert fit((13, 1), "2.13.0+cpu", None) == [("2.13.0", "cu130")]
    # a driver older than every build
    assert fit((11, 8), "2.13.0+cpu", None) == []
    assert "too old" in capsys.readouterr().out


def test_the_cuda_version_is_read_from_nvidia_smi(script, monkeypatch):
    said = {"text": "| NVIDIA-SMI 590.48.01   Driver Version: 590.48.01   CUDA Version: 13.1 |"}

    class Ran:
        @property
        def stdout(self):
            return said["text"]

    monkeypatch.setattr(script.shutil, "which", lambda name: "nvidia-smi")
    monkeypatch.setattr(script.subprocess, "run", lambda *args, **kwargs: Ran())
    assert script.card_cuda() == (13, 1) and script.card_build() == "cu130"
    said["text"] = "| NVIDIA-SMI 596.21   KMD Version: 596.21   CUDA UMD Version: 12.8 |"
    assert script.card_cuda() == (12, 8) and script.card_build() == "cu126"
    said["text"] = "NVIDIA-SMI has failed"
    assert script.card_cuda() is None and script.card_build() is None
    monkeypatch.setattr(script.shutil, "which", lambda name: None)
    assert script.card_cuda() is None


def test_it_carries_on_with_forges_own_python(script, monkeypatch):
    # the same python: nothing to do
    assert script.hand_over(sys.executable) is None
    started: list[list[str]] = []

    class Child:
        def __init__(self, command):
            started.append(command)

        def wait(self):
            return 3

    monkeypatch.setattr(script, "WINDOWS", True)
    monkeypatch.setattr(script.subprocess, "Popen", Child)
    monkeypatch.setattr(sys, "argv", ["start.py", "--port", "8123"])
    with pytest.raises(SystemExit) as stopped:
        script.hand_over("other-python")
    assert stopped.value.code == 3
    assert started == [["other-python", str(SCRIPT), "--port", "8123", "--no-setup"]]


def pages(script, age):
    """A built interface, with code that is `age` seconds newer than it."""
    web = script.WEB
    (web / "dist").mkdir(parents=True)
    (web / "src").mkdir()
    (web / "node_modules").mkdir()
    (web / "dist" / "index.html").write_text("built")
    (web / "src" / "main.tsx").write_text("code")
    at = time.time() + age
    os.utime(web / "src" / "main.tsx", (at, at))


def test_the_pages_are_rebuilt_when_their_code_is_newer(script, monkeypatch):
    assert script.stale()  # nothing built yet
    pages(script, age=-60)
    monkeypatch.setattr(script, "npm", lambda: ["npm"])
    assert not script.stale()
    script.build_interface()
    assert script.ran == []

    at = time.time() + 60
    os.utime(script.WEB / "src" / "main.tsx", (at, at))
    assert script.stale()
    script.build_interface()
    assert script.ran == [["npm", "run", "build"]]


def test_an_old_build_is_shown_when_it_cannot_be_rebuilt(script, monkeypatch, capsys):
    pages(script, age=60)
    monkeypatch.setattr(script, "npm", lambda: None)
    script.build_interface()
    assert "Showing the last build." in capsys.readouterr().out
    # with npm there but the build failing, the same
    monkeypatch.setattr(script, "npm", lambda: ["npm"])
    monkeypatch.setattr(script, "attempt", lambda command, cwd, env=None: False)
    script.build_interface()
    assert "showing the last build" in capsys.readouterr().out
    # asked for by hand, a failed build is said out loud
    with pytest.raises(SystemExit, match="could not be built"):
        script.build_interface(force=True)


def test_a_node_download_that_does_not_match_is_not_used(script, monkeypatch, capsys):
    if script.node_folder() is None:
        pytest.skip("no Node.js download for this kind of computer")
    saved: list[Path] = []

    def fake(url, where):
        assert url.startswith(f"https://nodejs.org/dist/{script.NODE}/node-{script.NODE}-")
        Path(where).write_bytes(b"not node")
        saved.append(Path(where))

    monkeypatch.setattr(script.urllib.request, "urlretrieve", fake)
    assert script.get_node() is None
    assert "did not match" in capsys.readouterr().out
    assert not script.NODE_HOME.exists() and not saved[0].exists()
