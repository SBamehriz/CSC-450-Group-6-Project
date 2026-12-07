#!/usr/bin/env python3
"""Start Forge. The first run sets everything up, so this is the only command you need."""

from __future__ import annotations

import argparse
import getpass
import hashlib
import ipaddress
import json
import os
import platform
import re
import secrets
import shutil
import socket
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import urllib.error
import urllib.request
import webbrowser
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SERVER = ROOT / "server"
WEB = ROOT / "web"
HOST, PORT = "127.0.0.1", 8000
WINDOWS = sys.platform == "win32"

# forge keeps its own python environment here
ENV = SERVER / ".venv"
# everything the pages use: preparing data, training, importing, fine-tuning, benchmarks
EXTRAS = "prepare,train,hub,lora,bench"
# if one of these is not there, the packages get installed
NEEDED = [
    "fastapi",
    "uvicorn",
    "sqlalchemy",
    "alembic",
    "trafilatura",
    "pypdf",
    "tokenizers",
    "pyarrow",
    "torch",
    "numpy",
    "huggingface_hub",
    "safetensors",
    "transformers",
    "accelerate",
    "peft",
    "lm_eval",
    "langdetect",
    "immutabledict",
]
if sys.platform != "darwin":
    NEEDED.append("bitsandbytes")

# pytorch's builds for nvidia cards, newest first: the cuda each needs, and its name on their index
BUILDS = [((13, 0), "cu130"), ((12, 6), "cu126")]

# the official node.js, for a computer that has none. sha256 from nodejs.org's SHASUMS256.txt
NODE = "v22.23.5"
NODE_FILES = {
    ("linux", "x64"): "cdeb8670a0c81f51b4dc4ac61919f9b1ad917b304bf8221eb939570663d240f8",
    ("linux", "arm64"): "2babb9eb5264860d540849f4b064a6fbdebcdc323657d9d382ce23d313fd5e09",
    ("darwin", "x64"): "c53383238206b9ae4db23c5d8a63645e2e753bec8ab51a49cc81939aa64e9422",
    ("darwin", "arm64"): "e7131995759b61a0170b646010d2ad35a5d37b4cb0d471f3e8317eac6f742f3d",
    ("win", "x64"): "4a191082e9706866830379d577d2cc8a50c776fcd9436a8d061b063ed0d9a0e3",
    ("win", "arm64"): "c1856817f611738c77534efbff8a5a17990593eab24046bc8d2c23a77a160d13",
}
NODE_HOME = ROOT / ".node"

# asks a python what it has, without loading any of it
PROBE = r"""
import importlib.util, json, re, sys
from pathlib import Path

def there(name):
    try:
        return importlib.util.find_spec(name)
    except (ImportError, ValueError):
        return None

missing = [name for name in sys.argv[1].split(",") if there(name) is None]
build = {}
torch = there("torch")
if torch and torch.origin:
    try:
        text = (Path(torch.origin).parent / "version.py").read_text()
    except OSError:
        text = ""
    for key in ("__version__", "cuda"):
        found = re.search(r"^" + key + r"\b[^=\n]*=\s*['\"]([^'\"]+)['\"]", text, re.M)
        build[key] = found.group(1) if found else None
found = {"missing": missing, "torch": build.get("__version__"), "cuda": build.get("cuda")}
print(json.dumps(found))
"""


def run(command: list[str], cwd: Path, env: dict[str, str] | None = None) -> None:
    if not attempt(command, cwd, env):
        raise SystemExit("failed: " + " ".join(command))


def attempt(command: list[str], cwd: Path, env: dict[str, str] | None = None) -> bool:
    print("  " + " ".join(command))
    return subprocess.run(command, cwd=cwd, env=env).returncode == 0


# ---- python packages


def env_python() -> Path:
    return ENV / "Scripts" / "python.exe" if WINDOWS else ENV / "bin" / "python"


def look(python: str) -> dict:
    """What this python is missing, and which PyTorch build it has."""
    everything = {"missing": list(NEEDED), "torch": None, "cuda": None}
    try:
        asked = subprocess.run(
            [python, "-I", "-c", PROBE, ",".join(NEEDED)],
            capture_output=True,
            text=True,
            timeout=120,
        )
        return json.loads(asked.stdout)
    except (OSError, ValueError, subprocess.SubprocessError):
        return everything


def uv() -> str | None:
    found = shutil.which("uv")
    if found:
        return found
    # uv run says where uv is, and a server may keep its own copy in .uv
    for place in (os.environ.get("UV"), ROOT / ".uv" / ("uv.exe" if WINDOWS else "uv")):
        if place and Path(place).is_file():
            return str(place)
    return None


def make_env() -> None:
    print("making Forge's own Python environment in server/.venv")
    tool = uv()
    here = sys.version_info[:2]
    if tool:
        # uv gets a python by itself when this computer has no good one
        version = f"{here[0]}.{here[1]}" if (3, 11) <= here <= (3, 13) else "3.12"
        made = attempt([tool, "venv", "--python", version, str(ENV)], ROOT)
    elif here >= (3, 11):
        made = attempt([sys.executable, "-m", "venv", str(ENV)], ROOT)
    else:
        raise SystemExit(
            "Forge needs uv (https://docs.astral.sh/uv) or Python 3.11 or newer. "
            "Get one of them and run this again."
        )
    if not made:
        raise SystemExit("Could not make the Python environment in server/.venv.")


def pip_install(python: str, *what: str) -> bool:
    tool = uv()
    if tool:
        return attempt([tool, "pip", "install", "--python", python, *what], SERVER)
    if subprocess.run([python, "-m", "pip", "--version"], capture_output=True).returncode != 0:
        subprocess.run([python, "-m", "ensurepip", "--upgrade"], capture_output=True)
    return attempt([python, "-m", "pip", "install", *what], SERVER)


def locked() -> list[tuple[str, str, str]]:
    """Each package in uv.lock as (name, version, when), so an install gets the tested ones."""
    try:
        import tomllib

        packages = tomllib.loads((SERVER / "uv.lock").read_text(encoding="utf-8"))["package"]
    except (ImportError, OSError, ValueError, KeyError):
        return []
    found = []
    for one in packages:
        if "version" in one and "editable" not in one.get("source", {}):
            # a package locked at two versions says which python each one is for
            when = " or ".join(f"({marker})" for marker in one.get("resolution-markers", []))
            found.append((one["name"], one["version"].split("+")[0], when))
    return sorted(found)


def pins(versions: list[tuple[str, str, str]], keep_torch: bool) -> Path:
    """The locked versions as a pip constraints file."""
    lines = []
    with_torch = ("torch", "torchvision", "torchaudio", "triton")
    for name, version, when in versions:
        card_part = name in with_torch or name.startswith(("nvidia-", "cuda-"))
        if keep_torch or not card_part:
            lines.append(f"{name}=={version}" + (f" ; {when}" if when else ""))
    file = Path(tempfile.gettempdir()) / "forge-pins.txt"
    file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return file


def install(python: str, seen: dict) -> None:
    print("installing what Forge needs. This is only done once and takes a while.")
    print("  missing: " + ", ".join(seen["missing"]))
    versions = locked()
    torch = next((version for name, version, _ in versions if name == "torch"), None)
    tag = card_build()
    # PyPI's own PyTorch cannot use the card on Windows, or with an older driver on Linux
    if tag and torch and not seen["torch"] and (WINDOWS or tag != BUILDS[0][1]):
        get_torch(python, torch, tag)
        seen = look(python)
    what = ["-e", f".[{EXTRAS}]"]
    if versions:
        # a PyTorch that is already here stays exactly as it is
        what += ["-c", str(pins(versions, keep_torch=not seen["torch"]))]
    pip_install(python, *what)


def card_cuda() -> tuple[int, int] | None:
    """The newest CUDA the NVIDIA driver here runs. None with no NVIDIA card."""
    tool = shutil.which("nvidia-smi")
    if not tool:
        return None
    try:
        said = subprocess.run([tool], capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    found = re.search(r"CUDA (?:UMD )?Version:\s*(\d+)\.(\d+)", said)
    return (int(found.group(1)), int(found.group(2))) if found else None


def card_build() -> str | None:
    """The PyTorch build for the NVIDIA card here. None with no card, or a driver too old."""
    driver = card_cuda()
    return next((name for needs, name in BUILDS if driver and needs <= driver), None)


def get_torch(python: str, version: str, tag: str) -> None:
    print(f"getting the PyTorch build for this graphics card ({tag}, about 3 GB, only once)")
    index = f"https://download.pytorch.org/whl/{tag}"
    if not pip_install(python, f"torch=={version}+{tag}", "--index-url", index):
        print("That did not work, so Forge uses the processor for now.")


def fit_torch(python: str, seen: dict) -> None:
    """Swap PyTorch for a build this computer's graphics card can run."""
    driver = card_cuda()
    if driver is None or not seen["torch"]:
        return
    numbers = re.findall(r"\d+", seen["cuda"] or "")[:2]
    has = (int(numbers[0]), int(numbers[1])) if len(numbers) == 2 else None
    if has and has <= driver:
        return
    tag = card_build()
    if tag is None:
        print("The NVIDIA driver here is too old for PyTorch. Update it to train on the card.")
        return
    get_torch(python, seen["torch"].split("+")[0], tag)


def setup() -> str:
    """Make sure there is a Python with everything Forge needs, and say which one."""
    python = sys.executable
    seen = look(python)
    ours = Path(sys.prefix).resolve() == ENV.resolve()
    if seen["missing"] and not ours:
        # this python is not Forge's and lacks things, so Forge uses its own
        python, ours = str(env_python()), True
        if not env_python().exists():
            make_env()
        seen = look(python)
    if seen["missing"]:
        install(python, seen)
        seen = look(python)
        if seen["missing"]:
            raise SystemExit(
                "Could not install: " + ", ".join(seen["missing"]) + ". Check the internet "
                "connection and run the same command again."
            )
    if ours:
        fit_torch(python, seen)
    return python


def hand_over(python: str) -> None:
    """Carry on with Forge's own Python when this one is another."""
    if Path(python) == Path(sys.executable):
        return
    command = [python, str(Path(__file__).resolve()), *sys.argv[1:], "--no-setup"]
    if not WINDOWS:
        os.execv(python, command)
    child = subprocess.Popen(command)
    while True:
        try:
            raise SystemExit(child.wait())
        except KeyboardInterrupt:
            pass  # it got the ctrl-c too, wait for it to finish


# ---- the interface


def node_folder() -> Path | None:
    machine = platform.machine().lower()
    chip = "arm64" if machine in ("arm64", "aarch64") else "x64"
    system = "win" if WINDOWS else sys.platform
    return NODE_HOME / f"node-{NODE}-{system}-{chip}" if (system, chip) in NODE_FILES else None


def own_node() -> list[str] | None:
    """The npm command of Forge's own copy of Node.js, when it has one."""
    home = node_folder()
    if home is None:
        return None
    program = home / "node.exe" if WINDOWS else home / "bin" / "node"
    modules = home / "node_modules" if WINDOWS else home / "lib" / "node_modules"
    npm_script = modules / "npm" / "bin" / "npm-cli.js"
    return [str(program), str(npm_script)] if program.exists() and npm_script.exists() else None


def get_node() -> list[str] | None:
    """Download the official Node.js into .node, for a computer that has none."""
    home = node_folder()
    if home is None:
        return None
    system, chip = home.name.split("-")[2:4]
    name = home.name + (".zip" if WINDOWS else ".tar.gz" if system == "darwin" else ".tar.xz")
    print("this computer has no Node.js, getting a copy just for Forge (about 30 MB, only once)")
    packed = Path(tempfile.gettempdir()) / name
    try:
        urllib.request.urlretrieve(f"https://nodejs.org/dist/{NODE}/{name}", packed)
        if hashlib.sha256(packed.read_bytes()).hexdigest() != NODE_FILES[(system, chip)]:
            print("The download did not match its checksum, so it was not used.")
            return None
        NODE_HOME.mkdir(exist_ok=True)
        if WINDOWS:
            with zipfile.ZipFile(packed) as archive:
                archive.extractall(NODE_HOME)
        else:
            with tarfile.open(packed) as archive:
                try:
                    archive.extractall(NODE_HOME, filter="data")
                except TypeError:  # an older python without the filter
                    archive.extractall(NODE_HOME)
    except (OSError, tarfile.TarError, zipfile.BadZipFile) as problem:
        print(f"Could not get Node.js: {problem}")
        return None
    finally:
        packed.unlink(missing_ok=True)
    return own_node()


def npm() -> list[str] | None:
    """The npm command: this computer's, or the one from Forge's own copy of Node.js."""
    found = shutil.which("npm") or shutil.which("npm.cmd")  # windows sometimes uses npm.cmd
    if found:
        return [found]
    return own_node() or get_node()


def npm_env(tool: list[str]) -> dict[str, str] | None:
    # the build's own tools look for node on the PATH
    if len(tool) < 2:
        return None
    folder = str(Path(tool[0]).parent)
    return {**os.environ, "PATH": folder + os.pathsep + os.environ.get("PATH", "")}


def stale() -> bool:
    """True when the pages' code is newer than the built pages."""
    built = WEB / "dist" / "index.html"
    if not built.exists():
        return True
    since = built.stat().st_mtime
    code = [WEB / "index.html", WEB / "package.json", WEB / "vite.config.ts"]
    code += list((WEB / "src").rglob("*"))
    return any(one.is_file() and one.stat().st_mtime > since for one in code)


def build_interface(force: bool = False) -> None:
    built = (WEB / "dist" / "index.html").exists()
    if built and not force and not stale():
        return
    tool = npm()
    if tool is None:
        if built:
            print("The pages changed, but there is no Node.js here to rebuild them.")
            print("Showing the last build.")
            return
        raise SystemExit(
            "The interface is not built and Forge could not get Node.js here. Build it on a "
            "computer with Node.js (python scripts/start.py), then copy the web/dist folder "
            "to the same place on this computer."
        )
    print("building the interface (takes a minute)")
    env = npm_env(tool)
    install, build = [*tool, "install"], [*tool, "run", "build"]
    have = (WEB / "node_modules").is_dir()
    done = (have or attempt(install, WEB, env)) and attempt(build, WEB, env)
    if not done and have:
        # an update may have added a package
        done = attempt(install, WEB, env) and attempt(build, WEB, env)
    if done:
        return
    if built and not force:
        print("The rebuild did not work, showing the last build.")
        return
    raise SystemExit("The interface could not be built. The lines above say why.")


def migrate() -> None:
    print("preparing the database")
    run([sys.executable, "-m", "alembic", "upgrade", "head"], cwd=SERVER)


# ---- where it opens


def headless() -> bool:
    # no screen to open a browser on: a server reached over ssh
    if os.environ.get("SSH_CONNECTION"):
        return True
    linux = sys.platform.startswith("linux")
    return linux and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


def loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def open_when_ready(url: str, health: str) -> None:
    # wait until the api is up
    for _ in range(60):
        try:
            urllib.request.urlopen(health, timeout=1)
        except urllib.error.HTTPError:
            pass  # it answers, it just wants the token
        except Exception:
            time.sleep(0.5)
            continue
        webbrowser.open(url)
        return


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev", action="store_true", help="hot-reloading frontend")
    parser.add_argument("--no-open", action="store_true", help="don't open a browser")
    parser.add_argument("--rebuild", action="store_true", help="rebuild the interface")
    parser.add_argument("--no-setup", action="store_true", help="don't check or install anything")
    parser.add_argument("--host", default=HOST, help="address to listen on")
    parser.add_argument("--port", type=int, default=PORT)
    args = parser.parse_args()
    if args.dev and not loopback(args.host):
        # the dev interface can't pass a token, so others on the network would get in
        raise SystemExit("--dev only works on this computer. Leave out --host, or leave out --dev.")

    if not args.no_setup:
        hand_over(setup())
    sys.path.insert(0, str(SERVER))
    migrate()

    from forge.config import get_settings

    settings = get_settings()
    print(f"data lives in {settings.data_dir}")

    remote = headless()
    if args.dev:
        tool = npm()
        if tool is None:
            raise SystemExit("--dev needs Node.js (https://nodejs.org). Install it and try again.")
        if not (WEB / "node_modules").is_dir():
            run([*tool, "install"], cwd=WEB, env=npm_env(tool))
        vite = subprocess.Popen([*tool, "run", "dev"], cwd=WEB, env=npm_env(tool))
        url = "http://localhost:5173"
    else:
        build_interface(force=args.rebuild)
        vite = None
        # through the ssh tunnel the server is on the laptop's own localhost
        name = "localhost" if remote or loopback(args.host) else args.host
        if name in ("0.0.0.0", "::"):
            name = socket.gethostname()
        url = f"http://{name}:{args.port}"
        if remote or not loopback(args.host):
            # only the person with this link gets in
            token = secrets.token_urlsafe(24)
            os.environ["FORGE_TOKEN"] = token
            url = f"{url}/?token={token}"

    port = 5173 if args.dev else args.port
    if remote:
        where = f"{getpass.getuser()}@{socket.gethostname()}"
        print("\nThis computer has no screen. On your laptop, run:")
        print(f"  ssh -L {port}:localhost:{port} {where}")
        print("then open this link there:")
    elif not args.no_open:
        health = f"http://localhost:{port}/api/health"
        threading.Thread(target=open_when_ready, args=(url, health), daemon=True).start()

    print(f"\nForge is running at {url}   (ctrl-c to stop)\n")
    try:
        os.chdir(SERVER)
        import uvicorn

        uvicorn.run("forge.main:app", host=args.host, port=args.port, log_level="warning")
    finally:
        if vite is not None:
            vite.terminate()


if __name__ == "__main__":
    main()
