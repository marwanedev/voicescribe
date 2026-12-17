r"""
VoiceScribe — Standalone Offline Desktop Launcher (`scripts/launch_desktop.py`)

Runs VoiceScribe as a local desktop software window with zero internet required:
1. Verifies cached local Whisper weights (`tiny`, `base`, `small`) and custom MFCC model.
2. Starts the local Streamlit server on `127.0.0.1:8501` if not already running.
3. Opens VoiceScribe in standalone Desktop App Mode (`msedge --app=http://127.0.0.1:8501`
   or `chrome --app=...`) so it looks and behaves like native software.
4. Cleans up the background server automatically when you close the app window.
"""

import argparse
import os
import socket
import subprocess
import sys
import time
import urllib.request
import webbrowser
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
HOST = "127.0.0.1"
PORT = 8501
URL = f"http://{HOST}:{PORT}"


def is_port_open(host: str = HOST, port: int = PORT) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.5)
        return sock.connect_ex((host, port)) == 0


def wait_for_server(timeout_sec: float = 25.0) -> bool:
    deadline = time.time() + timeout_sec
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(URL, timeout=1.0) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(0.4)
    return False


def find_app_browser() -> Path | None:
    candidates = [
        Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
        Path(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
    ]
    for path in candidates:
        if path.exists():
            return path
    return None


def check_offline_assets() -> bool:
    whisper_cache = Path.home() / ".cache" / "whisper"
    lid_model = PROJECT_ROOT / "models" / "lid_mfcc_classifier.joblib"
    print("VoiceScribe Offline Readiness Check:")
    print(f"  - Custom MFCC Model : {'OK' if lid_model.exists() else 'MISSING'} ({lid_model})")
    for size in ("tiny", "base", "small"):
        pt = whisper_cache / f"{size}.pt"
        status = f"OK ({pt.stat().st_size / (1024 * 1024):.1f} MB)" if pt.exists() else "NOT CACHED"
        print(f"  - Whisper `{size}`   : {status}")
    return lid_model.exists() and (whisper_cache / "base.pt").exists()


def main() -> int:
    parser = argparse.ArgumentParser(description="Launch VoiceScribe as local desktop software.")
    parser.add_argument("--check", action="store_true", help="Verify offline assets and exit.")
    args = parser.parse_args()

    if args.check:
        ok = check_offline_assets()
        return 0 if ok else 1

    python_exe = PROJECT_ROOT / ".venv" / "Scripts" / "python.exe"
    if not python_exe.exists():
        python_exe = Path(sys.executable)

    started_server = None
    if not is_port_open(HOST, PORT):
        creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        env = os.environ.copy()
        env["STREAMLIT_BROWSER_GATHER_USAGE_STATS"] = "false"
        started_server = subprocess.Popen(
            [
                str(python_exe),
                "-m",
                "streamlit",
                "run",
                str(PROJECT_ROOT / "app.py"),
                "--server.headless",
                "true",
                "--server.address",
                HOST,
                "--server.port",
                str(PORT),
                "--browser.gatherUsageStats",
                "false",
            ],
            cwd=str(PROJECT_ROOT),
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=creation_flags,
        )
        if not wait_for_server(timeout_sec=30.0):
            if started_server is not None:
                started_server.terminate()
            return 1

    browser = find_app_browser()
    try:
        if browser is not None:
            # Dedicated user-data-dir ensures the --app process blocks until the window closes
            profile_dir = Path.home() / ".voicescribe_desktop_profile"
            subprocess.run(
                [
                    str(browser),
                    f"--app={URL}",
                    f"--user-data-dir={profile_dir}",
                    "--window-size=1280,860",
                ],
                check=False,
            )
        else:
            webbrowser.open(URL)
            if started_server is not None:
                started_server.wait()
    finally:
        if started_server is not None:
            started_server.terminate()
            try:
                started_server.wait(timeout=5)
            except subprocess.TimeoutExpired:
                started_server.kill()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
