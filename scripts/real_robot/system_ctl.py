"""Simple one-click control for the local Windows app + optional remote Jetson service.

Usage (normally through scripts\\real_robot\\start_all.bat / stop_all.bat):
    python scripts/real_robot/system_ctl.py start [--skip-jetson] [--no-browser]
    python scripts/real_robot/system_ctl.py stop  [--skip-jetson]
    python scripts/real_robot/system_ctl.py status

No SSH/GitHub password or token is stored here.  Remote Jetson startup/stop uses the user's
existing local OpenSSH configuration/native credential prompt; host/repo paths are configurable
through environment variables (NOSD_JETSON_SSH / NOSD_JETSON_REPO / NOSD_JETSON_HOST).
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.request
import webbrowser
from pathlib import Path


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _python_exe(root: Path) -> str:
    for candidate in (root / ".venv" / "Scripts" / "python.exe", root / ".venv" / "bin" / "python"):
        if candidate.is_file():
            return str(candidate)
    return sys.executable


def _http_ok(url: str, timeout: float = 1.5) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            return 200 <= int(response.status) < 300
    except Exception:
        return False


def _tcp_ok(host: str, port: int, timeout: float = 1.0) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def _pid_path(root: Path) -> Path:
    path = Path(os.environ.get("NOSD_WINDOWS_PIDFILE", str(root / "runs" / "real_robot" / "windows_app.pid")))
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _read_pid(path: Path) -> int | None:
    try:
        value = int(path.read_text().strip())
        return value if value > 0 else None
    except Exception:
        return None


def _ssh_remote_start(ssh_target: str, remote_repo: str, timeout: float) -> tuple[bool, str]:
    remote = (
        f"cd {remote_repo} && (nohup setsid scripts/real_robot/jetson_start.sh "
        f"> /tmp/nosd_jetson_service.log 2>&1 < /dev/null &); sleep 2; echo started"
    )
    try:
        proc = subprocess.run(["ssh", "-o", "ConnectTimeout=5", ssh_target, remote], timeout=timeout, check=False)
        return proc.returncode == 0, f"ssh exit code {proc.returncode}"
    except Exception as exc:  # e.g. ssh not installed / timed out
        return False, f"{type(exc).__name__}: {exc}"


def _ssh_remote_stop(ssh_target: str, remote_repo: str, timeout: float) -> tuple[bool, str]:
    remote = f"cd {remote_repo} && scripts/real_robot/jetson_stop.sh"
    try:
        proc = subprocess.run(["ssh", "-o", "ConnectTimeout=5", ssh_target, remote], timeout=timeout, check=False)
        return proc.returncode == 0, f"ssh exit code {proc.returncode}"
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"


def cmd_start(args) -> int:
    root = _repo_root()
    host = os.environ.get("NOSD_WINDOWS_HOST", "127.0.0.1")
    port = int(os.environ.get("NOSD_WINDOWS_PORT", "8765"))
    jetson_ssh = os.environ.get("NOSD_JETSON_SSH", "jetson@192.168.124.36")
    jetson_host = os.environ.get("NOSD_JETSON_HOST", jetson_ssh.split("@")[-1])
    jetson_port = int(os.environ.get("NOSD_JETSON_PORT", "8766"))
    remote_repo = os.environ.get("NOSD_JETSON_REPO", "/home/jetson/RIDE-VLA")
    config = Path(os.environ.get("NOSD_WINDOWS_CONFIG", str(root / "configs" / "real_robot" / "windows_host.example.yaml")))
    health_host = "127.0.0.1" if host in ("0.0.0.0", "::") else host
    ui_url = f"http://{health_host}:{port}"
    health_url = f"{ui_url}/healthz"
    pidfile = _pid_path(root)
    log_path = root / "runs" / "real_robot" / "windows_app.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)

    if _http_ok(health_url):
        print(f"Local Windows app already running at {ui_url}")
        if not args.no_browser:
            webbrowser.open(ui_url)
        return 0

    if not args.skip_jetson:
        if not _tcp_ok(jetson_host, jetson_port):
            print(f"Jetson service {jetson_host}:{jetson_port} not reachable; starting it via local authorized SSH ({jetson_ssh})...")
            ok, detail = _ssh_remote_start(jetson_ssh, remote_repo, timeout=max(20.0, args.timeout))
            if not ok:
                print(f"ERROR: could not start Jetson service automatically ({detail}).")
                print("Check your local SSH access or run scripts/real_robot/jetson_start.sh on the Jetson, then retry.")
                return 1
        deadline = time.time() + args.timeout
        while time.time() < deadline and not _tcp_ok(jetson_host, jetson_port):
            time.sleep(0.5)
        if not _tcp_ok(jetson_host, jetson_port):
            print(f"ERROR: Jetson service {jetson_host}:{jetson_port} did not become reachable within {args.timeout:.0f}s.")
            return 1
        print(f"Jetson service reachable at {jetson_host}:{jetson_port}")

    if not config.is_file():
        print(f"ERROR: Windows config not found: {config}")
        return 1
    command = [
        _python_exe(root), "-m", "real_robot", "windows-app",
        "--config", str(config), "--host", host, "--port", str(port),
        "--jetson-host", jetson_host, "--jetson-port", str(jetson_port),
    ]
    log_file = log_path.open("a", encoding="utf-8")
    kwargs = dict(cwd=str(root), stdin=subprocess.DEVNULL, stdout=log_file, stderr=subprocess.STDOUT, close_fds=True)
    if os.name == "nt":
        kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS
    else:
        kwargs["start_new_session"] = True
    try:
        proc = subprocess.Popen(command, **kwargs)
    except Exception as exc:
        print(f"ERROR: failed to launch local Windows app: {type(exc).__name__}: {exc}")
        return 1
    finally:
        log_file.close()
    pidfile.write_text(f"{proc.pid}\n", encoding="utf-8")
    deadline = time.time() + args.timeout
    while time.time() < deadline and not _http_ok(health_url):
        if proc.poll() is not None:
            break
        time.sleep(0.5)
    if not _http_ok(health_url):
        print(f"ERROR: local Windows app did not become healthy at {health_url}; see {log_path}")
        if proc.poll() is None:
            proc.terminate()
        return 1
    print(f"Windows app healthy at {ui_url}")
    if not args.no_browser:
        webbrowser.open(ui_url)
    print(f"Log: {log_path}    PID file: {pidfile}")
    return 0


def cmd_stop(args) -> int:
    root = _repo_root()
    pidfile = _pid_path(root)
    rc = 0
    pid = _read_pid(pidfile) if pidfile.is_file() else None
    if pid is not None:
        try:
            if os.name == "nt":
                subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], check=False,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            else:
                os.kill(pid, signal.SIGTERM)
            print(f"Sent stop to local Windows app PID {pid}")
        except ProcessLookupError:
            print(f"Local Windows app PID {pid} already exited")
        except Exception as exc:
            print(f"WARNING: could not stop local Windows app PID {pid}: {type(exc).__name__}: {exc}")
            rc = 1
        try:
            pidfile.unlink()
        except FileNotFoundError:
            pass
    else:
        print("No local Windows app PID file; nothing to stop locally.")

    if not args.skip_jetson:
        jetson_ssh = os.environ.get("NOSD_JETSON_SSH", "jetson@192.168.124.36")
        remote_repo = os.environ.get("NOSD_JETSON_REPO", "/home/jetson/RIDE-VLA")
        ok, detail = _ssh_remote_stop(jetson_ssh, remote_repo, timeout=max(15.0, args.timeout))
        if ok:
            print(f"Requested graceful Jetson service stop via {jetson_ssh}")
        else:
            print(f"WARNING: could not stop Jetson service via SSH ({detail}).")
            rc = 1
    return rc


def cmd_status(args) -> int:
    host = os.environ.get("NOSD_WINDOWS_HOST", "127.0.0.1")
    port = int(os.environ.get("NOSD_WINDOWS_PORT", "8765"))
    health_host = "127.0.0.1" if host in ("0.0.0.0", "::") else host
    jetson_ssh = os.environ.get("NOSD_JETSON_SSH", "jetson@192.168.124.36")
    jetson_host = os.environ.get("NOSD_JETSON_HOST", jetson_ssh.split("@")[-1])
    jetson_port = int(os.environ.get("NOSD_JETSON_PORT", "8766"))
    print(json.dumps({
        "windows_ui_url": f"http://{health_host}:{port}",
        "windows_ui_healthy": _http_ok(f"http://{health_host}:{port}/healthz"),
        "jetson_service_tcp_reachable": _tcp_ok(jetson_host, jetson_port),
        "jetson_service": f"{jetson_host}:{jetson_port}",
    }, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    for name in ("start", "stop"):
        sp = sub.add_parser(name)
        sp.add_argument("--skip-jetson", action="store_true", help="do not use SSH to start/stop Jetson service")
        sp.add_argument("--timeout", type=float, default=30.0)
        if name == "start":
            sp.add_argument("--no-browser", action="store_true")
    sub.add_parser("status")
    args = p.parse_args(argv)
    if args.command == "start":
        return cmd_start(args)
    if args.command == "stop":
        return cmd_stop(args)
    return cmd_status(args)


if __name__ == "__main__":
    raise SystemExit(main())
