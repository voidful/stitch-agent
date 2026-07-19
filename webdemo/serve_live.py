from __future__ import annotations

import argparse
import os
import socket
import threading
import time
import uuid

import uvicorn


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Serve STITCH-S Live with HTTPS share")
    parser.add_argument("--host", default=os.environ.get("DEMO_HOST", "0.0.0.0"))
    parser.add_argument(
        "--port", type=int, default=int(os.environ.get("DEMO_PORT", "8020"))
    )
    parser.add_argument(
        "--no-share",
        action="store_true",
        default=os.environ.get("DEMO_SHARE", "1") == "0",
    )
    return parser.parse_args()


def wait_for_port(host: str, port: int, timeout: float = 30.0) -> None:
    target = "127.0.0.1" if host in {"0.0.0.0", "::"} else host
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        with socket.socket() as client:
            client.settimeout(0.25)
            if client.connect_ex((target, port)) == 0:
                return
        time.sleep(0.1)
    raise TimeoutError(f"Server did not open {target}:{port} within {timeout}s")


def main() -> None:
    args = parse_args()
    config = uvicorn.Config(
        "webdemo.app:app",
        host=args.host,
        port=args.port,
        log_level="info",
    )
    server = uvicorn.Server(config)
    server_thread = threading.Thread(
        target=server.run, name="stitch-live-uvicorn", daemon=False
    )
    server_thread.start()
    tunnels = []
    try:
        wait_for_port(args.host, args.port)
        print(f"Local URL:  http://127.0.0.1:{args.port}", flush=True)
        if not args.no_share:
            from gradio.networking import setup_tunnel
            from gradio.tunneling import CURRENT_TUNNELS

            public_url = setup_tunnel(
                "127.0.0.1",
                args.port,
                uuid.uuid4().hex,
                None,
                None,
            )
            tunnels = list(CURRENT_TUNNELS)
            print(f"Public URL: {public_url}", flush=True)
        while server_thread.is_alive():
            server_thread.join(timeout=0.5)
    except KeyboardInterrupt:
        server.should_exit = True
    finally:
        server.should_exit = True
        for tunnel in tunnels:
            tunnel.kill()
        server_thread.join(timeout=30)


if __name__ == "__main__":
    main()
