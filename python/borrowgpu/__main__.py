"""borrowgpu relay: runs the relay on this computer, and with --tunnel gives it a temporary public address."""

from __future__ import annotations

import argparse
import asyncio
import logging
import re
import secrets
import shutil
import signal
import subprocess
import threading

from . import files, relay


def main() -> None:
    parser = argparse.ArgumentParser(prog="borrowgpu", description="Run JAX on the GPU of a browser tab on another computer.")
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("relay", help="hand out the page, and connect tabs with Python")
    command.add_argument("--port", type=int, default=4320)
    command.add_argument("--path", help="a secret part of the address (default: a new one with --tunnel, otherwise none)")
    command.add_argument("--tunnel", action="store_true", help="a temporary public address from Cloudflare; needs cloudflared")
    command.add_argument("--cloudflared", default="cloudflared", help="where that program is")
    command.add_argument("--page", action="append", default=[], metavar="https://…", help="another web site whose page may use this relay")
    command.add_argument("--most-megabytes", type=int, help="what one connection may send through here if there is no direct way")
    command.add_argument("--most-tabs", type=int, default=100)
    options = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("websockets").setLevel(logging.ERROR)
    if options.tunnel and not shutil.which(options.cloudflared):
        parser.error("cloudflared is not installed: https://developers.cloudflare.com/cloudflare-one/networks/connectors/cloudflare-tunnel/downloads/")
    path = options.path if options.path is not None else secrets.token_hex(6) if options.tunnel else ""
    tunnel: list[subprocess.Popen] = []

    def ready(address: str) -> None:
        files.write(files.RELAY, {"url": address})
        if options.tunnel:
            port = address.split(":")[2].split("/")[0]
            process = subprocess.Popen(
                [options.cloudflared, "tunnel", "--no-autoupdate", "--url", f"http://127.0.0.1:{port}"], stderr=subprocess.PIPE, text=True
            )
            tunnel.append(process)
            threading.Thread(target=watch, args=(process, address), daemon=True).start()
        else:
            print(f"Open this page in the browser on the computer with the GPU: {address}", flush=True)
            print("Browsers only give a GPU to pages on the same computer or with https, see --tunnel.", flush=True)

    def watch(process: subprocess.Popen, address: str) -> None:
        found = False
        for line in process.stderr:
            public = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", line)
            if public and not found:
                found = True
                print(f"Open this page on the computer with the GPU: {public[0]}/{address.split('/', 3)[3]}", flush=True)
                print('Then, in Python on this computer: gpu = borrowgpu.connect("the code from the page")', flush=True)

    signal.signal(signal.SIGTERM, signal.default_int_handler)
    try:
        asyncio.run(relay.run(options.port, path, ready=ready, pages=tuple(options.page), most_megabytes=options.most_megabytes, most_tabs=options.most_tabs))
    except KeyboardInterrupt:
        pass
    finally:
        files.RELAY.unlink(missing_ok=True)
        for process in tunnel:
            process.terminate()


if __name__ == "__main__":
    main()
