#!/usr/bin/env python3
"""Cross-platform launcher for STEM-EELS Scratch Workbench."""
import argparse
from contextlib import ExitStack
from threading import Thread
import uvicorn


def main() -> None:
    parser = argparse.ArgumentParser(description="Start STEM-EELS Scratch Workbench")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Port (default: 8765)")
    parser.add_argument("--pi-chat", action=argparse.BooleanOptionalAction, default=True,
                        help="Local Pi connection (default on; use --no-pi-chat for manual-only mode)")
    parser.add_argument('--no-browser', action='store_true', help='Do not open a desktop browser automatically')
    args = parser.parse_args()
    if args.pi_chat:
        if args.host not in ("127.0.0.1", "localhost", "::1"):
            parser.error("Pi requires a loopback --host; for manual-only mode use --no-pi-chat")
        from secrets import token_urlsafe
        from workbench.server import app, engine
        from workbench.chat_http import mount_chat
        origin = f"http://{'[::1]' if args.host == '::1' else args.host}:{args.port}"
        from workbench.browser_launch import launch_file, open_browser, windows_path
        key, ticket = token_urlsafe(32), token_urlsafe(32)
        mount_chat(app, engine, origin, key, launch_ticket=ticket)
        with ExitStack() as resources:
            path = resources.enter_context(launch_file(origin, ticket))
            windows = windows_path(path)

            class DesktopServer(uvicorn.Server):
                async def startup(self, sockets=None):
                    await super().startup(sockets=sockets)
                    if self.started:
                        print(f"工作台：{origin}/\n本机浏览器入口：{path}", flush=True)
                        if windows:
                            print(f"Windows 浏览器入口：{windows}", flush=True)
                        if not args.no_browser:
                            Thread(target=open_browser, args=(path,windows), daemon=True).start()

                async def shutdown(self, sockets=None):
                    try:
                        await super().shutdown(sockets=sockets)
                    finally:
                        # Uvicorn may re-raise SIGTERM before run() returns to its caller.
                        resources.close()

            DesktopServer(uvicorn.Config(app, host=args.host, port=args.port, proxy_headers=False)).run()
        return
    print(f"Starting STEM-EELS Scratch Workbench at http://{args.host}:{args.port}")
    uvicorn.run("workbench.server:app", host=args.host, port=args.port, reload=False)


if __name__ == "__main__":
    main()
