"""Start the local browser interface with Flask and Waitress."""

import argparse
import logging
from pathlib import Path
import threading
import webbrowser
from kinect_pipeline.acquisition import hardware_lock
from kinect_pipeline.lab import DEFAULT_ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument(
        "--demo", action="store_true", help="Use isolated synthetic cameras; no Kinect needed"
    )
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-open", action="store_true")
    args = parser.parse_args()
    if not 1024 <= args.port <= 65535:
        parser.error("Choose a port from 1024 to 65535")
    root = args.data_root or (DEFAULT_ROOT.parent / "lab-demo" if args.demo else DEFAULT_ROOT)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        from waitress import create_server
        from kinect_pipeline.webapp import create_app
        from kinect_pipeline.simulation import SimulatedAcquisition

        with hardware_lock(root / "server"):
            app = create_app(root, SimulatedAcquisition() if args.demo else None)
            server = create_server(app, host="127.0.0.1", port=args.port, threads=4)
            url = f"http://127.0.0.1:{args.port}"
            print(
                f"Kinect Lab: {url}\nData: {root.resolve()}\n"
                + ("SYNTHETIC DEMO — not hardware measurements\n" if args.demo else "")
                + "Press Ctrl+C to stop.",
                flush=True,
            )
            if not args.no_open:
                timer = threading.Timer(0.5, lambda: webbrowser.open(url))
                timer.daemon = True
                timer.start()
            try:
                server.run()
            finally:
                app.extensions["processing"].shutdown()
                app.extensions["jobs"].shutdown()
                server.close()
    except KeyboardInterrupt:
        return 0
    except ImportError as error:
        parser.exit(
            1, f"ERROR: {error}. Install Flask and Waitress in pointcloudgen; see README.md.\n"
        )
    except (ValueError, OSError) as error:
        parser.exit(1, f"ERROR: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
