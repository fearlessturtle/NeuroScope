"""Runs explorepy in its own process and passes the signal to NeuroScope."""

import argparse
import json
import os
import sys
import threading


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", required=True)
    parser.add_argument("--interface", default="ble",
                        choices=["ble", "usb", "csv"])
    parser.add_argument("--file", help="ExG file to replay (interface csv)")
    options = parser.parse_args()

    # stdout is for data only
    channel = os.fdopen(os.dup(sys.stdout.fileno()), "w", encoding="utf-8")
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    lock = threading.Lock()

    def send(message: dict) -> None:
        with lock:
            channel.write(json.dumps(message) + "\n")
            channel.flush()

    original_hook = sys.excepthook
    try:
        import explorepy
        from explorepy.stream_processor import TOPICS
    except ImportError as error:
        send({"type": "error", "message": f"explorepy cannot load: {error}"})
        return 1
    finally:
        sys.excepthook = original_hook
    try:
        import sentry_sdk
        sentry_sdk.init()
    except ImportError:
        pass

    done = threading.Event()

    def forward(packet) -> None:
        try:
            _, values = packet.get_data()
            send({
                "type": "data",
                "time": float(packet.timestamp),
                "samples": [[float(v) for v in row] for row in values.T],
            })
        except (BrokenPipeError, ValueError):
            done.set()

    explore = explorepy.Explore()
    try:
        explorepy.set_bt_interface(options.interface)
        explore.connect(device_name=options.device, file_path=options.file)
        info = dict(explore.stream_processor.device_info)
        send({
            "type": "info",
            "rate": float(info["sampling_rate"]),
            "channels": sum(int(flag) for flag in info["adc_mask"]),
            "device": {k: str(v) for k, v in info.items()},
        })
        explore.stream_processor.subscribe(
            callback=forward, topic=TOPICS.raw_ExG
        )
        # closed input means stop
        threading.Thread(
            target=lambda: (sys.stdin.read(), done.set()), daemon=True
        ).start()
        while not done.wait(0.5):
            if not explore.stream_processor.is_connected:
                send({"type": "error", "message": "The device disconnected."})
                return 1
    except Exception as error:
        send({"type": "error", "message": str(error) or repr(error)})
        return 1
    finally:
        try:
            explore.disconnect()
        except Exception as error:
            print(f"Disconnecting failed: {error}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    code = main()
    sys.stderr.flush()
    # explorepy threads may block the exit
    os._exit(code)
