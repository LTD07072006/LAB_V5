import sys
import time
from pathlib import Path
from kaggle.api.kaggle_api_extended import KaggleApi

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

log_path = Path("kaggle_push/live_log.txt")
log_path.parent.mkdir(parents=True, exist_ok=True)

api = KaggleApi()
api.authenticate()

print("Connecting to live log stream for tdl070706/flamefoot-train...", flush=True)
with open(log_path, "a", encoding="utf-8", errors="replace") as f:
    f.write(f"\n--- MONITOR SESSION AT {time.ctime()} ---\n")

while True:
    status_obj = api.kernels_status("tdl070706/flamefoot-train")
    st = str(status_obj.status)
    fail_msg = str(status_obj.failure_message or "")
    print(f"\n[KERNEL STATUS: {st}] fail_msg: '{fail_msg}'", flush=True)
    
    if "RUNNING" not in st and "QUEUED" not in st:
        print(f"Kernel stopped with status: {st}")
        break

    try:
        for event in api.kernels_logs_stream("tdl070706/flamefoot-train"):
            data = event.get("data", "")
            if data:
                with open(log_path, "a", encoding="utf-8", errors="replace") as f:
                    f.write(data)
                    f.flush()
                sys.stdout.write(data)
                sys.stdout.flush()
    except Exception as e:
        print(f"\n[Stream reconnecting in 5s... reason: {e}]", flush=True)
        time.sleep(5)
