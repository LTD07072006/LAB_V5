import sys
sys.stdout.reconfigure(encoding="utf-8")
from kaggle.api.kaggle_api_extended import KaggleApi

api = KaggleApi()
api.authenticate()

count = 0
try:
    for event in api.kernels_logs_stream("tdl070706/flamefoot-train"):
        data = event.get("data", "")
        if data:
            sys.stdout.write(data)
            sys.stdout.flush()
            count += 1
            if count > 50:  # print up to 50 chunks then exit to inspect
                break
except Exception as e:
    print("Stream ended or error:", e)
