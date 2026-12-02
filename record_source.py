"""Record changing decisions at the vision API, independently of ROS."""
import argparse
import csv
import json
import time
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.error import URLError

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--token", type=Path, default=Path("runtime/bridge_token.txt"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    request = Request("http://127.0.0.1:8000/api/integracion/estado",
                      headers={"X-ADS-Token": args.token.read_text().strip()})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["observed_unix","source_instance","attempt_id","phase","camera_ready",
                         "rgb_demo","grant","reason","issued_unix","expires_unix"])
        previous = None
        try:
            while True:
                try:
                    with urlopen(request, timeout=1) as response:
                        snap = json.load(response)
                    decision = snap.get("decision") or {}
                    row = [snap.get("instance_id"),decision.get("attempt_id"),snap.get("phase"),
                           snap.get("camera_ready"),decision.get("demo_rgb"),decision.get("algorithm_authorized"),
                           decision.get("reason"),decision.get("issued_at_unix"),decision.get("expires_at_unix")]
                except (URLError, TimeoutError, ValueError) as exc:
                    row = ["","","source_unavailable",False,"","","read_error:"+type(exc).__name__,"",""]
                if row != previous:
                    writer.writerow([time.time(),*row])
                    stream.flush()
                    previous = row
                time.sleep(.10)
        except KeyboardInterrupt:
            pass

if __name__=="__main__":
    main()
