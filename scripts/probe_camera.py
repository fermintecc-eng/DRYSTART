"""Short camera/USB test. Saves statistics, not biometric images."""
import argparse
import json
import platform
import time
from pathlib import Path


def probe(kind, index, count):
    import numpy as np
    records = []
    start = time.monotonic()
    meta = {"kind": kind, "python_platform": platform.platform()}
    if kind == "l515":
        import pyrealsense2 as rs
        ctx = rs.context()
        device = next((d for d in ctx.query_devices() if "L515" in d.get_info(rs.camera_info.name).upper()), None)
        if device is None:
            raise RuntimeError("No se encontró L515. Revisa cable USB 3, permisos y SDK.")
        for name in ["name", "firmware_version", "usb_type_descriptor"]:
            key = getattr(rs.camera_info, name)
            meta[name] = device.get_info(key) if device.supports(key) else None
        pipe, cfg = rs.pipeline(ctx), rs.config()
        cfg.enable_device(device.get_info(rs.camera_info.serial_number))
        cfg.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
        cfg.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
        profile = pipe.start(cfg)
        scale = profile.get_device().first_depth_sensor().get_depth_scale()
        try:
            for _ in range(count):
                f = pipe.wait_for_frames(2000)
                c, d = f.get_color_frame(), f.get_depth_frame()
                records.append({"valid": bool(c and d), "depth_valid_fraction": float((np.asanyarray(d.get_data()) > 0).mean()) if d else None})
        finally:
            pipe.stop()
        meta["depth_scale_m"] = scale
    else:
        import cv2
        backend = cv2.CAP_DSHOW if platform.system() == "Windows" else cv2.CAP_V4L2
        cap = cv2.VideoCapture(index, backend)
        try:
            if not cap.isOpened():
                raise RuntimeError("Webcam no disponible. Verifica índice y permisos.")
            for _ in range(count):
                ok, frame = cap.read()
                records.append({"valid": bool(ok and frame is not None), "shape": list(frame.shape) if ok else None})
        finally:
            cap.release()
    elapsed = time.monotonic()-start
    return {"metadata": meta, "requested": count, "valid_frames": sum(r["valid"] for r in records),
            "elapsed_s": elapsed, "observed_fps_including_startup": count/elapsed, "frames": records}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--kind", choices=["webcam", "l515"], default="webcam")
    p.add_argument("--index", type=int, default=0)
    p.add_argument("--frames", type=int, default=90)
    p.add_argument("--out", type=Path, default=Path("outputs/local/camera_probe.json"))
    a=p.parse_args()
    if a.frames < 1: p.error("--frames debe ser positivo")
    a.out.parent.mkdir(parents=True,exist_ok=True)
    try:
        result=probe(a.kind,a.index,a.frames)
    except Exception as e:
        a.out.write_text(json.dumps({"ok":False,"error":f"{type(e).__name__}: {e}"}, indent=2))
        raise SystemExit(f"Fallo registrado en {a.out}: {e}")
    a.out.write_text(json.dumps(result,indent=2))
    print(a.out)
