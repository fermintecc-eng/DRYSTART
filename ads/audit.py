"""Environment audit without importing the camera application."""
import ast
import hashlib
import importlib
import importlib.metadata as metadata
import json
import os
import platform
import subprocess
import sys
from pathlib import Path


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def collect_environment(root):
    root = Path(root)
    result = {"python": sys.version, "executable": sys.executable,
              "system": platform.system(), "release": platform.release(),
              "machine": platform.machine(), "ros_distro": os.environ.get("ROS_DISTRO"),
              "packages": {}, "imports": {}, "models": {}}
    for package in ["numpy", "opencv-python", "opencv-contrib-python", "opencv-python-headless",
                    "Flask", "Werkzeug", "pyrealsense2", "mediapipe", "scikit-learn"]:
        try:
            result["packages"][package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            result["packages"][package] = None
    for module in ["numpy", "cv2", "flask", "pyrealsense2", "rclpy"]:
        try:
            obj = importlib.import_module(module)
            result["imports"][module] = {"ok": True, "version": getattr(obj, "__version__", None)}
            if module == "cv2":
                result["opencv_face_apis"] = {name: hasattr(obj, name) for name in ["FaceDetectorYN", "FaceRecognizerSF"]}
        except Exception as e:
            result["imports"][module] = {"ok": False, "error": f"{type(e).__name__}: {e}"}
    for command, name in [([sys.executable,"-m","pip","freeze"], "pip_freeze"),
                           ([sys.executable,"-m","pip","check"], "pip_check"),
                           (["git","-C",str(root),"rev-parse","HEAD"], "git_commit")]:
        try:
            p = subprocess.run(command, capture_output=True, text=True, timeout=20)
            result[name] = {"returncode": p.returncode, "stdout": p.stdout.strip(), "stderr": p.stderr.strip()}
        except (OSError, subprocess.TimeoutExpired) as e:
            result[name] = {"error": str(e)}
    code = root / "drive_start.py"
    if code.exists():
        result["code_sha256"] = digest(code)
        wanted = {"UMBRAL", "UMBRAL_IR", "MARGEN", "TIEMPO_ESTABLE", "TIEMPO_LIMITE", "VALIDOS_MIN", "RELIEVE_MIN_MM", "NARIZ_MIN_MM", "EDAD_MAX_CUADRO", "TIEMPO_ESTABLE_VIAJE"}
        constants = {}
        for node in ast.parse(code.read_text(encoding="utf-8")).body:
            if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) and node.targets[0].id in wanted:
                constants[node.targets[0].id] = ast.literal_eval(node.value)
        result["experimental_constants"] = constants
    for p in (root/"models").glob("*.onnx"):
        result["models"][p.name] = {"sha256": digest(p), "bytes": p.stat().st_size}
    return result


def save_audit(root, destination):
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(collect_environment(root), indent=2, ensure_ascii=False), encoding="utf-8")
    return path
