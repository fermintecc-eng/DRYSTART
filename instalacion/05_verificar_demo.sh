#!/usr/bin/env bash
set -eo pipefail
task_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$task_root/instalacion/entorno_ros.sh"
ads_cargar_ros
ads_cargar_setup "$task_root/ros2_ws/install/local_setup.bash"
mkdir -p "$task_root/evidencia"
echo 'Detén las otras demos y puentes antes de esta comprobación.'
ros2 launch ads_ros demo.launch.py > "$task_root/evidencia/demo_verificacion_nodos.txt" 2>&1 &
task_pid=$!
trap 'kill -INT "$task_pid" 2>/dev/null || true' EXIT
/usr/bin/python3 "$task_root/scripts/check_ros_demo.py" \
  | tee "$task_root/evidencia/06_verificacion_demo.json"
