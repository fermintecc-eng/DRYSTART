#!/usr/bin/env bash
set -eo pipefail
task_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ $# -ne 1 || ! -r $1 ]]; then
  echo 'Uso: bash instalacion/03_conectar_programa.sh /mnt/c/ruta/ADS_ROS_Inicio/runtime/bridge_token.txt' >&2
  echo 'Primero inicia drive_start.py en Windows y configura WSL con red mirrored.' >&2; exit 2
fi
source "$task_root/instalacion/entorno_ros.sh"
ads_cargar_ros
ads_cargar_setup "$task_root/ros2_ws/install/local_setup.bash"
mkdir -p "$task_root/evidencia"
ros2 launch ads_ros programa.launch.py token_file:="$1" \
  2>&1 | tee "$task_root/evidencia/05_programa_a_ros.txt"
