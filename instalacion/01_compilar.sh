#!/usr/bin/env bash
set -euo pipefail
task_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -n ${VIRTUAL_ENV:-} || -n ${CONDA_PREFIX:-} ]]; then
  echo 'Compila ROS con Python del sistema, fuera de la venv de visión.' >&2; exit 2
fi
source "$task_root/instalacion/entorno_ros.sh"
ads_cargar_ros
mkdir -p "$task_root/evidencia"
cd "$task_root/ros2_ws"

# Una compilación anterior puede haber generado una carpeta donde ament
# necesita crear un enlace simbólico para la interfaz de Python.
task_generated_interface=build/ads_interfaces/ament_cmake_python/ads_interfaces/ads_interfaces
if [[ -d "$task_generated_interface" && ! -L "$task_generated_interface" ]]; then
  task_backup="$(mktemp -d "$task_root/evidencia/compilacion_anterior.XXXXXX")"
  mv -- build "$task_backup/"
  if [[ -e install || -L install ]]; then
    mv -- install "$task_backup/"
  fi
  printf 'Compilación anterior respaldada en %s\n' "$task_backup"
fi

colcon build --symlink-install --cmake-args -DPython3_EXECUTABLE=/usr/bin/python3 \
  2>&1 | tee "$task_root/evidencia/02_compilacion.txt"
ads_cargar_setup install/local_setup.bash
ros2 interface show ads_interfaces/msg/AuthDecision | tee "$task_root/evidencia/03_interfaz.txt"
ros2 pkg executables ads_ros
echo 'Listo. Ejecuta bash instalacion/02_demo_sin_camara.sh.'
