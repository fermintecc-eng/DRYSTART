#!/usr/bin/env bash
set -eo pipefail
task_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$task_root/instalacion/entorno_ros.sh"
ads_cargar_ros
ads_cargar_setup "$task_root/ros2_ws/install/local_setup.bash"
mkdir -p "$task_root/evidencia"
echo 'SIMULACIÓN de transporte. No utiliza cámara y no demuestra reconocimiento facial.'
echo 'Secuencia de 20s: sin rostro, autorizado, externo, vencido y repetido.'
ros2 launch ads_ros demo.launch.py 2>&1 | tee "$task_root/evidencia/04_demo_ros_simulada.txt"
