#!/usr/bin/env bash
set -eo pipefail
task_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$task_root/instalacion/entorno_ros.sh"
ads_cargar_ros
ads_cargar_setup "$task_root/ros2_ws/install/local_setup.bash"
mkdir -p "$task_root/evidencia"
task_log="$task_root/evidencia/entorno_ros.txt"
{
 date -Iseconds
 cat /etc/os-release
 uname -m
 printf 'ROS_DISTRO=%s\n' "$ROS_DISTRO"
 printf 'ROS_DOMAIN_ID=%s\n' "${ROS_DOMAIN_ID:-0}"
 printf 'RMW_IMPLEMENTATION=%s\n' "${RMW_IMPLEMENTATION:-predeterminado}"
 /usr/bin/python3 --version
 ros2 node list
 ros2 topic list -t
 ros2 topic info /ads/auth_decision --verbose
} | tee "$task_log"
echo 'Graba 15s de mensajes. Si no hay mensajes, inicia primero la demo o el puente.'
task_messages="$task_root/evidencia/mensajes.txt"
PYTHONUNBUFFERED=1 timeout 15s ros2 topic echo /ads/auth_decision > "$task_messages" || test "$?" -eq 124
if [[ ! -s "$task_messages" ]]; then
  echo 'La grabación está vacía. Comprueba que el publicador esté activo y repite la captura.' >&2
  exit 1
fi
echo 'Evidencia guardada en evidencia/. Adjunta también una captura de Ubuntu y ambas terminales.'
