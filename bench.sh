#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
export ROS_DOMAIN_ID=73 ROS_LOCALHOST_ONLY=1
source instalacion/entorno_ros.sh
ads_cargar_ros
if [[ "$1" = build ]]; then exec bash instalacion/01_compilar.sh; fi
ads_cargar_setup ros2_ws/install/local_setup.bash
case "$1" in
 demo) exec ros2 launch ads_ros bench.launch.py demo:=true ;;
 real) token="${2:-$PWD/runtime/bridge_token.txt}"; test -s "$token" || { echo "Start vision and supply its token file path."; exit 2; }; exec ros2 launch ads_ros bench.launch.py demo:=false "token_file:=$token" ;;
 check) exec bash instalacion/05_verificar_demo.sh ;;
 start|stop) flag=true; [[ "$1" = stop ]] && flag=false; exec ros2 service call /ads/session/set_active std_srvs/srv/SetBool "{data: $flag}" ;;
 scenario) exec ros2 param set /ads_demo_manual scenario "${2:?authorized, denied, no_face, or camera_error}" ;;
 record) mkdir -p evidence; exec ros2 bag record -o "evidence/bag_$(date +%Y%m%d_%H%M%S)_$$" /ads/auth_decision /ads/receiver_log /ads/auth_ok /ads/status /ads/virtual_start_event ;;
 audit) exec ros2 topic echo /ads/receiver_log ;;
 *) echo "Usage: bash bench.sh build|demo|real [token_path]|check|start|stop|scenario CASE|record|audit"; exit 2 ;;
esac
