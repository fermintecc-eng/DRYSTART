#!/usr/bin/env bash
# Ejecutar DENTRO de Ubuntu 22.04, no en PowerShell ni en una venv.
set -euo pipefail
source /etc/os-release
if [[ ${ID:-} != ubuntu || ${VERSION_ID:-} != 22.04 ]]; then
  echo 'Este instalador requiere Ubuntu 22.04. Abre Ubuntu-22.04 desde WSL.' >&2
  exit 2
fi
if [[ -n ${VIRTUAL_ENV:-} || -n ${CONDA_PREFIX:-} ]]; then
  echo 'Sal de la venv/Conda antes de instalar ROS. Usa la terminal Ubuntu normal.' >&2
  exit 2
fi
task_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
mkdir -p "$task_root/evidencia"
exec > >(tee "$task_root/evidencia/01_instalacion_ros.txt") 2>&1
echo "Inicio instalación Ubuntu $VERSION_ID / ROS 2 Humble: $(date -Iseconds)"
sudo apt-get update
sudo apt-get install -y locales software-properties-common curl ca-certificates
sudo locale-gen en_US.UTF-8
sudo update-locale LANG=en_US.UTF-8
export LANG=en_US.UTF-8
sudo add-apt-repository -y universe
sudo apt-get update
sudo apt-get upgrade -y
task_temp="$(mktemp -d -t ads-ros-install.XXXXXX)"
trap 'rm -rf "$task_temp"' EXIT
curl --fail --location --retry 2 --connect-timeout 15 \
  https://api.github.com/repos/ros-infrastructure/ros-apt-source/releases/latest \
  --output "$task_temp/release.json"
task_source_version="$(/usr/bin/python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["tag_name"])' "$task_temp/release.json")"
if [[ ! $task_source_version =~ ^[A-Za-z0-9.+_-]+$ ]]; then
  echo 'Versión inesperada del repositorio oficial de claves ROS.' >&2; exit 2
fi
curl --fail --location --retry 2 --connect-timeout 15 \
  "https://github.com/ros-infrastructure/ros-apt-source/releases/download/${task_source_version}/ros2-apt-source_${task_source_version}.jammy_all.deb" \
  --output "$task_temp/ros2-apt-source.deb"
sudo dpkg -i "$task_temp/ros2-apt-source.deb"
sudo apt-get update
sudo apt-get install -y ros-humble-desktop ros-dev-tools python3-colcon-common-extensions python3-venv
if ! grep -Fq 'source /opt/ros/humble/setup.bash' "$HOME/.bashrc"; then
  printf '\n# Automated Dry Start: entorno ROS 2\nsource /opt/ros/humble/setup.bash\n' >> "$HOME/.bashrc"
fi
set +u
source /opt/ros/humble/setup.bash
set -u
printf '\nROS_DISTRO=%s\n' "$ROS_DISTRO"
/usr/bin/python3 -c 'import rclpy;print("rclpy importado correctamente")'
echo 'Instalación finalizada. Continúa con instalacion/01_compilar.sh.'
