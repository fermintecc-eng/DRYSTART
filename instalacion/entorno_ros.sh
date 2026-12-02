#!/usr/bin/env bash
# Carga el entorno de ROS y, cuando se solicita, el workspace local.

ads_cargar_setup() {
  local archivo="$1" restaurar_nounset=0
  if [[ ! -r "$archivo" ]]; then
    printf 'No encuentro %s. Comprueba la instalación de ROS o compila primero el workspace.\n' "$archivo" >&2
    return 2
  fi
  if [[ $- == *u* ]]; then
    restaurar_nounset=1
    set +u
  fi
  source "$archivo"
  if (( restaurar_nounset )); then
    set -u
  fi
}

ads_cargar_ros() {
  ads_cargar_setup "${ADS_ROS_SETUP:-/opt/ros/${ROS_DISTRO:-humble}/setup.bash}"
}
