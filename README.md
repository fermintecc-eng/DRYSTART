# Automated Dry Start · integración y demostración

Empieza por **[CIERRE_ADS.md](CIERRE_ADS.md)**. Incluye la demo interactiva de ROS 2, el HMI, la prueba con la L515, los pasos de CARLA y el guion de presentación.

## Qué cambió en 0.15

- Servicio `/ads/session/set_active` para solicitar una verificación o terminar una sesión externa por terminal o botón.
- Indicador web de solo lectura en `http://127.0.0.1:8181/` y salidas `/ads/auth_ok` y `/ads/status`.
- Demo manual que reproduce autorización, rechazo, ausencia de rostro y falla. El cliente CARLA usa la misma salida del HMI.

Consulta [GUIA_MVP_Y_PORTABILIDAD.md](GUIA_MVP_Y_PORTABILIDAD.md) para repetir las pruebas históricas y [instalacion/LEEME_PRIMERO.md](instalacion/LEEME_PRIMERO.md) si necesitas instalar Humble desde cero.

Contiene la guía desde Windows/Visual Studio Code: instalar Ubuntu mediante WSL, instalar ROS 2 Humble, compilar, ejecutar una demo sin cámara y conectar la copia adaptada del programa.

## Qué cambió en 0.14

- Se conserva el original en `legacy/drive_start12.py`.
- El programa adaptado `drive_start.py` ofrece una API local de observaciones.
- El paquete `ads_ros` incluye su validador y ya no importa una carpeta externa del proyecto al ejecutarse.
- `demo_publisher` publica mensajes identificados como simulados. El receptor los bloquea salvo que la demo los habilite explícitamente.
- Se añadieron launch files y scripts para compilar y guardar evidencia.

## Orden de ejecución

1. Windows: instalar WSL con Ubuntu 22.04 y crear usuario Linux.
2. Ubuntu: `bash instalacion/00_instalar_ros_humble.sh`.
3. Ubuntu: `bash instalacion/01_compilar.sh`.
4. Ubuntu: `bash instalacion/02_demo_sin_camara.sh`.
5. Tras verificar la red local: iniciar `drive_start.py` en Windows y ejecutar `03_conectar_programa.sh` en Ubuntu con la ruta del archivo de token.

La primera integración mantiene la cámara en Windows y comunica decisiones reales a ROS en Linux. La captura L515 ejecutada completamente en Linux es un paso posterior que requiere verificar el SDK y USB.

## Salidas para integrar con ROS 2

La interfaz web muestra la decisión y el panel exporta CSV de pruebas, ingresos y viajes para auditoría. El puente lee el estado de integración del programa de Windows en la API local `/api/integracion/estado` y lo publica como un mensaje ROS 2.

| Tópico | Tipo | Uso |
|---|---|---|
| `/ads/auth_decision` | `ads_interfaces/msg/AuthDecision` | Decisión de ADS. Es el tópico al que se suscribe el receptor. Lo publica el nodo de simulación en el MVP 2 y el puente en el MVP 3. |
| `/ads/receiver_log` | `std_msgs/msg/String` | Registro JSON de banco con `attempt_id`, `accepted`, `reason`, origen simulado y hora de recepción. |
| `/ads/virtual_start_event` | `std_msgs/msg/Bool` | Salida del receptor virtual. `true` indica que el receptor aceptó un intento en el banco. |
| `/ads/source_available` | `std_msgs/msg/Bool` | Estado de cámara y fuente que reporta el puente del MVP 3. |
| `/ads/rgb/image/compressed` | `sensor_msgs/msg/CompressedImage` | Imagen RGB opcional. Está desactivada por defecto en el puente y en la API. |

`AuthDecision` lleva las marcas `stamp` y `valid_until`, la instancia de origen `source_instance`, el `attempt_id` y el seudónimo `subject_id`. Los campos `algorithm_authorized` y `start_observation_valid` indican el resultado del algoritmo y la validez del permiso temporal. `camera_ready`, `rgb_demo`, `simulated` y `reason` describen las condiciones de salida y el motivo.

En el MVP 2, comprueba `simulated: true` y las siete comprobaciones de `evidencia/06_verificacion_demo.json`. En el MVP 3, compara el resultado de la interfaz con el tópico y coteja el mismo `attempt_id` en `/ads/auth_decision` y `/ads/receiver_log`. Conserva ejemplos de autorización y rechazo con `simulated: false`. El supervisor de El Fantástico debe consultar su propio estado vehicular antes de usar esta observación.

## Datos personales y modelos

No se incluyen plantillas faciales. Los pesos ONNX vienen en `models/` mediante Git LFS (`git lfs pull`) y se verifican con `models/models_manifest.json`. El banco se guarda en `data/private/`. `windows/Importar-Registros.ps1` puede copiar las carpetas del programa anterior sin sobrescribirlas ni mezclar CSV de pruebas.

Usa el intérprete de Python donde ya funciona tu L515. No cambies su SDK para esta primera conexión. Para una prueba independiente con webcam, `requirements.txt` contiene el entorno candidato, sin SDK de profundidad.

## Verificación

Las pruebas Python/HTTP de desarrollo se ejecutan con:

```bash
python -m unittest discover -s tests -v
```

No sustituyen la compilación ni la ejecución con ROS en tu laptop. El directorio `evidencia/` se llena cuando tú ejecutas los scripts allí. Los mensajes y el receptor son de banco y no envían una orden de encendido al Taycan.
