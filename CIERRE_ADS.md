# Automated Dry Start · demo de integración

ADS verifica el rostro con la cámara del habitáculo y emite un permiso de inicio de **dos segundos**. El controlador conserva el registro de usuarios y el panel de pruebas. La pantalla del conductor muestra un indicador de estado. La máquina de estados externa recibe el permiso por ROS 2 y aplica sus condiciones de transición. CARLA representa el permiso con los faros de un auto estacionado.

## 1. Demostración rápida en Ubuntu 22.04 / ROS 2 Humble

Clona el repositorio. Los modelos ONNX vienen en Git LFS, así que instala `git-lfs` antes de clonar. Si usas WSL, clónalo dentro de Linux para compilar; la cámara usa además una copia en Windows (apartado 3).

```bash
sudo apt install -y git git-lfs && git lfs install
git clone https://github.com/fermintecc-eng/DRYSTART.git ~/ads/DRYSTART
cd ~/ads/DRYSTART
bash instalacion/01_compilar.sh
```

En Ubuntu nativo son los mismos pasos. Si Humble aún no está instalado, abre [la guía de instalación](instalacion/LEEME_PRIMERO.md). Si aparece un error de dependencia de `std_srvs`, en Ubuntu ejecuta `sudo apt install ros-humble-std-srvs` y vuelve a compilar.

**Terminal de Ubuntu 1.** Cierra cualquier demo o puente ADS anterior. Inicia la demo manual y deja la terminal abierta. Debe haber un solo publicador de `/ads/auth_decision` por prueba.

```bash
cd ~/ads/DRYSTART
source /opt/ros/humble/setup.bash
source ros2_ws/install/local_setup.bash
ros2 launch ads_ros integracion.launch.py demo:=true
```

En un navegador de tu laptop, abre **[http://127.0.0.1:8181](http://127.0.0.1:8181/)**. La pantalla muestra **Simulación**. Si Windows no llega a ese puerto de WSL, prueba el navegador en Ubuntu o comprueba la conexión local de WSL con la guía del apartado 3.

**Terminal de Ubuntu 2.** Carga el mismo entorno y solicita el primer intento. La respuesta `success=True` del servicio indica que se aceptó la solicitud. El resultado facial se recibe después por los tópicos.

```bash
cd ~/ads/DRYSTART
source /opt/ros/humble/setup.bash
source ros2_ws/install/local_setup.bash
ros2 service call /ads/session/set_active std_srvs/srv/SetBool '{data: true}'
```

Para el primer caso verás **Verificando rostro → Autorizado → Autorización vencida**. Deja el navegador visible antes de llamar al servicio.

| Caso | Comando previo en la terminal 2 | Resultado esperado tras solicitar el intento |
|---|---|---|
| Autorización | `ros2 param set /ads_demo_manual scenario authorized` | Verde, `AUTHORIZED`, `auth_ok=true` durante la ventana |
| Persona externa | `ros2 param set /ads_demo_manual scenario denied` | Rojo, `DENIED`, `auth_ok=false` |
| Sin rostro en la zona | `ros2 param set /ads_demo_manual scenario no_face` | Ámbar, `NO_FACE`, `auth_ok=false` |
| Falla de cámara | `ros2 param set /ads_demo_manual scenario camera_error` | Ámbar, `ERROR`, `auth_ok=false` |

Después de elegir cada caso, vuelve a llamar al servicio con `{data: true}`. Para volver al estado **En espera**, llama con `{data: false}` en cualquier momento. Puedes verificar los datos en otras terminales con el mismo entorno cargado.

```bash
ros2 topic echo /ads/auth_decision
# En otra terminal:
ros2 topic echo /ads/auth_ok
# Para los estados de pantalla:
ros2 topic echo /ads/status
```

Para mostrar la conexión entre nodos, abre `rqt_graph` con la demo activa. En modo simulado debe verse `ads_demo_manual → /ads/auth_decision → ads_hmi`. Un `true` aislado acredita una publicación. Registra también un rechazo y la vuelta a `false`.

## 2. Contrato para la máquina de estados y el HMI

| Entrada o salida | Tipo | Uso |
|---|---|---|
| **`/ads/session/set_active`** | `std_srvs/srv/SetBool` | `true` pide verificar a quien está frente a la cámara. `false` cancela o termina el intento o la sesión iniciada por esta entrada. |
| **`/ads/auth_decision`** | `ads_interfaces/msg/AuthDecision` | Entrada de la máquina de estados del laboratorio. Incluye vigencia, causa, identificador del intento y origen. |
| `/ads/auth_ok` | `std_msgs/msg/Bool` | Indicador de permiso vigente. Úsalo para una luz, un HMI propio o la demo. |
| `/ads/status` | `std_msgs/msg/String` | Estado del HMI. Valores `IDLE`, `CHECKING`, `AUTHORIZED`, `DENIED`, `NO_FACE`, `ERROR`, `EXPIRED`, `UNAVAILABLE` y `RGB_DEMO`. |

Un pulsador físico debe enviar una solicitud al servicio a través de su nodo de entrada. Envía una llamada por pulsación y espera su respuesta. Inicia ADS y el puente antes de utilizar el botón.

Para el equipo receptor, comparte `ros2_ws/src/ads_interfaces` o compila el workspace en el equipo de destino. Usa el mismo `ROS_DOMAIN_ID`, QoS **Reliable, Volatile, Keep Last 1** y relojes sincronizados. El receptor comprueba `camera_ready`, `algorithm_authorized`, `start_observation_valid`, `valid_until`, `rgb_demo` y `simulated`. Consume cada pareja `(source_instance, attempt_id)` una vez. El código de referencia está en `ads_ros/protocol.py` y `ads_ros/receiver.py` dentro del paquete ROS.

En la máquina externa, una solicitud aceptada abre el estado de verificación. Una observación vigente y las condiciones del supervisor permiten una transición de inicio. El rechazo, la cancelación o la ausencia de mensajes impiden iniciar. Una vez iniciada una sesión, su estado y la lógica de apagado corresponden al supervisor. La expiración del permiso de inicio y la detección de que el ocupante salió son eventos distintos.

## 3. Prueba real con la L515

Detén la demo sintética con **Ctrl+C** en la terminal 1. En Windows, clona el repositorio con `git clone https://github.com/fermintecc-eng/DRYSTART.git C:\DRYSTART` (Git para Windows incluye LFS), abre `C:\DRYSTART` en VS Code y ejecuta `python .\drive_start.py` con el intérprete donde ya funciona la L515. Para reutilizar el registro, sigue el apartado de importación de [la guía existente](instalacion/LEEME_PRIMERO.md). En `http://127.0.0.1:8000/`, selecciona la L515 y confirma que la cámara y el análisis estén listos. Registra un usuario si el banco activo está vacío.

Desde Ubuntu comprueba que puedes abrir el controlador de Windows. Debe responder `200`.

```bash
curl -sS -o /dev/null -w '%{http_code}\n' --max-time 3 http://127.0.0.1:8000/
```

Si Windows 11 y WSL están separados por la red NAT, consulta el apartado de red de [la guía anterior](GUIA_MVP_Y_PORTABILIDAD.md) y [la documentación de Microsoft sobre modo reflejado](https://learn.microsoft.com/windows/wsl/networking). Si el controlador corre en Ubuntu con la L515 ya validada allí, la ruta del token será `$PWD/runtime/bridge_token.txt`.

Si el `curl` de Ubuntu devuelve `000` y el panel abre en Windows, comprueba desde Ubuntu que `curl.exe --noproxy '*' --fail --max-time 3 -o NUL -w '%{http_code}\n' http://127.0.0.1:8000/` devuelve `200`. Con el entorno de ROS cargado y los nodos ADS anteriores detenidos, inicia el puente y el HMI mediante interoperabilidad:

```bash
python3 /mnt/c/DRYSTART/scripts/ads_wsl_interop.py --ros-args -p token_file:=/mnt/c/DRYSTART/runtime/bridge_token.txt
```

Usa el puerto del HMI que se imprime al arrancar. Con esta variante, continúa directamente con la llamada al servicio desde otra terminal Ubuntu.

**Terminal de Ubuntu 1**, con el entorno de ROS ya cargado.

```bash
ros2 launch ads_ros integracion.launch.py demo:=false \
  token_file:=/mnt/c/DRYSTART/runtime/bridge_token.txt
```

Llama al mismo servicio de la sección 1 con la persona registrada frente a la cámara. Después termina la sesión externa con `{data: false}` y repite con una persona externa. En un intento sin rostro, espera hasta ocho segundos por el resultado del controlador. Registra `simulated: false`, un `attempt_id` y el motivo en la terminal. Para comprobar pérdida de fuente, cierra el controlador y confirma `UNAVAILABLE` y `auth_ok=false`. Si reinicias el controlador, reinicia el puente para que lea el token actualizado.

Para guardar el intercambio, usa `ros2 topic echo /ads/auth_decision | tee evidencia/07_decisiones_hmi.txt` desde el directorio del proyecto. Incluye en el video el mismo intento mientras cambian la salida y la pantalla.

Cuando trabajes desde el panel original, termina allí la sesión que abrió el panel. Para la demo del botón, inicia y termina desde el servicio. Una webcam RGB sigue sirviendo para las pruebas del algoritmo, con el permiso de inicio deshabilitado.

## 4. CARLA · ver el encendido y apagado

**Ruta más corta.** Usa el servidor del laboratorio si está disponible y confirma su versión. Si necesitas instalarlo, usa el paquete precompilado. Para esta guía elegí **CARLA 0.9.15 y Python 3.10 x64**. El simulador es el programa grande que dibuja el mapa. El paquete `carla` de Python es el cliente que se conecta al simulador. Ambos deben tener la misma versión.

1. Descarga el paquete de servidor Windows desde [CARLA 0.9.15](https://github.com/carla-simulator/carla/releases/tag/0.9.15). Descomprímelo en `C:\CARLA_0.9.15`. Si el servidor ya está ejecutándose en el laboratorio, pasa al paso 3.
2. Abre PowerShell y ejecuta estas dos líneas. El modo Low es un buen punto de partida para tu RTX 4050. La guía de esa versión indica 6 GB de GPU como mínimo, recomienda 8 GB y estima cerca de 20 GB de espacio para CARLA. [Instalación del paquete](https://carla.readthedocs.io/en/0.9.15/start_quickstart/) · [Opciones de render](https://carla.readthedocs.io/en/0.9.15/adv_rendering_options/)

   ```powershell
   Set-Location C:\CARLA_0.9.15
   .\CarlaUE4.exe -quality-level=Low -ResX=960 -ResY=540 -windowed
   ```

3. Desde PowerShell, con [Python 3.10 x64](https://www.python.org/downloads/release/python-31011/) disponible y el HMI ya abierto, ejecuta lo siguiente. La API para Windows y Linux incluye un wheel CPython 3.10. Para otro servidor, ajusta la versión de la API y el intérprete según su documentación. [Distribuciones de la API 0.9.15](https://pypi.org/project/carla/0.9.15/#files)

   ```powershell
   Set-Location C:\DRYSTART
   py -3.10 -m venv .venv-carla
   .\.venv-carla\Scripts\python.exe -m pip install carla==0.9.15
   .\.venv-carla\Scripts\python.exe carla_demo.py
   ```

   Si el simulador está en otro equipo, añade `--host IP_DEL_SERVIDOR --port 2000`. En un servidor compartido, usa `--keep-spectator` para conservar la vista. El script crea un actor temporal en un punto libre del mapa. El cliente se ejecuta en tu laptop y sigue consultando el HMI local.

4. Pon CARLA y el HMI lado a lado. Con `scenario authorized`, solicita el intento desde ROS 2. Los faros pasan de **OFF** a **READY** mientras aparece **Autorizado**. Al vencer el permiso o cancelarse, vuelven a **OFF**. Con `denied` o `no_face` deben quedarse apagados. El coche permanece frenado. Registra el HMI y la terminal de CARLA junto con el simulador para captar la ventana de dos segundos.

El guion utiliza `vehicle.audi.etron`, un auto disponible con luces en CARLA 0.9.15. Puedes mostrar el render del Taycan en la presentación. Si quieres usar el Taycan como actor con faros, hace falta el modelo 3D editable, su malla y materiales, y configurar el blueprint en Unreal. Una imagen renderizada puede servir como referencia visual. [Luces en CARLA](https://carla.readthedocs.io/en/0.9.15/core_actors/#vehicle-lights) · [Importar un vehículo](https://carla.readthedocs.io/en/0.9.15/tuto_A_add_vehicle/)

## 5. MVP, evidencia y guion

| MVP | Qué demuestra | Evidencia para mostrar |
|---|---|---|
| **1 · Face ID local** | La L515 y el banco de usuarios distinguen permiso, rechazo y ausencia de rostro. | Video o resultados previos. El piloto auditado reúne 411 intentos deduplicados. |
| **2 · ROS 2** | Un productor y un receptor intercambian la decisión y su vigencia. | Tu captura anterior del verificador de WSL. Para esta versión nueva, captura el grafo y un `topic echo` con `simulated: true`. |
| **3 · Cámara real a ROS 2 y HMI** | La misma decisión del controlador aparece en ROS y en el HMI, con el servicio como entrada externa. | Dos intentos reales con `simulated: false` y `attempt_id`, uno autorizado y uno denegado. Añade un caso sin rostro. |
| **4 · CARLA** | Un consumidor externo representa el permiso como faros encendidos y los apaga al cesar el permiso. | Video de **OFF → READY → OFF** y un intento rechazado que conserva **OFF**. |

**Avance presentable en tres minutos.** Abre con una evidencia ya capturada del MVP 1. Explica que la máquina externa se suscribe a `/ads/auth_decision` y que el HMI usa esa decisión para mostrar el estado. Ejecuta un intento autorizado y uno sin rostro. Enseña el cambio a `false` al vencer el permiso. Si tienes CARLA listo, repite el autorizado con los faros a la vista. Puedes cerrar la revisión con el HMI aunque el simulador todavía esté pendiente.

> El avance es que la decisión del Face ID ya tiene una entrada y una salida definidas para integrarse. Desde ROS puedo pedir un intento y el HMI muestra si el conductor fue autorizado, si no se detectó un rostro o si hay una falla. El supervisor recibe la decisión con su identificador, causa y vigencia. En CARLA representamos ese permiso con los faros, con el vehículo detenido.

Marca cada prueba como ejecutada cuando tengas su evidencia. Consulta `ESTADO_DE_VERIFICACION.json` para distinguir lo observado en la versión anterior de la verificación de desarrollo de esta versión.
