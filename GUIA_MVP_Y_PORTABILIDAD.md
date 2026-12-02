# Automated Dry Start
## MVP y traslado a otro equipo con ROS 2

**Punto de partida.** Ya ejecutaste el MVP 2 en Ubuntu/WSL. Tu primera corrida registró siete comprobaciones en `true` y una autorización simulada aceptada. Después confirmaste que la recompilación corregida funcionó. Usa esta guía para repetir la demo con esta copia y avanzar al MVP 3.

## 1. Preparar la copia nueva

1. En Windows, clona el repositorio con `git clone https://github.com/fermintecc-eng/DRYSTART.git C:\DRYSTART` (Git para Windows incluye LFS, donde vienen los modelos). Al abrir la carpeta deben verse `drive_start.py`, `instalacion` y `ros2_ws`.
2. Usa tu Ubuntu 22.04 de WSL. En una terminal nueva, clona también en una carpeta de trabajo Linux. Si ya existe `~/ads/DRYSTART`, entra en ella y actualízala con `git pull`.

```bash
sudo apt install -y git git-lfs && git lfs install
git clone https://github.com/fermintecc-eng/DRYSTART.git ~/ads/DRYSTART
cd ~/ads/DRYSTART
```

La aplicación y la cámara se ejecutan en Windows. La compilación, el puente y el receptor se ejecutan en Ubuntu. En tu laptop, Humble ya está instalado. Para empezar en otra máquina con Windows, abre [la guía de instalación desde cero](instalacion/LEEME_PRIMERO.md).

## 2. MVP 1 · Autorización local con la RealSense L515

1. Conecta la L515 por USB 3. Cierra RealSense Viewer y cualquier otra instancia de ADS que esté usando la cámara o el puerto 8000.
2. Abre `C:\DRYSTART` en VS Code y selecciona el intérprete de Python con el que ya funciona tu L515. En la terminal integrada de Windows, comprueba las dependencias y arranca.

```powershell
Set-Location C:\DRYSTART
python -c "import sys, cv2, pyrealsense2; print(sys.executable)"
python .\drive_start.py
```

3. Abre `http://127.0.0.1:8000`, elige **RealSense L515** y espera a que el análisis esté listo. Registra un participante autorizado si hace falta. Si vas a reutilizar sus registros, el apartado 5 de [la guía de instalación](instalacion/LEEME_PRIMERO.md) explica cómo copiar la carpeta que contiene `registrados` antes de ejecutar el programa.
4. Pulsa **Iniciar** con una persona registrada y comprueba la autorización. Vuelve a la pantalla de ingreso y repite con una persona sin registro que participe en la prueba. Comprueba que el acceso quede denegado.
5. Guarda la evidencia de ambos resultados y, cuando corresponda, descarga el CSV del panel de pruebas. Los registros y las plantillas faciales se tratan como datos privados.

**Criterio de cierre.** La L515 aparece como fuente, el análisis está listo y el programa distingue los dos casos en la interfaz. Los 411 intentos auditados ya son evidencia del piloto local. Estos dos casos sirven como comprobación de la copia con la que vas a integrar ROS.

## 3. MVP 2 · Demo simulada en ROS 2

En **Ubuntu**, desde la copia Linux, ejecuta:

```bash
cd ~/ads/DRYSTART
bash instalacion/01_compilar.sh
bash instalacion/05_verificar_demo.sh
```

**Criterio de cierre.** Compilan los dos paquetes y se imprimen los campos de `AuthDecision`. El verificador devuelve siete `true` y `accepted_events` es al menos 1. Conserva `evidencia/02_compilacion.txt`, `evidencia/03_interfaz.txt` y `evidencia/06_verificacion_demo.json`.

Si quieres presentar el flujo en vivo, ejecuta `bash instalacion/02_demo_sin_camara.sh` en una terminal y observa `ros2 topic echo /ads/auth_decision` en otra después de cargar ROS y el workspace. Detén la demo con **Ctrl+C** antes del MVP 3.

## 4. MVP 3 · Decisión de la L515 recibida en ROS 2

### A. Comprueba el acceso desde WSL

Inicia el programa del MVP 1 en Windows y, en Ubuntu, prueba si WSL alcanza esa aplicación.

```bash
curl -sS -o /dev/null -w '%{http_code}\n' --max-time 3 http://127.0.0.1:8000/
```

Un **200** indica que puedes continuar. Si da error de conexión, primero confirma que la página abre en Windows. En **Windows 11 22H2 o posterior**, puedes habilitar el modo de red reflejado de WSL con los siguientes comandos en PowerShell. Guarda tu trabajo abierto en WSL antes de apagarlo. [Documentación de Microsoft sobre la red de WSL](https://learn.microsoft.com/windows/wsl/networking)

```powershell
Set-Location C:\DRYSTART
wsl --update
powershell -NoProfile -ExecutionPolicy Bypass -File .\windows\Configurar-Red-WSL.ps1
wsl --shutdown
```

Reabre Ubuntu y repite la prueba de conexión. En Windows 10 o si el equipo tiene otra política de red, consulta con el laboratorio sobre la topología acordada. La API de ADS trabaja en loopback.

### B. Abre el puente

Mantén ADS abierto en Windows y la L515 seleccionada. En **Ubuntu, terminal 1**, arranca el puente y el receptor de banco.

```bash
cd ~/ads/DRYSTART
bash instalacion/03_conectar_programa.sh /mnt/c/DRYSTART/runtime/bridge_token.txt
```

El argumento es la **ruta** al archivo de acceso que crea el programa al iniciar. Si cambiaste la carpeta en Windows, ajusta esa ruta. Si reinicias ADS en Windows, reinicia también el puente para que lea el archivo nuevo.

### C. Observa la salida y haz los intentos

En **Ubuntu, terminal 2**, carga el entorno y observa las decisiones.

```bash
cd ~/ads/DRYSTART
source /opt/ros/humble/setup.bash
source ros2_ws/install/local_setup.bash
ros2 topic echo /ads/auth_decision
```

Mientras se imprimen mensajes, coloca a una persona registrada frente a la cámara y pulsa **Iniciar**. Vuelve a la pantalla de acceso y repite con una persona no registrada. Usa el ingreso normal de la interfaz. La sección **Pruebas** sirve para medir el algoritmo y el inicio de sesión genera la observación que espera el receptor.

| Comprobación | Qué debes ver |
|---|---|
| Fuente real | `simulated: false`, `camera_ready: true` y un `attempt_id` para el intento observado. |
| Autorización | La interfaz autoriza. En el tópico, `algorithm_authorized: true` y `start_observation_valid: true` durante la vigencia. El receptor registra `accepted: true` una vez para ese ID. |
| Rechazo | La interfaz rechaza. El mensaje del intento tiene `algorithm_authorized: false` y `start_observation_valid: false`. Su ID queda registrado con `accepted: false`. |
| Vigencia | Al caducar, `start_observation_valid` cambia a `false`. Una publicación repetida del mismo intento conserva el ID y la vigencia original. |
| Fuente caída | Si cierras ADS durante la prueba de banco, el puente reporta `source_unavailable` y el permiso queda inválido. |

Puedes mirar la auditoría en la terminal del puente o con `ros2 topic echo /ads/receiver_log` en otra terminal con el mismo entorno. Para guardar la salida de ROS, ejecuta `bash instalacion/04_grabar_evidencia.sh` desde Ubuntu con los nodos activos. Captura cada intento durante los 15 segundos de grabación. Si quieres conservar archivos de varias corridas, copia el directorio `evidencia` con un nombre distinto antes de repetir.

**Criterio de cierre.** El resultado de cada intento coincide con la interfaz, el mismo `attempt_id` aparece en el mensaje y en el registro del receptor y solo la autorización vigente se acepta una vez. Guarda la captura de la interfaz, `evidencia/mensajes.txt` y `evidencia/05_programa_a_ros.txt`. Repite los dos casos con poca luz si vas a demostrar esa condición y registra la iluminación, la distancia y las condiciones de cámara.

## 5. Interfaz para el equipo que se va a suscribir

| Tópico | Tipo | Función |
|---|---|---|
| **`/ads/auth_decision`** | `ads_interfaces/msg/AuthDecision` | Entrada propuesta para el sistema receptor. Lleva decisión, origen, ID, vigencia y motivo. |
| `/ads/receiver_log` | `std_msgs/msg/String` | Auditoría JSON del receptor de banco. |
| `/ads/virtual_start_event` | `std_msgs/msg/Bool` | Resultado del receptor virtual de banco. |
| `/ads/source_available` | `std_msgs/msg/Bool` | Disponibilidad de la fuente del puente. |
| `/ads/rgb/image/compressed` | `sensor_msgs/msg/CompressedImage` | Imagen RGB opcional, desactivada de inicio. |

El nodo del laboratorio se suscribe a **`/ads/auth_decision`** y compila la misma definición `ros2_ws/src/ads_interfaces/msg/AuthDecision.msg`. El QoS del publicador es **Reliable, Volatile, Keep Last 1**. El receptor verifica `camera_ready`, `simulated`, `algorithm_authorized`, `start_observation_valid` y `valid_until`. La pareja `source_instance` y `attempt_id` identifica un intento y permite consumirlo una sola vez. `stamp` y `valid_until` usan la hora de sistema, por lo que los equipos deben tener el reloj sincronizado. El supervisor real aplica las condiciones de operación del vehículo. Su entrada debe evaluarse primero en una prueba de banco. [Referencia de ROS 2 sobre tópicos](https://docs.ros.org/en/humble/Tutorials/Beginner-CLI-Tools/Understanding-ROS2-Topics/Understanding-ROS2-Topics.html)

## 6. Llevar el proyecto a otra arquitectura o distribución

**Arquitectura** es el procesador del equipo, por ejemplo `x86_64` en una PC o `aarch64` en una plataforma ARM. **Distribución** es la versión de ROS 2, por ejemplo Humble o Jazzy. El mensaje, los nodos y los scripts viajan como código fuente. El workspace se compila en el destino.

| Destino | Punto de partida |
|---|---|
| Ubuntu 22.04 amd64 o arm64 | ROS 2 Humble. Es la distribución de la prueba de la laptop. |
| Ubuntu 24.04 amd64 o arm64 | ROS 2 Jazzy. El script admite ese entorno instalado. La compilación y el comportamiento del paquete están pendientes de validarse en esa combinación. |
| Otra distribución, ROS 1 o contenedor | Confirma primero plataforma, instalación y dependencias. ROS 1 requiere un adaptador de interfaz. |

Las combinaciones oficiales de Ubuntu y arquitectura aparecen en [REP-2000](https://reps.openrobotics.org/rep-2000/).

1. Confirma con el laboratorio **sistema operativo, arquitectura, distribución de ROS 2, middleware, dominio ROS y nodo receptor**. En Linux puedes obtener arquitectura con `uname -m`. Elige la distribución del laboratorio.
2. Copia la carpeta fuente a un workspace nuevo por equipo o distribución. Un `git clone` entrega una copia limpia. Para una entrega de código, comparte `ros2_ws/src`, esta guía y la versión del paquete. Los modelos van en el repositorio (Git LFS); el SDK de la L515 pertenece al equipo de percepción. Los registros y el token local permanecen privados.
3. Abre una terminal con el Python del sistema. Si el destino tiene ROS instalado en una ruta distinta a Humble, configura `ADS_ROS_SETUP` con su `setup.bash`. Ejemplo para una instalación existente de Jazzy:

```bash
export ADS_ROS_SETUP=/opt/ros/jazzy/setup.bash
bash instalacion/01_compilar.sh
bash instalacion/05_verificar_demo.sh
```

Para Humble en la ruta estándar puedes correr ambos scripts directamente. Los scripts usan el Python del sistema `/usr/bin/python3`.

4. Prueba descubrimiento y suscripción en la red autorizada del laboratorio. Los nodos que deban comunicarse comparten el dominio ROS, una configuración de middleware compatible y QoS compatible. Desde el receptor, carga su entorno y consulta `ros2 topic info /ads/auth_decision --verbose` y `ros2 topic echo /ads/auth_decision`. Verifica que la configuración coincida en ambos extremos.
5. Repite la prueba con cámara real. Una opción es conservar la L515 y su SDK en la laptop y recibir el tópico en el otro equipo. Si quieres que la L515 capture directamente en el destino ARM o Linux, comprueba el SDK, Python, USB, profundidad y captura física en ese equipo por separado. Esa ruta requiere validación propia.

**Entregable técnico.** Incluye fuente, definición `AuthDecision.msg`, las versiones de OS/ROS/SDK, los criterios de las pruebas y sus registros. El siguiente hito es el MVP 3 en tu laptop. La portabilidad se acredita al repetir la demo y la suscripción en el equipo de destino.
