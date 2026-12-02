# Empezar desde Windows y Visual Studio Code

Visual Studio Code es el editor. Ubuntu es Linux. ROS 2 corre dentro de Ubuntu y comunica programas mediante nodos y tópicos.

Este paquete inicia la migración de tu programa. No instala nada en tu laptop hasta que tú ejecutes los comandos allí. Los scripts de ROS se prepararon para **Ubuntu 22.04 + ROS 2 Humble**. Si el laboratorio usa otra distribución ROS, habrá que ajustar el entorno antes de integrar con su plataforma.

## 1. Instalar Ubuntu dentro de Windows

En Inicio busca **PowerShell**, botón derecho, **Ejecutar como administrador**:

```powershell
wsl --install -d Ubuntu-22.04
```

Reinicia si el instalador lo solicita. Después abre **Ubuntu 22.04** desde Inicio. Crea un nombre de usuario de Linux y una contraseña propia. Al escribir la contraseña no verás letras ni asteriscos. No tienes que compartirla con nadie.

En PowerShell comprueba:

```powershell
wsl --list --verbose
```

Debe aparecer Ubuntu-22.04 con VERSION 2. Si dice 1:

```powershell
wsl --set-version Ubuntu-22.04 2
```

Esto conserva Windows. No requiere particionar el disco. Si aparece un error, conserva su texto. Si menciona virtualización o 0x80370102, primero hay que revisar virtualización/WSL en ese equipo; no repetir instalaciones a ciegas.

## 2. Clonar el repositorio en Linux

En Windows, clona el repositorio para la cámara con `git clone https://github.com/fermintecc-eng/DRYSTART.git C:\DRYSTART` (Git para Windows incluye LFS). Dentro deben estar `drive_start.py`, `instalacion`, `windows` y `ros2_ws`.

Abre **Ubuntu 22.04**. Los siguientes comandos son de Linux, no de PowerShell:

```bash
sudo apt update && sudo apt install -y git git-lfs && git lfs install
git clone https://github.com/fermintecc-eng/DRYSTART.git ~/ads/DRYSTART
cd ~/ads/DRYSTART
bash instalacion/00_instalar_ros_humble.sh
```

Se clona solo la primera vez. Si ya existe `~/ads/DRYSTART`, entra en ella y usa `git pull`. El instalador pedirá tu contraseña Linux con `sudo`. Es normal. Instala ROS desde el repositorio oficial y guarda un log en `evidencia/01_instalacion_ros.txt`.

## 3. Compilar el código ROS preparado

En la misma terminal Ubuntu:

```bash
cd ~/ads/DRYSTART
bash instalacion/01_compilar.sh
```

La compilación debe terminar sin errores y mostrar los ejecutables `http_bridge`, `virtual_receiver` y `demo_publisher`. El paquete ROS ya incluye su validador de mensajes: no necesita importar OpenCV, Flask ni tu entorno de cámara para esta fase.

Si vienes de una compilación anterior y aparece `failed to create symbolic link` seguido de `Is a directory` dentro de `build/ads_interfaces`, abre una terminal nueva y usa la versión actualizada de `01_compilar.sh`. El script detecta esa carpeta generada y respalda `build` e `install` en `evidencia/compilacion_anterior.*` antes de recompilar. La verificación de la interfaz guarda los campos de `AuthDecision` en `evidencia/03_interfaz.txt`.

## 4. Primera demostración ROS, sin cámara

Terminal Ubuntu 1:

```bash
cd ~/ads/DRYSTART
bash instalacion/02_demo_sin_camara.sh
```

Terminal Ubuntu 2:

```bash
cd ~/ads/DRYSTART
source /opt/ros/humble/setup.bash
source ros2_ws/install/setup.bash
ros2 topic echo /ads/auth_decision
```

Verás mensajes con `simulated: true`. La secuencia incluye autorización sintética, usuario externo, expiración y repetición. No es una prueba biométrica. Para ver la salida de banco, en otra terminal con los mismos `source`:

```bash
ros2 topic echo /ads/receiver_log
```

Cada autorización nueva puede consumirse una vez. Los rechazos, mensajes vencidos y repeticiones no producen otra aceptación. El nodo receptor normal bloquea la simulación por defecto; el launch de demo la habilita explícitamente.

## 5. Conectar tu programa con cámara a ROS

Esta fase inicial deja la cámara en Windows y ROS en WSL. Así puedes demostrar intercambio real de decisiones antes de resolver el driver de L515 en Linux. **No equivale todavía a ejecutar toda la percepción en Linux.**

### Preparar red local (Windows 11 22H2 o posterior)

Actualiza WSL en PowerShell:

```powershell
wsl --update
```

Desde **C:\DRYSTART**, ejecuta:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\windows\Configurar-Red-WSL.ps1
```

El permiso de ejecución se limita a ese proceso. El script respalda y edita únicamente `networkingMode` de WSL. Guarda tus terminales y luego ejecuta:

```powershell
wsl --shutdown
```

Vuelve a abrir Ubuntu. Si tienes Windows 10 o una compilación anterior, puedes completar la demo ROS de los pasos 1–4; para conectar el servidor Windows hace falta configurar la ruta NAT por separado. Este paquete no abre puertos ni desactiva el firewall para resolverlo.

### Iniciar la copia adaptada del programa (Windows)

Mantén tu `drive_start12.py` y su entorno original. No cambies el SDK de una cámara que ya funciona. Usa el mismo intérprete que seleccionas en VS Code. Si tienes registros anteriores:

```powershell
cd C:\DRYSTART
powershell -NoProfile -ExecutionPolicy Bypass -File .\windows\Importar-Registros.ps1 -CarpetaAnterior "C:\RUTA\DE\TU\PROGRAMA"
```

Sustituye la ruta por la carpeta real que contiene `registrados`. La copia no sobrescribe bancos existentes ni mezcla CSV antiguos con nuevos.

Después, con tu entorno Python habitual activado:

```powershell
python drive_start.py
```

Si no encuentra dependencias, selecciona en VS Code el intérprete que corre tu programa anterior. Si realmente partes sin Python instalado, puedes crear un entorno de prueba con las dependencias de `requirements.txt`; eso no instala automáticamente el SDK L515. La L515 debe seguir usando su entorno/SDK comprobado.

El programa crea `runtime\bridge_token.txt`. **No copies el contenido del token en diapositivas ni mensajes.** ROS leerá el archivo directamente.

### Recibir decisiones reales (Ubuntu)

Primero detén la demo con Ctrl+C. Luego:

```bash
cd ~/ads/DRYSTART
bash instalacion/03_conectar_programa.sh /mnt/c/DRYSTART/runtime/bridge_token.txt
```

Realiza el ingreso normal en la interfaz, no solo una prueba manual del panel. En otro Ubuntu:

```bash
cd ~/ads/DRYSTART
source /opt/ros/humble/setup.bash
source ros2_ws/install/setup.bash
ros2 topic echo /ads/auth_decision
```

La evidencia nueva será `simulated: false`, el mismo `attempt_id` y la decisión recibida. `start_observation_valid` exige la sesión normal con profundidad y vigencia. El modo webcam RGB no habilita esa observación: su utilidad es probar la interfaz sin acreditar anti-spoofing.

## 6. Cómo evidenciarlo en la presentación

| Hito | Captura o log real | Qué demuestra |
|---|---|---|
| Ubuntu instalado | `wsl --list --verbose` y terminal Ubuntu | Linux está disponible en tu laptop |
| ROS instalado | versión y `rclpy` importado | Entorno ROS presente |
| Programa compilado | `02_compilacion.txt` | Paquetes del proyecto construidos |
| Demo de nodos | tópico con `simulated: true` | Comunicación y receptor sin cámara |
| Conexión a tu programa | pantalla de ADS y tópico con `simulated: false` | Decisiones reales llegan desde Windows a ROS |
| Percepción en Linux | cámara y programa realmente ejecutados allí | Migración completa de captura, todavía pendiente |

Con el sistema en marcha puedes ejecutar en otra terminal:

```bash
cd ~/ads/DRYSTART
bash instalacion/04_grabar_evidencia.sh
```

Conserva los logs y un video corto donde se vea la interfaz y el receptor. En la presentación hay espacio para sustituir el estado pendiente con estas evidencias. Un script preparado no acredita su ejecución en tu laptop.

## 7. La L515 dentro de Linux, después

La versión antigua SDK 2.50 documenta soporte L515 y Ubuntu hasta 20.04, con Python hasta 3.9. Humble usa Ubuntu 22.04 y Python del sistema 3.10. Por eso no se instala indiscriminadamente el driver RealSense más nuevo ni se mezcla su entorno con ROS.

Primero verifica el intercambio del paso 5. Después se revisan versión de SDK, firmware, USB y captura en Linux. Pasar USB a WSL requiere `usbipd-win` y, mientras está conectado a WSL, Windows deja de usar ese dispositivo. La pieza de soporte no es un requisito de estos pasos.

## Fuentes oficiales

- Microsoft WSL: https://learn.microsoft.com/en-us/windows/wsl/install
- Red mirrored: https://learn.microsoft.com/en-us/windows/wsl/networking
- USB en WSL: https://learn.microsoft.com/en-us/windows/wsl/connect-usb
- ROS Humble/Ubuntu 22.04: https://www.openrobotics.org/blog/2022/5/24/ros-2-humble-hawksbill-release
- Repositorio oficial de instalación: https://github.com/ros-infrastructure/ros-apt-source
- SDK L515 2.50: https://github.com/realsenseai/librealsense/releases/tag/v2.50.0
