# Verificación de desarrollo · ADS 0.15

`pruebas_python.txt` contiene la ejecución con Python 3.10. Incluye pruebas de la sesión, la API, el protocolo ROS y el estado del HMI. La cámara se sustituye en las pruebas de la API.

Se comprobó la página del HMI en Chromium con mensajes de prueba. El HMI y el cliente CARLA leyeron el mismo permiso por HTTP. Se importó la API de CARLA 0.9.15 y se comprobó el uso de sus vectores y banderas de luces. Estos resultados corresponden a una prueba local con entradas controladas. La ejecución con servidor CARLA y la cámara L515 quedan por realizar.

`ros_humble.txt` recoge una compilación y dos recorridos de integración. Los dos paquetes se compilaron con `colcon --symlink-install` en Humble vía RoboStack. Se usó Fast DDS con memoria compartida local para la prueba. En modo demo se verificaron todos los estados indicados. Para probar el puente se arrancó el controlador por HTTP con una cámara sustituida y un resultado facial controlado. En esa prueba, `simulated=false` identifica que el mensaje llegó por el puente del controlador.
