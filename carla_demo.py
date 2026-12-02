"""Show a short ADS start permission as light on a stationary CARLA vehicle."""
import argparse
import json
import time
import urllib.request


STATUS_URL = 'http://127.0.0.1:8080/estado'


def read_ads():
    try:
        with urllib.request.urlopen(STATUS_URL, timeout=0.3) as reply:
            status = json.load(reply)
        valid_until = status.get('valid_until_unix')
        enabled = (status.get('status') == 'AUTHORIZED' and status.get('auth_ok') is True
                   and type(valid_until) in (int, float)
                   and 0 < valid_until - time.time() <= 2.6)
        return enabled, status.get('status', 'UNAVAILABLE')
    except (OSError, ValueError, AttributeError):
        return False, 'UNAVAILABLE'


def spawn_vehicle(world, blueprint_id):
    candidates = world.get_blueprint_library().filter(blueprint_id)
    if not candidates:
        raise RuntimeError(f'El servidor no contiene {blueprint_id}.')
    blueprint = candidates[0]
    blueprint.set_attribute('role_name', 'ads_demo')
    for point in world.get_map().get_spawn_points():
        actor = world.try_spawn_actor(blueprint, point)
        if actor is not None:
            return actor
    raise RuntimeError('No encontré un punto de aparición libre en el mapa.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host', default='127.0.0.1', help='Host del servidor CARLA')
    parser.add_argument('--port', default=2000, type=int)
    parser.add_argument('--vehicle', default='vehicle.audi.etron')
    parser.add_argument('--keep-spectator', action='store_true', help='Conservar la vista actual')
    args = parser.parse_args()
    try:
        import carla
    except ImportError:
        parser.exit(2, 'Instala la API de CARLA que coincida con tu servidor y tu versión de Python.\n')

    vehicle = None
    previous_view = None
    try:
        client = carla.Client(args.host, args.port)
        client.set_timeout(5.0)
        if client.get_client_version() != client.get_server_version():
            raise RuntimeError('La versión de la API Python de CARLA debe coincidir con el servidor.')
        world = client.get_world()
        vehicle = spawn_vehicle(world, args.vehicle)
        vehicle.apply_control(carla.VehicleControl(throttle=0.0, brake=1.0, hand_brake=True))
        if not args.keep_spectator:
            spectator = world.get_spectator()
            previous_view = spectator.get_transform()
            view = vehicle.get_transform()
            observer = view.location + view.get_forward_vector() * 7 + view.get_right_vector() * 2.2
            observer.z += 2.1
            spectator.set_transform(carla.Transform(
                observer, carla.Rotation(pitch=-14, yaw=view.rotation.yaw - 163)
            ))
        on = carla.VehicleLightState(
            int(carla.VehicleLightState.Position) | int(carla.VehicleLightState.LowBeam)
        )
        off = carla.VehicleLightState.NONE
        previous = None
        lights_on = None
        print('CARLA listo. Solicita una verificación en ROS 2. Ctrl+C para salir.', flush=True)
        while True:
            enabled, status = read_ads()
            if enabled != lights_on:
                vehicle.set_light_state(on if enabled else off)
                lights_on = enabled
            if (enabled, status) != previous:
                print(f'{"READY" if enabled else "OFF"} | {status}', flush=True)
                previous = enabled, status
            time.sleep(0.1)
    except KeyboardInterrupt:
        pass
    except (RuntimeError, OSError) as error:
        parser.exit(1, f'CARLA: {error}\n')
    finally:
        if vehicle is not None:
            try:
                vehicle.destroy()
            except RuntimeError as error:
                print(f'CARLA: no se pudo retirar el actor de la demo: {error}')
        if previous_view is not None:
            try:
                spectator.set_transform(previous_view)
            except RuntimeError as error:
                print(f'CARLA: no se pudo restaurar la vista: {error}')


if __name__ == '__main__':
    main()
