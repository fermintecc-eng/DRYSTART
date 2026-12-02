"""Translate an ADS decision into the same status for ROS, browser and CARLA."""
from dataclasses import dataclass


WATCHDOG_S = 0.7
STOPPED = {
    'no_decision', 'sesion_terminada', 'aplicacion_cerrada',
    'cambio_camara', 'cancelado', 'viaje_detenido',
}
ERRORS = {
    'falla_camara', 'camera_unavailable', 'error_proceso', 'sin_registros',
    'invalid_schema', 'invalid_time', 'invalid_ttl',
}
LABELS = {
    'IDLE': 'En espera',
    'CHECKING': 'Verificando rostro',
    'AUTHORIZED': 'Autorizado',
    'DENIED': 'No autorizado',
    'NO_FACE': 'No se detectó el rostro',
    'ERROR': 'Falla de cámara o del sistema',
    'EXPIRED': 'Autorización vencida',
    'UNAVAILABLE': 'Sin conexión con ADS',
    'RGB_DEMO': 'Modo RGB · permiso deshabilitado',
}


@dataclass(frozen=True)
class Status:
    code: str
    reason: str
    simulated: bool = False
    attempt_id: str = ''
    valid_until: float = 0.0

    @property
    def auth_ok(self):
        return self.code == 'AUTHORIZED'

    def as_json(self):
        return {
            'status': self.code,
            'label': LABELS[self.code],
            'reason': self.reason,
            'auth_ok': self.auth_ok,
            'simulated': self.simulated,
            'attempt_id': self.attempt_id,
            'valid_until_unix': self.valid_until,
        }


def seconds(stamp):
    return stamp.sec + stamp.nanosec * 1e-9


def get_status(message, age, now, *, allow_simulated):
    if message is None or age >= WATCHDOG_S:
        return Status('UNAVAILABLE', 'no_recent_message', allow_simulated)
    reason = message.reason
    valid_until = 0.0
    if message.simulated and not allow_simulated:
        code, reason = 'UNAVAILABLE', 'simulated_source_blocked'
    elif reason in ('source_unavailable', 'stale_source'):
        code = 'UNAVAILABLE'
    elif not message.camera_ready or reason in ERRORS:
        code = 'ERROR'
    elif reason in STOPPED:
        code = 'IDLE'
    elif reason == 'checking':
        code = 'CHECKING'
    elif reason in ('sin_rostro', 'fuera_de_zona', 'simulated_no_face'):
        code = 'NO_FACE'
    elif not message.algorithm_authorized:
        code = 'DENIED'
    elif message.rgb_demo:
        code = 'RGB_DEMO'
    else:
        issued = seconds(message.stamp)
        expires = seconds(message.valid_until)
        if not (message.source_instance and message.attempt_id and 0 < expires - issued <= 2.1
                and issued <= now + 0.5):
            code, reason = 'ERROR', 'invalid_decision'
        elif expires <= now:
            code, reason = 'EXPIRED', 'authorization_expired'
        elif message.start_observation_valid:
            code = 'AUTHORIZED'
            valid_until = expires
        else:
            code = 'IDLE'
    return Status(code, reason, message.simulated, message.attempt_id, valid_until)
