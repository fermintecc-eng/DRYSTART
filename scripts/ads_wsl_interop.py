"""Bridge ROS 2 to ADS via Windows curl.exe, using WSL interop."""
import io
import shutil
import subprocess
import urllib.error
from http.client import parse_headers
from pathlib import Path

import rclpy
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor

from ads_ros.bridge import HttpBridge
from ads_ros.hmi_node import Hmi


def request_with_curl(executable, url, token, data, timeout):
    # Read the token header over stdin so it stays out of process arguments.
    if '\r' in token or '\n' in token:
        raise ValueError('El archivo de acceso contiene saltos de línea internos.')
    request_timeout = max(timeout, 0.8)
    command = [
        executable, '--disable', '--silent', '--show-error', '--noproxy', '*',
        '--max-time', str(request_timeout), '--include', '--header', '@-',
    ]
    headers = f'X-ADS-Token: {token}\n'
    if data is not None:
        headers += 'Content-Type: application/json\n'
        command += ['--data-binary', data.decode('utf-8')]
    command += [url]
    try:
        completed = subprocess.run(
            command, input=headers.encode('utf-8'), capture_output=True,
            timeout=request_timeout + 1.0,
        )
    except subprocess.TimeoutExpired as error:
        raise TimeoutError('Windows no respondió a tiempo.') from error
    if completed.returncode:
        raise OSError(f'curl.exe terminó con código {completed.returncode}.')

    head, separator, body = completed.stdout.partition(b'\r\n\r\n')
    status, _, fields = head.partition(b'\r\n')
    if not separator or not status.startswith(b'HTTP/'):
        raise ValueError('Respuesta HTTP inválida del controlador ADS.')
    _, code, reason = (status.decode('iso-8859-1') + ' ').split(' ', 2)
    response = io.BytesIO(body)
    response.headers = parse_headers(io.BytesIO(fields + b'\r\n\r\n'))
    if not 200 <= int(code) < 300:
        raise urllib.error.HTTPError(url, int(code), reason.strip(), response.headers, response)
    return response


class WindowsHttpBridge(HttpBridge):
    def __init__(self):
        executable = shutil.which('curl.exe')
        if executable is None:
            candidate = Path('/mnt/c/Windows/System32/curl.exe')
            if not candidate.is_file():
                raise RuntimeError('No encontré curl.exe de Windows desde WSL.')
            executable = str(candidate)
        self.curl_executable = executable
        super().__init__()

    def request(self, path, data=None, timeout=0.15):
        return request_with_curl(self.curl_executable, self.url + path, self.token, data, timeout)


def main():
    rclpy.init()
    executor = MultiThreadedExecutor(num_threads=2)
    bridge = hmi = None
    try:
        bridge = WindowsHttpBridge()
        hmi = Hmi()
        executor.add_node(bridge)
        executor.add_node(hmi)
        bridge.get_logger().info('Conexión al ADS de Windows mediante curl.exe.')
        executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        executor.shutdown()
        if hmi is not None:
            hmi.close()
            hmi.destroy_node()
        if bridge is not None:
            bridge.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
