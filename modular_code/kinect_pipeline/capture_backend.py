"""Choose the native acquisition backend; processing has no driver dependency."""
from pathlib import Path
import platform
import subprocess
from .sensors import SENSORS, sensor_type

ROOT = Path(__file__).resolve().parents[1]
BACKENDS = ('auto', 'windows-sdk', 'libfreenect', 'libfreenect2', 'windows-sdk2')


def selected_backend(backend='auto', sensor='kinect_v1'):
    system = platform.system()
    automatic = SENSORS[sensor_type(sensor)]['backends']
    if backend not in BACKENDS:
        raise ValueError(f'Unknown capture backend: {backend}')
    chosen = automatic.get(system) if backend == 'auto' else backend
    supported = {spec['backends'].get(system) for spec in SENSORS.values()}
    if chosen is None or chosen not in supported:
        raise ValueError(f'Capture backend {backend} is unavailable on {system}; use Windows or Linux')
    return chosen


def capture_executable(backend='auto'):
    chosen = selected_backend(backend)
    executable = ROOT / 'build' / {
        'windows-sdk': 'capture.exe', 'libfreenect': 'capture',
        'libfreenect2': 'capture_v2', 'windows-sdk2': 'capture_v2.exe',
    }[chosen]
    if not executable.is_file():
        command = ('./modular_code/build.ps1 -Sensor v2' if chosen == 'windows-sdk2' else
                   './modular_code/build.ps1' if chosen == 'windows-sdk' else
                   'python scripts/build_linux.py --with-v2' if chosen == 'libfreenect2' else
                   'python scripts/build_linux.py')
        raise ValueError(f'Capture executable missing: {executable}. From the repository root run {command}')
    return executable


def run_capture(arguments, backend='auto'):
    chosen = selected_backend(backend)
    executable = capture_executable(chosen)
    print(f'Capture backend: {chosen}', flush=True)
    subprocess.run([str(executable), *(str(value) for value in arguments)], check=True)
