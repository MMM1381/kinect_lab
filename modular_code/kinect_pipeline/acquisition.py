"""Exclusive, cancellable streaming from one selected Kinect at a time."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time
from .capture_backend import capture_executable, selected_backend
from .storage import import_capture, load_frame
from .sensors import SENSORS, camera_type


@contextmanager
def hardware_lock(root):
    path = Path(root)/'hardware.lock'
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a+b') as handle:
        handle.seek(0)
        if handle.read(1) == b'':
            handle.write(b'0'); handle.flush()
        handle.seek(0)
        try:
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
            else:
                import fcntl
                fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except OSError as error:
            raise ValueError('The Kinect is busy in another operation or application instance') from error
        try:
            yield
        finally:
            if os.name == 'nt':
                handle.seek(0); msvcrt.locking(handle.fileno(),msvcrt.LK_UNLCK,1)
            else:
                fcntl.flock(handle,fcntl.LOCK_UN)


class Progress:
    def __init__(self, log=None, cancelled=None):
        self.log = log or (lambda message: None)
        self.cancelled = cancelled or (lambda: False)

    def check(self):
        if self.cancelled():
            raise InterruptedError('Operation cancelled; completed artifacts are preserved')


class NativeAcquisition:
    synthetic = False

    def __init__(self, root, backend='auto'):
        self.root, self.backend = Path(root), selected_backend(backend)
        self.automatic = backend == 'auto'
        self._active_backend = self.backend

    def _devices(self):
        backends = [self.backend]
        if self.automatic:
            backends = []
            missing = []
            for backend in (self.backend, selected_backend(sensor='kinect_v2')):
                try:
                    capture_executable(backend)
                except ValueError as error:
                    missing.append(str(error))
                else:
                    backends.append(backend)
            if not backends:
                raise ValueError('No capture adapter is built. ' + ' '.join(missing))
        return [device for backend in backends for device in self._backend_devices(backend)]

    def _backend_devices(self, backend):
        try:
            result = subprocess.run([str(capture_executable(backend)),'--list'],check=True,
                                    capture_output=True,text=True,timeout=15)
        except subprocess.TimeoutExpired as error:
            raise ValueError('Sensor enumeration timed out; reconnect the powered Kinect and try again') from error
        except subprocess.CalledProcessError as error:
            detail=(error.stderr or error.stdout or '').strip()[-1200:]
            raise ValueError(detail or 'The capture backend could not enumerate sensors') from error
        devices = []
        for line in result.stdout.splitlines():
            match = re.match(r'^(\d+)\s+(.+)',line.strip())
            if match:
                value = match[2]
                serial = json.JSONDecoder().raw_decode(value)[0] if value.startswith('"') else value.split()[0]
                # Linux --list prints the bare camera serial, while capture.json
                # namespaces that serial. Use the saved identity for slot binding
                # and every comparison; Windows already lists its complete SDK ID.
                sensor_id = 'libfreenect:'+serial if backend=='libfreenect' else serial
                kind = 'kinect_v2' if backend in ('libfreenect2','windows-sdk2') else 'kinect_v1'
                devices.append(dict(index=int(match[1]),sensor_id=sensor_id,backend=backend,
                                    sensor_type=kind,label=SENSORS[kind]['label']))
        return devices

    def devices(self):
        with hardware_lock(self.root):
            return self._devices()

    def _select_device(self, devices, expected_sensor_id=None, context=None):
        if not devices:
            raise ValueError('No Kinect detected; connect its USB and power adapter, then rescan')
        if expected_sensor_id:
            selected = [d for d in devices if d['sensor_id']==expected_sensor_id]
            if len(selected)!=1:
                raise ValueError('The selected Kinect is not connected, or belongs to a different camera slot; rescan USB devices')
            return selected[0]
        candidates = devices
        if context:
            cameras = context['workspace']['cameras']
            kind = camera_type(cameras[context['camera_id']])
            candidates = [d for d in devices if d['sensor_type']==kind]
            if not candidates:
                raise ValueError('Connected sensor type differs from this camera slot; select its Kinect type in Camera settings')
            assigned = {c['sensor_id'] for c in cameras.values() if c['id']!=context['camera_id']}
            candidates = [d for d in candidates if d['sensor_id'] not in assigned]
            if not candidates:
                raise ValueError('These connected Kinects belong to other slots; assign an unused sensor in Camera settings')
        if len(candidates)!=1:
            raise ValueError('Multiple Kinects are connected. Choose a sensor by serial number for this camera slot before capturing')
        return candidates[0]

    def _run(self, arguments, progress):
        with tempfile.TemporaryFile(mode='w+t') as log:
            process = subprocess.Popen([str(capture_executable(self._active_backend)),*map(str,arguments)],
                                       stdout=log,stderr=subprocess.STDOUT)
            try:
                while process.poll() is None:
                    progress.check()
                    time.sleep(.1)
            except BaseException:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill(); process.wait()
                raise
            log.seek(0)
            output = log.read()
            progress.log(output[-8000:])
            if process.returncode:
                raise ValueError(output.strip()[-1500:] or f'Capture exited with code {process.returncode}')

    def capture(self, directory, pose_id, pairs, expected_sensor_id=None, context=None, progress=None):
        progress = progress or Progress()
        with hardware_lock(self.root):
            devices = self._devices()
            device = self._select_device(devices,expected_sensor_id,context)
            if context and camera_type(context['workspace']['cameras'][context['camera_id']]) != device['sensor_type']:
                raise ValueError('Connected sensor type differs from this camera slot; select its Kinect type in Camera settings')
            if expected_sensor_id and device['sensor_id'] != expected_sensor_id:
                raise ValueError('The connected Kinect belongs to a different camera slot')
            if context and any(c['id']!=context['camera_id'] and c['sensor_id']==device['sensor_id']
                               for c in context['workspace']['cameras'].values()):
                raise ValueError('This Kinect belongs to another slot; switch the USB connection')
            progress.check()
            progress.log('Connected sensor verified. Warming up streams and capturing a stationary burst…')
            self._active_backend = device['backend']
            self._run([directory,pairs,device['index'],'--sensor-id',device['sensor_id']],progress)
            progress.check()
            paths = import_capture(directory,pose_id)
            if len(paths) != pairs:
                raise ValueError(f'Captured {len(paths)} frame pairs; expected {pairs}')
            sensor_ids = {load_frame(p).metadata['sensor_id'] for p in paths}
            if sensor_ids != {device['sensor_id']}:
                raise ValueError(f'Captured sensor identity changed: expected {device["sensor_id"]!r}, '
                                 f'received {sorted(sensor_ids)!r}')
            return paths[pairs//2]

    def monitor(self, directory, pose_id, minutes, interval_seconds, expected_sensor_id, progress=None):
        progress = progress or Progress()
        with hardware_lock(self.root):
            devices = self._devices()
            device = self._select_device(devices,expected_sensor_id)
            self._active_backend = device['backend']
            self._run(['--monitor',directory,minutes,device['index'],interval_seconds,
                       '--sensor-id',device['sensor_id']],progress)
            return import_capture(directory,pose_id)
