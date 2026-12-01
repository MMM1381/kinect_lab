"""Sensor capabilities at the acquisition boundary; processing uses Frame arrays."""

SENSORS = {
    "kinect_v1": {
        "label": "Kinect v1 · Xbox 360",
        "depth_size": [640, 480],
        "color_size": [640, 480],
        "robot_priority": 1,
        "backends": {"Linux": "libfreenect", "Windows": "windows-sdk"},
    },
    "kinect_v2": {
        "label": "Kinect v2 · Xbox One",
        "depth_size": [512, 424],
        "color_size": [1920, 1080],
        "robot_priority": 2,
        "backends": {"Linux": "libfreenect2", "Windows": "windows-sdk2"},
    },
}


def sensor_type(value):
    if value not in SENSORS:
        raise ValueError("Choose Kinect v1 (Xbox 360) or Kinect v2 (Xbox One)")
    return value


def type_from_identity(identity):
    return (
        "kinect_v2"
        if (identity or "").startswith(("libfreenect2:", "windows-sdk2:"))
        else "kinect_v1"
    )


def camera_type(camera):
    return camera.get("sensor_type") or type_from_identity(camera.get("sensor_id"))


def rgb_size(frame):
    return [frame.rgb.shape[1], frame.rgb.shape[0]]
