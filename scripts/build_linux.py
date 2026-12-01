"""Build pinned Kinect v1/v2 drivers and Linux capture adapters inside Conda."""

import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
VERSION = "0.6.4"
ARCHIVE_SHA256 = "6169600f999729a7f99dd71a9825ed6e7aec8b8aac4f532ecf2911f76133c125"
URL = f"https://codeload.github.com/OpenKinect/libfreenect/tar.gz/refs/tags/v{VERSION}"


def run(*arguments):
    print("+", " ".join(map(str, arguments)), flush=True)
    subprocess.run(list(map(str, arguments)), check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--system-freenect",
        action="store_true",
        help="Use an already installed libfreenect instead of building it",
    )
    parser.add_argument(
        "--with-v2",
        action="store_true",
        help="Also build pinned libfreenect2 and Kinect v2 capture (CPU, USB 3)",
    )
    args = parser.parse_args()
    if sys.platform != "linux":
        parser.error("Use modular_code/build.ps1 on Windows")
    prefix = Path(sys.prefix)
    if not (prefix / "conda-meta").is_dir():
        parser.error("Activate the pointcloudgen Conda environment first")
    for tool in ("cmake", "ninja", "pkg-config"):
        if not shutil.which(tool):
            parser.error(f"Missing {tool}; create the environment from environment-linux.yml")
    # Newer conda-forge compiler metapackages provide native gcc/g++ without
    # activation variables; older ones set CC/CXX. Support both layouts.
    for variable, program in (("CC", "gcc"), ("CXX", "g++")):
        if not os.environ.get(variable):
            compiler = prefix / "bin" / program
            if not compiler.is_file():
                parser.error(f"Missing Conda {program}; install cxx-compiler in pointcloudgen")
            os.environ[variable] = str(compiler)
    build = ROOT / "modular_code/build"
    build.mkdir(parents=True, exist_ok=True)
    if not args.system_freenect:
        dependencies = build / "dependencies"
        dependencies.mkdir(exist_ok=True)
        archive = dependencies / f"libfreenect-{VERSION}.tar.gz"
        if not archive.exists():
            print(f"Downloading libfreenect {VERSION}...", flush=True)
            with urlopen(URL, timeout=60) as response:
                data = response.read()
            if hashlib.sha256(data).hexdigest() != ARCHIVE_SHA256:
                raise ValueError("libfreenect archive checksum mismatch")
            archive.write_bytes(data)
        if hashlib.sha256(archive.read_bytes()).hexdigest() != ARCHIVE_SHA256:
            raise ValueError(f"libfreenect archive checksum mismatch: {archive}")
        source = dependencies / f"libfreenect-{VERSION}"
        if not source.exists():
            with tarfile.open(archive) as package:
                # data filtering rejects links escaping the extraction directory.
                package.extractall(dependencies, filter="data")
        native_build = dependencies / "libfreenect-build"
        run(
            "cmake",
            "-S",
            source,
            "-B",
            native_build,
            "-G",
            "Ninja",
            "-DCMAKE_BUILD_TYPE=Release",
            "-DCMAKE_POLICY_VERSION_MINIMUM=3.5",
            f"-DCMAKE_INSTALL_PREFIX={prefix}",
            f"-DCMAKE_PREFIX_PATH={prefix}",
            f'-DCMAKE_INSTALL_RPATH={prefix / "lib"}',
            "-DBUILD_EXAMPLES=OFF",
            "-DBUILD_FAKENECT=OFF",
            "-DBUILD_C_SYNC=OFF",
            "-DBUILD_CPP=OFF",
            "-DBUILD_PYTHON=OFF",
            "-DBUILD_REDIST_PACKAGE=ON",
        )
        run("cmake", "--build", native_build, "--parallel", "2")
        run("cmake", "--install", native_build)
    if args.with_v2:
        dependencies = build / "dependencies"
        dependencies.mkdir(exist_ok=True)
        archive = dependencies / "libfreenect2-0.2.1.tar.gz"
        if not archive.exists():
            with urlopen(
                "https://codeload.github.com/OpenKinect/libfreenect2/tar.gz/refs/tags/v0.2.1",
                timeout=60,
            ) as response:
                archive.write_bytes(response.read())
        if (
            hashlib.sha256(archive.read_bytes()).hexdigest()
            != "c09e52c97b0e90335f4762ed5363293ad0fc1ea0064e578b879e7d15cc3559df"
        ):
            raise ValueError("libfreenect2 archive checksum mismatch")
        source = dependencies / "libfreenect2-0.2.1"
        if not source.exists():
            with tarfile.open(archive) as package:
                package.extractall(dependencies, filter="data")
        native_build = dependencies / "libfreenect2-build"
        run(
            "cmake",
            "-S",
            source,
            "-B",
            native_build,
            "-G",
            "Ninja",
            "-DCMAKE_BUILD_TYPE=Release",
            "-DCMAKE_POLICY_VERSION_MINIMUM=3.5",
            f"-DCMAKE_INSTALL_PREFIX={prefix}",
            f"-DCMAKE_PREFIX_PATH={prefix}",
            f'-DCMAKE_INSTALL_RPATH={prefix / "lib"}',
            "-DENABLE_CXX11=ON",
            "-DBUILD_EXAMPLES=OFF",
            "-DBUILD_OPENNI2_DRIVER=OFF",
            "-DENABLE_OPENGL=OFF",
            "-DENABLE_OPENCL=OFF",
            "-DENABLE_CUDA=OFF",
            "-DENABLE_VAAPI=OFF",
            "-DENABLE_TEGRAJPEG=OFF",
        )
        run("cmake", "--build", native_build, "--parallel", "2")
        run("cmake", "--install", native_build)
    # Conda's prefix contains the driver libraries after the install above.
    run(
        "cmake",
        "-S",
        ROOT / "modular_code/native",
        "-B",
        build,
        "-G",
        "Ninja",
        "-DCMAKE_BUILD_TYPE=Release",
        f"-DCMAKE_PREFIX_PATH={prefix}",
        f'-DENABLE_KINECT_V2={"ON" if args.with_v2 else "OFF"}',
        f'-DCMAKE_BUILD_RPATH={prefix / "lib"}',
        "-DBUILD_TESTING=ON",
    )
    run("cmake", "--build", build, "--parallel", "2")
    run("ctest", "--test-dir", build, "--output-on-failure")
    run(build / "capture", "--version")
    if args.with_v2:
        run(build / "capture_v2", "--version")
    print("Linux capture is ready. Run: python -m kinect_pipeline sensors (from modular_code/)")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        raise SystemExit(f"ERROR: {error}")
