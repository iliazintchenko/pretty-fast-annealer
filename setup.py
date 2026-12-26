import subprocess
from pathlib import Path

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext


class BuildNative(build_ext):
    def get_ext_filename(self, fullname):
        return fullname.replace(".", "/") + ".so"  # ctypes loads a fixed name

    def build_extension(self, ext):
        subprocess.run(["make", "-B"], check=True)
        dest = self.get_ext_fullpath(ext.name)
        self.mkpath(str(Path(dest).parent))
        self.copy_file("uhps/native/libuhps.so", dest)


setup(ext_modules=[Extension("uhps.native.libuhps", [])], cmdclass={"build_ext": BuildNative})
