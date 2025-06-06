from pybind11.setup_helpers import Pybind11Extension, build_ext
import pybind11
from setuptools import setup
import glob

# C++ source files from omp directory
cpp_files = glob.glob("omp/*.cpp")
# Add the binding file
cpp_files.append("python/ompeval_bindings.cpp")

ext_modules = [
    Pybind11Extension(
        "ompeval.ompeval_py",
        cpp_files,
        include_dirs=[
            ".",
            "omp",
            "libdivide",
            pybind11.get_include()
        ],
        language='c++',
        cxx_std=14,
        define_macros=[
            ('VERSION_INFO', '"dev"')
        ],
    ),
]

setup(
    name="ompeval",
    version="0.1.0",
    ext_modules=ext_modules,
    cmdclass={"build_ext": build_ext},
    zip_safe=False,
) 