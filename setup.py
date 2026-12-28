from setuptools import setup
from pybind11.setup_helpers import Pybind11Extension

setup(ext_modules=[Pybind11Extension("audioprox._native", ["native/index.cpp"], cxx_std=17)])
