# setup.py
from setuptools import setup, find_packages

setup(
    name="mypackage",               # 这就是你安装后可以用的包名
    version="0.1",
    packages=find_packages(),
)