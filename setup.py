from setuptools import setup, find_packages

# Basic setup.py for local editable installation (pip install -e .)
# This setup treats the module-level file `artist_data_pipeline.py` as a
# top-level module and will also include any packages if you later add a
# package directory.

setup(
    name="ca_takehome",
    version="0.1.0",
    description="Small package with utilities to build the artist data pipeline used in the take-home",
    long_description=open("README.md", encoding="utf-8").read() if __import__("os").path.exists("README.md") else "",
    long_description_content_type="text/markdown",
    author="",
    license="MIT",
    url="",
    packages=find_packages(exclude=("tests", "docs")),
    py_modules=["artist_data_pipeline"],
    include_package_data=True,
    install_requires=[
        "pandas>=1.0",
    ],
    python_requires=">=3.8",
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
    ],
)
