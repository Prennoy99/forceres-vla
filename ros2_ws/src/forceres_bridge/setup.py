from setuptools import setup

package = "forceres_bridge"
setup(
    name=package,
    version="0.1.0",
    packages=[package],
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package}"]),
        (f"share/{package}", ["package.xml"]),
    ],
    install_requires=["setuptools"],
    extras_require={"test": ["pytest"]},  # tells colcon to use pytest
    entry_points={
        "console_scripts": [
            "replay = forceres_bridge.replay:main",
            "sim_bridge = forceres_bridge.sim_bridge:main",
        ]
    },
)
