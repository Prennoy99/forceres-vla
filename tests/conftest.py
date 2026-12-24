import os

# MuJoCo picks its renderer when it is first imported, so choose headless rendering before that.
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", os.environ["MUJOCO_GL"])
