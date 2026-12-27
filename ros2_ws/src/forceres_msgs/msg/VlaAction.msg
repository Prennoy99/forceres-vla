# The base policy's action for one control step.
std_msgs/Header header   # stamp: start of the control step
float32[7] action        # -1 to 1, last entry is the gripper
uint32 episode_step      # 0 starts a new episode
uint32 chunk_phase       # position in the VLA's current plan
