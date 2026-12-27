# The correction for one control step.
std_msgs/Header header   # stamp: copied from the VlaAction it answers
uint32 episode_step
float32[6] correction    # -1 to 1, before scaling
float64 compute_us       # time for fusion and policy together
float64 inference_us     # share of the policy network
