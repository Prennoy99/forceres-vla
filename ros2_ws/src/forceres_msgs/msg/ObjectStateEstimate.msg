# Output of the fusion layer, in the robot base frame.
std_msgs/Header header
float64[3] position      # m
float64[3] velocity      # m/s
float64[6] variance      # of position and velocity
float64[6] wrench        # environment on gripper, N and Nm
bool contact
uint32 contact_steps
uint32 tracker_resets
