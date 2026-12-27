# One result of the object camera. Sent every control step; `valid` is false if none arrived.
std_msgs/Header header   # stamp: when the image was taken
bool valid
float64 u                # pixels
float64 v                # pixels
float64 depth            # m
