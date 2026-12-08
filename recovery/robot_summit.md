The robot is a Summit XL: an omnidirectional base (mecanum wheels) with a UR5 arm and a Robotiq 2-finger
gripper. Cameras: `front` on the base, sees far (about 0.4-6 m) but poorly close to the floor; `arm` on the wrist,
sees close and low. In `look_forward` the arm is tucked in and the wrist camera looks at the floor from about
0.8 m ahead. Navigation is Nav2 on odometry (no map): a refused spin or drive is often a stale obstacle in its
costmap. Segmentation is SAM3 by text prompt; it can find an object and still miss its point cloud when the depth
image is empty there.
