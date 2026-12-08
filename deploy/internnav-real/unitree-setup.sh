#!/usr/bin/env bash
source /opt/ros/humble/setup.bash
source /opt/unitree_ws/install/setup.bash
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export CYCLONEDDS_URI="<CycloneDDS><Domain><General><Interfaces><NetworkInterface name=\"${UNITREE_INTERFACE:-eno1}\" priority=\"default\" multicast=\"default\" /></Interfaces></General></Domain></CycloneDDS>"
