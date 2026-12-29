# ROS 2 Jazzy with ONNX Runtime. The workspace is mounted, not copied: see scripts/ros.sh.
FROM docker.io/library/ros:jazzy-ros-base

ARG ORT_VERSION=1.32.0
ADD https://github.com/microsoft/onnxruntime/releases/download/v${ORT_VERSION}/onnxruntime-linux-x64-${ORT_VERSION}.tgz /tmp/ort.tgz
RUN mkdir /opt/onnxruntime \
    && tar -xzf /tmp/ort.tgz -C /opt/onnxruntime --strip-components=1 \
    && rm /tmp/ort.tgz \
    && echo /opt/onnxruntime/lib > /etc/ld.so.conf.d/onnxruntime.conf && ldconfig

ENV ROS_LOG_DIR=/tmp/ros_log ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
WORKDIR /repo/ros2_ws
