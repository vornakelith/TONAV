# syntax=docker/dockerfile:1.7
FROM ros:humble-ros-base-jammy
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
ENV DEBIAN_FRONTEND=noninteractive TZ=Asia/Shanghai
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates curl bzip2 git build-essential libusb-1.0-0 libgl1 libglib2.0-0 \
    python3-pip python3-opencv python3-numpy python3-scipy python3-requests python3-pil \
    python3-colcon-common-extensions ros-humble-rmw-cyclonedds-cpp \
    ros-humble-rosidl-generator-dds-idl ros-humble-sensor-msgs ros-humble-std-msgs \
    libyaml-cpp-dev iproute2 procps fonts-dejavu-core \
    && rm -rf /var/lib/apt/lists/*
RUN /usr/bin/python3 -m pip install --no-cache-dir casadi==3.6.7 pyrealsense2==2.55.1.6486
ARG MINIFORGE_VERSION=25.3.1-0
RUN curl -fL --retry 3 "https://github.com/conda-forge/miniforge/releases/download/${MINIFORGE_VERSION}/Miniforge3-${MINIFORGE_VERSION}-Linux-x86_64.sh" -o /tmp/miniforge.sh \
    && curl -fL --retry 3 "https://github.com/conda-forge/miniforge/releases/download/${MINIFORGE_VERSION}/Miniforge3-${MINIFORGE_VERSION}-Linux-x86_64.sh.sha256" -o /tmp/miniforge.sh.sha256 \
    && cd /tmp && expected="$(cut -d ' ' -f1 miniforge.sh.sha256)" \
    && echo "$expected  miniforge.sh" | sha256sum -c - \
    && bash miniforge.sh -b -p /opt/conda && rm miniforge.sh*
ENV PATH=/opt/conda/bin:$PATH CONDA_EXE=/opt/conda/bin/conda
RUN conda create -y -n internvla python=3.10 pip && conda clean -afy
RUN /opt/conda/envs/internvla/bin/python -m pip install --no-cache-dir \
    torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
COPY deploy/internnav-real/model-requirements.txt /opt/deploy/model-requirements.txt
RUN /opt/conda/envs/internvla/bin/python -m pip install --no-cache-dir -r /opt/deploy/model-requirements.txt
# Clone so both worker names required by the existing application are present.
RUN conda create -y -n sam2 --clone internvla && conda clean -afy
COPY third_party/sam2 /opt/sam2
RUN SAM2_BUILD_CUDA=0 /opt/conda/envs/sam2/bin/python -m pip install --no-cache-dir --no-build-isolation --no-deps /opt/sam2 \
    && /opt/conda/envs/internvla/bin/python -m pip check \
    && /opt/conda/envs/sam2/bin/python -m pip check
# Named build context contains message source only, never host build/install trees.
COPY --from=unitree . /opt/unitree_ws/src/
RUN source /opt/ros/humble/setup.bash && cd /opt/unitree_ws \
    && /usr/bin/colcon build --packages-select unitree_go unitree_api \
       --cmake-args -DCMAKE_BUILD_TYPE=Release -DPython3_EXECUTABLE=/usr/bin/python3 -DPYTHON_EXECUTABLE=/usr/bin/python3
COPY internnav /workspace/InternNav/internnav
COPY the_last_nav /workspace/InternNav/the_last_nav
COPY scripts/realworld /workspace/InternNav/scripts/realworld
COPY deploy/internnav-real /opt/deploy
RUN /opt/conda/envs/internvla/bin/python -m pip freeze > /opt/deploy/internvla-installed.txt \
    && /opt/conda/envs/sam2/bin/python -m pip freeze > /opt/deploy/sam2-installed.txt \
    && chmod +x /opt/deploy/*.sh
ENV PYTHONPATH=/workspace/InternNav PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    HF_HOME=/workspace/InternNav/checkpoints/huggingface HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 RMW_IMPLEMENTATION=rmw_cyclonedds_cpp \
    ROS_LOCALHOST_ONLY=0 ROS_LOG_DIR=/workspace/InternNav/output2/ros_logs \
    UNITREE_SETUP=/opt/deploy/unitree-setup.sh VISIBLE_GPU_IDS=0 \
    HOME=/tmp/internnav-home
WORKDIR /workspace/InternNav
ENTRYPOINT ["/bin/bash", "/opt/deploy/entrypoint.sh"]
CMD ["check"]
