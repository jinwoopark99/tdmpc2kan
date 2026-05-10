docker run -itd \
    --name="tdmpc2_container" \
    --gpus all \
    --runtime=nvidia \
    --network=host \
    --privileged \
    --cap-add=SYS_PTRACE \
    --security-opt seccomp=unconfined \
    -e DISPLAY=$DISPLAY \
    -e NVIDIA_DRIVER_CAPABILITIES=all \
    --volume="/tmp/.X11-unix:/tmp/.X11-unix:rw" \
    -v /home/$(whoami):/workspace \
    -v /dev:/dev \
    jinwoo/tdmpc2:1.0.1 \
    bash
