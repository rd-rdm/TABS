FROM ubuntu:22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV TZ=Asia/Shanghai

# Use Tsinghua mirror for faster downloads in China (arm64/aarch64)
RUN sed -i 's|http://ports.ubuntu.com|http://mirrors.tuna.tsinghua.edu.cn|g' /etc/apt/sources.list

RUN apt-get update && apt-get install -y \
    python3.10 python3.10-venv python3.10-dev python3-pip \
    curl wget git build-essential cmake \
    libopenblas-dev liblapack-dev \
    && rm -rf /var/lib/apt/lists/* \
    && update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.10 1 \
    && update-alternatives --install /usr/bin/python python /usr/bin/python3.10 1

# Install uv
RUN curl -LsSf https://astral.sh/uv/install.sh | sh
ENV PATH="/root/.local/bin:$PATH"

# CANN env setup (paths set at runtime via host mount)
ENV ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest
ENV LD_LIBRARY_PATH=$ASCEND_HOME_PATH/lib64:$ASCEND_HOME_PATH/lib64/plugin/opskernel:$ASCEND_HOME_PATH/lib64/plugin/nnengine:/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64/driver:$LD_LIBRARY_PATH
ENV PYTHONPATH=$ASCEND_HOME_PATH/python/site-packages:$PYTHONPATH
ENV PATH=$ASCEND_HOME_PATH/bin:$ASCEND_HOME_PATH/compiler/ccec_compiler/bin:$PATH
ENV ASCEND_AICPU_PATH=$ASCEND_HOME_PATH
ENV ASCEND_OPP_PATH=$ASCEND_HOME_PATH/opp
ENV TOOLCHAIN_HOME=$ASCEND_HOME_PATH/toolkit

WORKDIR /workspace
CMD ["bash"]
