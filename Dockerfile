# ============================================================
#  OpenROAD + GPL ML/dual-grid modifications
#  Base: openroad/ubuntu22.04-dev:latest
#  OpenROAD commit: db86188661 (v2.0-26125)
#
#  Build image:
#    docker build -t openedit:v4 .
#
#  Run (mount your GPL source dir from host):
#    docker run -it \
#      -e DISPLAY=$DISPLAY \
#      -v /tmp/.X11-unix:/tmp/.X11-unix \
#      -v /path/to/gplsrc/src:/OpenROAD-dev/OpenROAD/src/gpl/src \
#      -v /path/to/gplsrc/include:/OpenROAD-dev/OpenROAD/src/gpl/include \
#      openedit:v4
#
#  Then inside the container build with:
#    cd /OpenROAD-dev/OpenROAD/build && make -j$(nproc)
# ============================================================

FROM openroad/ubuntu22.04-dev:latest

# ── 1. Clone OpenROAD at the known-good commit ───────────────
RUN git clone --recursive \
      https://github.com/The-OpenROAD-Project/OpenROAD.git \
      /OpenROAD-dev/OpenROAD && \
    cd /OpenROAD-dev/OpenROAD && \
    git checkout db86188661 && \
    git submodule update --init --recursive

# ── 2. Fix boost_system cmake missing component ──────────────
RUN mkdir -p /usr/local/lib/cmake/boost_system-1.89.0 && \
    printf '%s\n' \
      'if(NOT TARGET Boost::system)' \
      '  add_library(Boost::system INTERFACE IMPORTED)' \
      '  set_target_properties(Boost::system PROPERTIES' \
      '    INTERFACE_INCLUDE_DIRECTORIES "/usr/local/include")' \
      'endif()' \
      > /usr/local/lib/cmake/boost_system-1.89.0/boost_system-config.cmake && \
    printf '%s\n' \
      'set(PACKAGE_VERSION "1.89.0")' \
      'if(PACKAGE_VERSION VERSION_LESS PACKAGE_FIND_VERSION)' \
      '  set(PACKAGE_VERSION_COMPATIBLE FALSE)' \
      'else()' \
      '  set(PACKAGE_VERSION_COMPATIBLE TRUE)' \
      '  if(PACKAGE_FIND_VERSION STREQUAL PACKAGE_VERSION)' \
      '    set(PACKAGE_VERSION_EXACT TRUE)' \
      '  endif()' \
      'endif()' \
      > /usr/local/lib/cmake/boost_system-1.89.0/boost_system-config-version.cmake

# ── 3. Install Python + PyTorch (CPU) for ML inference ───────
#RUN apt-get update && \
    apt-get install -y python3-pip && \
    rm -rf /var/lib/apt/lists/* && \
    pip3 install --no-cache-dir torch torchvision torchaudio \
      --index-url https://download.pytorch.org/whl/cpu

# ── 4. Run cmake only (no make) so cache is ready ────────────
#    After mounting your source files, just run: make -j$(nproc)
RUN mkdir -p /OpenROAD-dev/OpenROAD/build && \
    cd /OpenROAD-dev/OpenROAD/build && \
    cmake .. \
      -DGUI_SUPPORT=ON \
      -DCMAKE_PREFIX_PATH="/usr/local;/opt/or-tools" \
      -DBoost_NO_BOOST_CMAKE=ON \
      -DBUILD_TESTING=OFF \
      -Dabsl_DIR=/opt/or-tools/lib/cmake/absl \
      -DBoost_DIR=/usr/local/lib/cmake/Boost-1.89.0 \
      -DBOOST_ROOT=/usr/local

WORKDIR /OpenROAD-dev/OpenROAD