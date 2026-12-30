# syntax=docker/dockerfile:1
#
# medmcp-neuro-core — neuro-imaging tool stack as a fixed-environment MCP stdio server.
# GPU (all torch): HD-BET (skull_strip) + antspyx (registration) + FastSurfer
# (segment_brain) + ECLARE / SMORE (super_resolve). Launched by the core via
# `docker run -i --device nvidia.com/gpu=all`.
#
# segment_brain uses FastSurfer's seg-only pipeline (FastSurferVINN) — no FreeSurfer
# license required, torch-based, so it rides the same cu128 build and is arm64-capable.
#
# FreeSurfer 8.2.0 (run_recon_all, and FastSurfer's surface pipeline behind
# segment_brain(surfaces=True)) is built in the stages below and copied into the
# image as /opt/freesurfer. Those stages depend only on their own inputs -- the
# pinned versions and checksums here and the scripts in docker/ -- never on the
# Python environment or the source, so a build reuses them from the cache (CI keeps
# them in a registry cache of their own, see .github/workflows/images.yml) until
# FreeSurfer or its build recipe changes. Multi-arch:
#
#   linux/amd64  the official FreeSurfer 8.2.0 Ubuntu 24 package (sha256-pinned),
#                with talairach_avi added (the package lacks it, see
#                docker/talairach-avi.sh) and pruned to what recon-all needs.
#   linux/arm64  the same package with every program replaced by an aarch64 build
#                from the FreeSurfer v8.2.0 source (there is no official Linux arm64
#                build): ITK 5.4.0 and FreeSurfer are compiled here, a cold build of
#                about 30 min to an hour on 20 cores.
#
# This is a MODIFIED version of FreeSurfer and is marked as such (image label, NOTICE,
# /opt/freesurfer/MEDMCP-MODIFIED.txt), as the FreeSurfer licence requires. Both
# architectures download the 8.9 GB package once (a local copy can be served with
# --build-arg FS_DEB_URL=http://127.0.0.1:<port>/... and --network host; the
# SHA-256 is checked either way). No FreeSurfer licence key is, or may ever be, part
# of this image: the tools read the user's own key from the workspace at run time.
ARG BASE_IMAGE=medmcp-base:dev

ARG FS_VERSION=8.2.0
ARG FS_DEB_URL=https://surfer.nmr.mgh.harvard.edu/pub/dist/freesurfer/8.2.0/freesurfer_ubuntu24-8.2.0_amd64.deb
ARG FS_DEB_SHA256=a52996ed5147e5b7f1bd537c8405537cc2b133ae7075616b0c38975986a236a6
# The commit the official 8.2.0 package was built from (its build-stamp.txt).
ARG FS_GIT_TAG=v8.2.0
ARG FS_GIT_COMMIT=d932c45b7941662ea380a05efef580568b98d41a
ARG ITK_GIT_TAG=v5.4.0

# ── 1. The official package, extracted and pruned ───────────────────────────────
# Architecture-independent file work, so it runs on the build platform natively.
FROM --platform=$BUILDPLATFORM ubuntu:24.04 AS fs-package
ARG FS_DEB_URL
ARG FS_DEB_SHA256
ARG FS_VERSION
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl \
    && rm -rf /var/lib/apt/lists/*
COPY --chmod=0755 docker/prune-freesurfer.sh /usr/local/bin/
# Download, verify, then extract without the largest unused parts (the rest is
# pruned by the script). One layer, so the 8.9 GB package never lands in one.
RUN set -eux; \
    curl -fSL --retry 5 -o /tmp/fs.deb "$FS_DEB_URL"; \
    echo "$FS_DEB_SHA256  /tmp/fs.deb" | sha256sum -c -; \
    p="./usr/local/freesurfer/$FS_VERSION"; \
    mkdir /tmp/x; \
    dpkg-deb --fsys-tarfile /tmp/fs.deb | tar -x -C /tmp/x \
        --exclude="$p/models" --exclude="$p/python/lib" --exclude="$p/python/packages" \
        --exclude="$p/trctrain" --exclude="$p/average/mult-comp-cor" \
        --exclude="$p/average/samseg" --exclude="$p/subjects/cvs_avg35*" \
        --exclude="$p/mni-1.4" --exclude="$p/lib/tktools" \
        "$p"; \
    rm /tmp/fs.deb; \
    mv "/tmp/x/usr/local/freesurfer/$FS_VERSION" /opt/freesurfer; \
    rm -rf /tmp/x; \
    prune-freesurfer.sh /opt/freesurfer; \
    # recon-all records this version in every subject's logs: mark the distribution
    # as modified there too (the arm64 stage also corrects the architecture).
    grep -q "^setenv FS_RECON_VERSION '8.2.0 (freesurfer-linux-ubuntu24_x86_64-8.2.0-20260314-d932c45)'" \
        /opt/freesurfer/bin/recon-all; \
    sed -i "s/^\(setenv FS_RECON_VERSION '8.2.0 (freesurfer-linux-ubuntu24_x86_64-8.2.0-20260314-d932c45\))'/\1-medmcp-modified)'/" \
        /opt/freesurfer/bin/recon-all

# ── 2. talairach_avi, built from source (both architectures) ────────────────────
FROM ubuntu:24.04 AS talairach
ARG FS_GIT_TAG
ARG FS_GIT_COMMIT
ARG FS_VERSION
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates curl git gcc gfortran libc6-dev \
    && rm -rf /var/lib/apt/lists/*
RUN git clone --depth 1 --branch "$FS_GIT_TAG" --filter=blob:none --sparse \
        https://github.com/freesurfer/freesurfer.git /src/freesurfer \
    && cd /src/freesurfer && git sparse-checkout set talairach_avi \
    && test "$(git rev-parse HEAD)" = "$FS_GIT_COMMIT"
COPY --chmod=0755 docker/talairach-avi.sh /usr/local/bin/
# The legacy Fortran compiles warn a lot; show the log only when the build fails.
RUN talairach-avi.sh /src/freesurfer /stage "$FS_VERSION-medmcp" > /tmp/talairach.log 2>&1 \
    || { grep -v -i -e warning -e '^ *|' /tmp/talairach.log | tail -60; exit 1; }

# ── 3a. amd64: the official programs ────────────────────────────────────────────
FROM scratch AS fs-amd64
COPY --from=fs-package /opt/freesurfer /opt/freesurfer
COPY --from=talairach /stage/ /opt/freesurfer/
COPY docker/MEDMCP-MODIFIED.amd64.txt /opt/freesurfer/MEDMCP-MODIFIED.txt
# recon-all prints this as its version and records it in every subject's logs.
COPY docker/build-stamp.amd64.txt /opt/freesurfer/build-stamp.txt

# ── 3b. arm64: ITK 5.4.0 + FreeSurfer v8.2.0 from source ────────────────────────
# As in the build notes (2026-11-13/14): ITK from source against the system zlib;
# FreeSurfer with MINIMAL=OFF and GUIs off, its macOS-arm64 switch (-DARM64), the
# x86-only -msse2 flags removed, the Fortran subprojects kept on with the aarch64
# libgfortran/BLAS/LAPACK paths and legacy-Fortran flags, the system Python
# standing in for the bundled fspython, and a Martinos-internal copy step disabled.
FROM ubuntu:24.04 AS build-arm64
ARG FS_GIT_TAG
ARG FS_GIT_COMMIT
ARG ITK_GIT_TAG
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential gfortran cmake git ca-certificates file xxd \
        python3 python3-dev python3-setuptools python3-numpy \
        zlib1g-dev libblas-dev liblapack-dev libgomp1 libx11-dev libxmu-dev \
        libglu1-mesa-dev libeigen3-dev tcsh bc perl libjpeg-dev libtiff-dev libssl-dev \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /src
RUN git clone --depth 1 --branch "$ITK_GIT_TAG" https://github.com/InsightSoftwareConsortium/ITK.git itk \
    && cmake -S itk -B itk-build -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF \
        -DBUILD_EXAMPLES=OFF -DBUILD_SHARED_LIBS=OFF -DCMAKE_INSTALL_PREFIX=/opt/itk \
        -DITK_USE_SYSTEM_EIGEN=OFF -DITK_USE_SYSTEM_ZLIB=ON -DCMAKE_CXX_FLAGS="-Wno-error" \
    && (cmake --build itk-build -j"$(nproc)" > itk-make.log 2>&1 \
        || { grep -m 40 -i "error" itk-make.log; exit 1; }) \
    && cmake --install itk-build > /dev/null \
    && rm -rf itk-build itk itk-make.log
RUN git clone --depth 1 --branch "$FS_GIT_TAG" https://github.com/freesurfer/freesurfer.git \
    && test "$(git -C freesurfer rev-parse HEAD)" = "$FS_GIT_COMMIT"
WORKDIR /src/freesurfer
# Source changes for the aarch64 build (each one fails the build if it no longer applies).
RUN set -eux; \
    grep -q 'if(HOST_OS MATCHES "Ubuntu24")' python/fsbindings/CMakeLists.txt; \
    sed -i 's/if(HOST_OS MATCHES "Ubuntu24")/if(FALSE)/' python/fsbindings/CMakeLists.txt; \
    # x86-only flags hard-coded in gems/ and python/gems/ (and in dcm2niix's x86
    # branch). Each of these checks fails the build if it no longer holds.
    files=$(grep -rl --include=CMakeLists.txt -e "-msse2 -mfpmath=sse" .); \
    test -n "$files"; \
    echo "$files" | xargs sed -i 's/ -msse2 -mfpmath=sse//g'; \
    if grep -rq --include=CMakeLists.txt -e "-mfpmath=sse" .; then exit 1; fi; \
    python3 - <<'PY'
p = "CMakeLists.txt"
s = open(p).read()
old = """        ## while does not compile...
        set(BUILD_FORTRAN OFF)
     endif()
     ## otherwise using gcc 8"""
assert old in s, "Fortran switch-off block not found"
s = s.replace(old, """        ## arm64 build: Fortran kept on (talairach_avi)
     endif()
     ## otherwise using gcc 8""", 1)
open(p, "w").write(s)
PY
# The build looks for its bundled Python at a fixed path; point it at the system one.
RUN v=$(grep -oE 'set\(FSPYTHON_VERSION *"?[0-9.]+' CMakeLists.txt | grep -oE '[0-9.]+$' | head -1); \
    v=${v:-3.12}; mkdir -p /opt/fspkgs/fspython/$v/bin \
    && ln -sf /usr/bin/python3 /opt/fspkgs/fspython/$v/bin/python$v
ENV FS_PACKAGES_DIR=/opt/fspkgs
RUN mkdir build && cd build && cmake .. -DMINIMAL=OFF -DBUILD_GUIS=OFF \
        -DINSTALL_PYTHON_DEPENDENCIES=OFF -DDISTRIBUTE_FSPYTHON=OFF \
        -DCMAKE_INSTALL_PREFIX=/opt/freesurfer-src -DCMAKE_BUILD_TYPE=Release \
        -DITK_DIR=/opt/itk/lib/cmake/ITK-5.4 -DWARNING_AS_ERROR=OFF -DINTEGRATE_SAMSEG=OFF \
        -DGFORTRAN_LIBRARIES=/usr/lib/gcc/aarch64-linux-gnu/13/libgfortran.a \
        -DBLAS_LIBRARIES=/usr/lib/aarch64-linux-gnu/blas/libblas.a \
        -DLAPACK_LIBRARIES=/usr/lib/aarch64-linux-gnu/lapack/liblapack.a \
        -DCMAKE_Fortran_FLAGS='-std=legacy -fallow-invalid-boz -fallow-argument-mismatch' \
        -DCMAKE_C_FLAGS='-DARM64 -DPNG_ARM_NEON_OPT=0' \
        -DCMAKE_CXX_FLAGS='-DARM64 -DPNG_ARM_NEON_OPT=0' > /src/fs-cmake.log 2>&1 \
    || { tail -60 /src/fs-cmake.log; exit 1; }
RUN cd build && (make -j"$(nproc)" > /src/fs-make.log 2>&1 \
        || { grep -B2 -A6 "error" /src/fs-make.log | head -80; exit 1; })

FROM build-arm64 AS fs-arm64-assemble
COPY --from=fs-package /opt/freesurfer /opt/freesurfer
COPY --chmod=0755 docker/assemble-arm64.sh /usr/local/bin/
RUN assemble-arm64.sh /opt/freesurfer /src/freesurfer/build \
 && sed -i "s/ubuntu24_x86_64-8.2.0-20260314-d932c45-medmcp-modified/ubuntu24_aarch64-8.2.0-20260314-d932c45-medmcp-modified/" \
        /opt/freesurfer/bin/recon-all \
 && grep -q "ubuntu24_aarch64-8.2.0-20260314-d932c45-medmcp-modified" /opt/freesurfer/bin/recon-all
COPY --from=talairach /stage/ /opt/freesurfer/
COPY docker/MEDMCP-MODIFIED.arm64.txt /opt/freesurfer/MEDMCP-MODIFIED.txt
# recon-all prints this as its version and records it in every subject's logs.
COPY docker/build-stamp.arm64.txt /opt/freesurfer/build-stamp.txt
# Licences of what the arm64 programs link statically, beside FreeSurfer's own
# third-party licences in docs/: ITK 5.4.0 (Apache-2.0) and reference BLAS/LAPACK.
ADD --checksum=sha256:aac73b3148f6d1d7111dbca32099f68d26c644c6813ae1e4f05f6579aa2663fe \
    https://raw.githubusercontent.com/InsightSoftwareConsortium/ITK/v5.4.0/LICENSE \
    /opt/freesurfer/docs/license.itk.txt
ADD --checksum=sha256:3bb4f458523ef5a5df0dedf461638cab5d4416f3b91837b2e81c4067ea628807 \
    https://raw.githubusercontent.com/InsightSoftwareConsortium/ITK/v5.4.0/NOTICE \
    /opt/freesurfer/docs/notice.itk.txt
RUN cp /usr/share/doc/libblas-dev/copyright /opt/freesurfer/docs/license.blas.txt \
 && cp /usr/share/doc/liblapack-dev/copyright /opt/freesurfer/docs/license.lapack.txt \
 && chmod 0644 /opt/freesurfer/docs/license.itk.txt /opt/freesurfer/docs/notice.itk.txt

# Only the assembled tree, without the build environment beneath it, so the stage the
# image copies from (and CI caches) is the size of /opt/freesurfer.
FROM scratch AS fs-arm64
COPY --from=fs-arm64-assemble /opt/freesurfer /opt/freesurfer

# The FreeSurfer tree for this architecture.
FROM fs-${TARGETARCH} AS freesurfer

# ── 3c. SAMSEG, built from source (both architectures) ──────────────────────────
# run_samseg / run_samseg_long. SAMSEG is the standalone `samseg` package (MIT) at
# the commit FreeSurfer 8.2.0 pins (python/requirements-samseg.txt). The official
# package's copy cannot be used here: its compiled part (gemsbindings) is built for
# Python 3.12 but sits in the package's Python 3.8, which this image drops anyway,
# and there is no aarch64 build. So, as for FreeSurfer on arm64: ITK 5.4.0 (static)
# and samseg's C++ bindings are compiled here, for both architectures alike, into a
# virtual environment of its own (/opt/samseg) on the image's Python 3.12 with its
# pinned dependencies (docker/samseg-requirements.txt) -- TensorFlow among them, for
# the lesion model -- so nothing in /app/.venv changes. The x86-only compiler flags
# in samseg's CMake files are dropped on both architectures (on x86-64 SSE2 math is
# the compiler's default anyway). About 10 minutes on 20 cores.
FROM ubuntu:24.04 AS samseg
ARG SAMSEG_GIT_COMMIT=2ce2b6be69f2954ea704e593a5be79c284a3a8c3
ARG ITK_GIT_TAG
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential cmake git ca-certificates python3.12 python3.12-dev python3.12-venv \
        zlib1g-dev \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /src
RUN git clone --depth 1 --branch "$ITK_GIT_TAG" https://github.com/InsightSoftwareConsortium/ITK.git itk \
    && cmake -S itk -B itk-build -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF \
        -DBUILD_EXAMPLES=OFF -DBUILD_SHARED_LIBS=OFF -DCMAKE_INSTALL_PREFIX=/opt/itk \
        -DCMAKE_POSITION_INDEPENDENT_CODE=ON -DITK_USE_SYSTEM_EIGEN=OFF \
        -DITK_USE_SYSTEM_ZLIB=ON -DCMAKE_CXX_FLAGS="-Wno-error" > /dev/null \
    && (cmake --build itk-build -j"$(nproc)" > itk-make.log 2>&1 \
        || { grep -m 40 -i "error" itk-make.log; exit 1; }) \
    && cmake --install itk-build > /dev/null \
    && mkdir -p /opt/samseg-licenses \
    && cp itk/LICENSE /opt/samseg-licenses/license.itk.txt \
    && cp itk/NOTICE /opt/samseg-licenses/notice.itk.txt \
    && rm -rf itk-build itk itk-make.log
RUN git clone https://github.com/freesurfer/samseg.git samseg \
    && cd samseg && git checkout "$SAMSEG_GIT_COMMIT" \
    && git submodule update --init --depth 1 pybind11 \
    && files="gems/CMakeLists.txt samseg/cxx/CMakeLists.txt" \
    && for f in $files; do grep -q -- " -msse2 -mfpmath=sse" "$f"; done \
    && sed -i 's/ -msse2 -mfpmath=sse//' $files \
    # gzstream (LGPL-2.1) as a shared library of its own, /opt/samseg/lib/libgzstream.so.1,
    # which the bindings load at run time (replaceable), instead of compiling it into them.
    && mkdir -p /opt/samseg/lib \
    && g++ -O2 -fPIC -shared -Wl,-soname,libgzstream.so.1 -I gems -I /opt/itk/include/ITK-5.4 gems/gzstream.C -lz \
        -o /opt/samseg/lib/libgzstream.so.1 \
    && ln -s libgzstream.so.1 /opt/samseg/lib/libgzstream.so \
    && test "$(grep -c '^  gzstream.C$' gems/CMakeLists.txt)" = 2 \
    && sed -i '/^  gzstream.C$/d' gems/CMakeLists.txt \
    && sed -i 's|^target_link_libraries(\(kvlGEMSCommon[_a-z]*\) |target_link_libraries(\1 /opt/samseg/lib/libgzstream.so |' \
        gems/CMakeLists.txt \
    && test "$(grep -c 'libgzstream.so' gems/CMakeLists.txt)" = 2 \
    && git update-index --assume-unchanged $files \
    # Licences of what the compiled bindings contain or load besides SAMSEG (MIT): ITK
    # (above), pybind11 (BSD-3) and gzstream (LGPL-2.1, in gems/), with their source.
    && cp pybind11/LICENSE /opt/samseg-licenses/license.pybind11.txt \
    && cp /usr/share/common-licenses/LGPL-2.1 /opt/samseg-licenses/license.gzstream-LGPL-2.1.txt \
    && printf '%s\n' \
        "SAMSEG for medmcp-neuro-core: the samseg package (MIT, per its setup.cfg)," \
        "built from https://github.com/freesurfer/samseg commit $SAMSEG_GIT_COMMIT" \
        "with pybind11 at the commit that commit pins, against ITK $ITK_GIT_TAG (static)." \
        "gems/gzstream.{h,C} (LGPL-2.1) is built unmodified as the shared library" \
        "/opt/samseg/lib/libgzstream.so.1, which samseg/gems/gemsbindings loads at run" \
        "time; replace that file to use another build. Its source is in that" \
        "repository at that commit (g++ -O2 -fPIC -shared gzstream.C -lz). Build recipe: the" \
        "Dockerfile stage 'samseg' of https://github.com/medmcp/medmcp-neuro-core." \
        > /opt/samseg-licenses/SOURCE.txt
COPY docker/samseg-requirements.txt docker/samseg-check.py /tmp/
RUN python3.12 -m venv /opt/samseg \
    && /opt/samseg/bin/pip install --no-cache-dir -q setuptools wheel versioneer \
    && cd samseg \
    && (ITK_DIR=/opt/itk/lib/cmake/ITK-5.4 pybind11_DIR=/src/samseg/pybind11 \
        /opt/samseg/bin/pip wheel --no-deps --no-build-isolation -w /tmp/wheels . \
        > /src/samseg-build.log 2>&1 \
        || { grep -B2 -A8 -E "error|Error" /src/samseg-build.log | head -80; exit 1; }) \
    && /opt/samseg/bin/pip install --no-cache-dir -q -r /tmp/samseg-requirements.txt \
    && /opt/samseg/bin/pip install --no-cache-dir -q --no-deps /tmp/wheels/samseg-*.whl \
    # The bindings load gzstream from /opt/samseg/lib and carry none of it themselves.
    && bindings="$(ls /opt/samseg/lib/python3.12/site-packages/samseg/gems/gemsbindings.*.so)" \
    # (gzstream.C's functions are undefined there and resolved from libgzstream.so.1;
    # only the header's inline code is in the bindings.)
    && readelf -d "$bindings" | grep -E 'NEEDED|RUNPATH' \
    && readelf -d "$bindings" | grep -q 'NEEDED.*\[libgzstream.so.1\]' \
    && ldd "$bindings" | grep -q 'libgzstream.so.1 => /opt/samseg/lib/libgzstream.so.1' \
    && nm -D -C --undefined-only "$bindings" | grep -q 'gzstreambase::open(' \
    && ! nm -D -C --defined-only "$bindings" | grep -qE 'gzstream(buf|base)::(open|close)\(' \
    && /opt/samseg/bin/pip uninstall -y -q wheel versioneer pip \
    # TensorFlow's C++ headers (320 MB) and the bytecode caches are not needed to run.
    && rm -rf /opt/samseg/lib/python3.12/site-packages/tensorflow/include \
    && find /opt/samseg -name '__pycache__' -type d -prune -exec rm -rf {} + \
    && mv /opt/samseg-licenses /opt/samseg/licenses \
    # A surfa resampling and one pass of the lesion model: fails here, not in the
    # middle of a run, if a dependency stops fitting.
    && /opt/samseg/bin/python /tmp/samseg-check.py

# ── 3d. SynthSeg and SynthSR (run_synthseg, run_synthsr) ────────────────────────
# FreeSurfer 8.2.0's mri_synthseg and mri_synthsr, unmodified, in a minimal FreeSurfer
# home of their own, /opt/synth: the two scripts and their label files (.npy) from
# FreeSurfer's git at FS_GIT_COMMIT, the colour table, and the model files from
# FreeSurfer's git-annex store, each checked against the size and SHA-256 in its key
# (docker/synth-models.txt; the official package's models are pruned in stage 1).
# They run in their own environment, /opt/synth/venv: TensorFlow 2.20, the first
# release with official CUDA builds for both x86-64 and aarch64, with its own CUDA and
# cuDNN wheels, and tf-keras (Keras 2) for these Keras-2 models; every package pinned
# with its hash (docker/synth-requirements.txt). On CPU this gives the same
# segmentation, voxel for voxel, as FreeSurfer 8.2.0's own TensorFlow 2.13 on
# FreeSurfer's sample subject (bert); on a GPU 99.97 % of its voxels.
FROM ubuntu:24.04 AS synth
ARG FS_GIT_TAG
ARG FS_GIT_COMMIT
ENV DEBIAN_FRONTEND=noninteractive
# A C compiler and Python's headers: surfa is published as source only.
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential ca-certificates curl git python3.12 python3.12-dev python3.12-venv \
    && rm -rf /var/lib/apt/lists/*
# A TLS-intercepting proxy's root CA, if one is dropped into ./certs/ (see stage 4).
# Only /opt/synth leaves this stage.
COPY certs/ /usr/local/share/ca-certificates/medmcp-extra/
RUN update-ca-certificates > /dev/null
RUN git clone --depth 1 --branch "$FS_GIT_TAG" --filter=blob:none --sparse \
        https://github.com/freesurfer/freesurfer.git /src/fs-synth \
    && cd /src/fs-synth \
    && git sparse-checkout set --no-cone /mri_synthseg/mri_synthseg '/mri_synthseg/*.npy' \
        /mri_synthsr/mri_synthsr /distribution/FreeSurferColorLUT.txt \
    && test "$(git rev-parse HEAD)" = "$FS_GIT_COMMIT" \
    && mkdir -p /opt/synth/bin /opt/synth/models \
    && install -m 0755 mri_synthseg/mri_synthseg mri_synthsr/mri_synthsr /opt/synth/bin/ \
    && cp mri_synthseg/*.npy /opt/synth/models/ \
    && cp distribution/FreeSurferColorLUT.txt /opt/synth/ \
    # The .npy label files are plain git files; an annex link here would be a model.
    && test -z "$(find /opt/synth -type l)"
COPY docker/synth-models.txt /tmp/
COPY --chmod=0755 docker/synth-models.sh /usr/local/bin/
RUN synth-models.sh /tmp/synth-models.txt /opt/synth/models
COPY docker/synth-requirements.txt /tmp/
RUN python3.12 -m venv /opt/synth/venv \
    && /opt/synth/venv/bin/pip install --no-cache-dir -q --require-hashes \
        -r /tmp/synth-requirements.txt \
    && /opt/synth/venv/bin/pip uninstall -y -q pip \
    # TensorFlow's C++ headers and the bytecode caches are not needed to run.
    && rm -rf /opt/synth/venv/lib/python3.12/site-packages/tensorflow/include \
    && find /opt/synth -name '__pycache__' -type d -prune -exec rm -rf {} + \
    && printf '%s\n' \
        "FreeSurfer $FS_GIT_TAG ($FS_GIT_COMMIT): mri_synthseg/mri_synthseg," \
        "mri_synthseg/*.npy, mri_synthsr/mri_synthsr and distribution/FreeSurferColorLUT.txt," \
        "unmodified; models/*.h5 from FreeSurfer's git-annex store at that commit, keys in" \
        "docker/synth-models.txt of medmcp-neuro-core. FreeSurfer licence:" \
        "LICENSE-FreeSurfer.txt. venv/: TensorFlow 2.20 with NVIDIA's CUDA wheels, tf-keras" \
        "and the other packages of docker/synth-requirements.txt, each under its own licence." \
        > /opt/synth/SOURCE.txt
# Both programs on a synthetic head, on the CPU (the build has no GPU): fails here if a
# model or a dependency is off. The check waits for the SAMSEG stage: BuildKit builds
# independent stages at once, and TensorFlow next to SAMSEG's parallel ITK compile ran
# out of memory on 16 GB CI runners (std::bad_alloc). The copied licence files are only
# the ordering edge; nothing from /tmp leaves this stage.
COPY --from=samseg /opt/samseg/licenses/ /tmp/after-samseg/
COPY docker/synth-check.py /tmp/
RUN /opt/synth/venv/bin/python /tmp/synth-check.py

# What CI builds first, with its own registry cache (see .github/workflows/images.yml):
# the FreeSurfer tree, SAMSEG and SynthSeg/SynthSR, which depend only on their pinned
# inputs.
FROM scratch AS prebuilt
COPY --from=freesurfer /opt/freesurfer /opt/freesurfer
COPY --from=samseg /opt/samseg /opt/samseg
COPY --from=synth /opt/synth /opt/synth

# ── 4. The stack ────────────────────────────────────────────────────────────────
FROM ${BASE_IMAGE} AS runtime

# Stack metadata for one-click install/discovery (read via `docker inspect`).
#
# job: a core that runs stack jobs starts `medmcp-neuro-core-job call <tool>
# <approved arguments>` in a container of its own for the calls that take a quarter
# of an hour or more -- run_recon_all, segment_brain with surfaces=True (FastSurfer's
# surface pipeline), run_samseg, run_samseg_long and segment_brain_batch (many scans
# in one job) -- so they outlive the chat and the backend pool. segment_brain asks for a job only with surfaces=True; every other
# segment_brain call runs as before.
# watch_sec: how long the core watches a new job for an immediate failure.
LABEL org.medmcp.stack='{"name": "medmcp-neuro-core", "gpu": true, "tool_timeout_sec": 7200, "skills_path": "/app/src/medmcp_neuro_core/skills", "job": {"command": ["medmcp-neuro-core-job", "call"], "tools": ["run_recon_all", "segment_brain", "run_samseg", "run_samseg_long", "segment_brain_batch"], "watch_sec": 10}}'
LABEL org.medmcp.freesurfer.version="8.2.0" \
      org.medmcp.freesurfer.modified="true"

# What this image is: the stack version (pyproject's, passed in by the image workflow)
# and the commit it was built from, as the standard OCI labels. A local build without
# the build args says so instead of claiming a version.
ARG STACK_VERSION=0.0.0+local
ARG VCS_REF=unknown
LABEL org.opencontainers.image.version="${STACK_VERSION}" \
      org.opencontainers.image.revision="${VCS_REF}" \
      org.opencontainers.image.source="https://github.com/medmcp/medmcp-neuro-core"

# torch is pinned to the CUDA 12.8 (cu128) build (see pyproject), so it runs
# natively on any host driver >= R570 (Turing through Blackwell) — no forward-compat
# shim needed. libgomp1 is needed by antspyx/torch OpenMP paths.
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# antspyx publishes aarch64 wheels only for 0.4.2; every release from 0.5 on is
# x86_64/macos only. We keep 0.6.3 on both architectures rather than pinning an
# older ANTs on arm64 — differing ANTs versions per architecture would mean
# registration output that depends on the machine it ran on. So on arm64 antspyx
# is compiled from its sdist, which builds ITK+ANTs via CMake and needs a full
# C++ toolchain (without it: "CMAKE_CXX_COMPILER not set, after EnableLanguage").
# This makes arm64 builds substantially slower; amd64 still installs the wheel and
# is unaffected.
RUN if [ "$(dpkg --print-architecture)" = "arm64" ]; then \
        apt-get update && \
        apt-get install -y --no-install-recommends \
            build-essential cmake git python3-dev \
            zlib1g-dev libpng-dev libjpeg-dev libtiff-dev && \
        rm -rf /var/lib/apt/lists/*; \
    fi

# Trust extra CA certs at build time behind a TLS-intercepting (MITM) proxy so
# uv/pip/git fetch through it. Drop the proxy root CA as a *.crt into ./certs/
# (gitignored; empty = no-op — CI / non-proxied builds add nothing). UV_NATIVE_TLS
# makes uv use the system trust store. Runtime is offline, so no production impact.
COPY certs/ /usr/local/share/ca-certificates/medmcp-extra/
RUN update-ca-certificates
ENV UV_NATIVE_TLS=1

WORKDIR /app

# On arm64 this compiles antspyx (ITK+ANTs) from source, which by default runs one
# compile job per core. ITK's template-heavy translation units are memory-hungry, so
# on a small runner the peak exceeds RAM and the job is killed with no diagnostic at
# all — no failing step, no log. Leave it unset for local builds on a large machine
# (full parallelism); CI passes a cap on the arm64 leg only.
ARG CMAKE_BUILD_PARALLEL_LEVEL=""

# Frozen install from the committed lock (build-time network; runtime offline).
# Dependencies only, and before the source is copied. On arm64 this single layer
# is ~36 minutes of a ~40 minute build (antspyx compiles from its sdist), so its
# cache key has to be pyproject.toml + uv.lock and nothing else. With `COPY src`
# above it, editing one line of Python recompiled ITK and ANTs from scratch.
COPY pyproject.toml uv.lock README.md LICENSE ./
RUN --mount=type=cache,target=/root/.cache/uv \
    if [ -n "${CMAKE_BUILD_PARALLEL_LEVEL}" ]; then \
        export CMAKE_BUILD_PARALLEL_LEVEL MAKEFLAGS="-j${CMAKE_BUILD_PARALLEL_LEVEL}"; \
        echo "capping build parallelism at ${CMAKE_BUILD_PARALLEL_LEVEL}"; \
    fi; \
    uv sync --frozen --no-dev --no-install-project \
 && find /app/.venv -name '__pycache__' -type d -prune -exec rm -rf {} + \
 && find /app/.venv -name '*.a' -delete

# Python downloaders (HD-BET, FastSurfer checkpoints) use requests/urllib, which
# trust certifi's bundle — not the system store — so they also need pointing at the
# updated bundle to fetch through a MITM proxy. Harmless without a proxy CA, and the
# runtime is offline so there is no production impact.
ENV SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt \
    REQUESTS_CA_BUNDLE=/etc/ssl/certs/ca-certificates.crt \
    CURL_CA_BUNDLE=/etc/ssl/certs/ca-certificates.crt

# Model weights come from third-party hosts (Zenodo for HD-BET, Deep-MI for
# FastSurfer) that intermittently answer 5xx. Unretried, a single bad response kills
# the entire image build — a Zenodo 504 on the HD-BET weights failed CI while the same
# URL served fine seconds later, and the sibling neuro-cancer stack hit the equivalent
# NVIDIA 504 three builds running. Retry with linear backoff.
RUN printf '%s\n' '#!/bin/sh' \
      'n=0' \
      'until "$@"; do' \
      '  n=$((n+1))' \
      '  [ "$n" -ge 5 ] && { echo "retry: failed after $n attempts: $*" >&2; exit 1; }' \
      '  echo "retry: attempt $n failed; sleeping $((n*15))s" >&2' \
      '  sleep $((n*15))' \
      'done' \
    > /usr/local/bin/retry && chmod +x /usr/local/bin/retry

# Bake HD-BET weights so skull_strip runs with --network none (no runtime download).
# From Zenodo through HD-BET's downloader, else (Zenodo refuses automated
# downloads from CI) from our mirror, a file of the release v0.4.1 (CC BY 4.0);
# SHA-256-checked either way. See docker/hdbet-weights.py.
COPY docker/hdbet-weights.py /tmp/hdbet-weights.py
RUN /app/.venv/bin/python /tmp/hdbet-weights.py && rm /tmp/hdbet-weights.py

# ── FastSurfer (segment_brain) ────────────────────────────────────────────────
# Whole-brain segmentation via FastSurferVINN, seg-only (no FreeSurfer license).
# FastSurfer pins torch==2.7.1 — the SAME version /app/.venv uses (pinned in
# pyproject) — so its seg deps install into that ONE venv instead of a second one,
# sharing a single ~8 GB torch + CUDA stack. run_fastsurfer.sh runs with
# --py /app/.venv/bin/python (FASTSURFER_PYTHON below); subprocess-isolated either way.
ARG FASTSURFER_VERSION=v2.5.4
# Everything below in one layer so the cleanup (.git, bytecode, static libs) actually
# shrinks the image instead of just shadowing files in an earlier layer.
# seg-only: drop scikit-sparse — a recon_surf/surface-pipeline dep (needs SuiteSparse,
# and the pinned version isn't published) that is never imported on the seg path.
# Bake the FastSurferVINN (asegdkt) checkpoints (--vinn) and the corpus-callosum ones
# (--cc): FastSurfer 2.5's surface pipeline (segment_brain surfaces=True) requires the
# aseg with the corpus callosum that its CC module writes. CerebNet and HypVINN are
# never run (segment_brain passes --no_cereb --no_hypothal), so --all would download
# them for nothing. Offline at runtime.
RUN --mount=type=cache,target=/root/.cache/uv \
    git clone --depth 1 --branch ${FASTSURFER_VERSION} \
        https://github.com/Deep-MI/FastSurfer.git /opt/FastSurfer \
 && grep -viE '^\s*scikit-sparse' /opt/FastSurfer/requirements.txt > /tmp/fs-seg-req.txt \
 && uv pip install --python /app/.venv/bin/python \
        --extra-index-url https://download.pytorch.org/whl/cu128 \
        --index-strategy unsafe-best-match -r /tmp/fs-seg-req.txt \
 && retry env PYTHONPATH=/opt/FastSurfer /app/.venv/bin/python \
        /opt/FastSurfer/FastSurferCNN/download_checkpoints.py --vinn --cc \
 && rm -rf /opt/FastSurfer/.git \
 && find /app/.venv -name '__pycache__' -type d -prune -exec rm -rf {} + \
 && find /app/.venv -name '*.a' -delete

# ── FreeSurfer 8.2.0 (run_recon_all; segment_brain surfaces) ──────────────────
# Late in the file so a FreeSurfer change never invalidates the long dependency
# layers above. What its scripts and programs need at run time: tcsh/csh for the
# scripts, bc, the OpenMP runtime, libtiff/libcrypt/libgfortran that the programs
# link, PyYAML for the rca-config helpers (fspython is the system Python 3), and on
# amd64 the system ITK 5.3 the official programs are linked against (the arm64 build
# links ITK statically).
ARG TARGETARCH
RUN set -eux; \
    pkgs="tcsh bc file libgomp1 libtiff6 libcrypt1 zlib1g libgfortran5 python3-yaml"; \
    if [ "$TARGETARCH" = amd64 ]; then pkgs="$pkgs libinsighttoolkit5.3"; fi; \
    apt-get update && apt-get install -y --no-install-recommends $pkgs \
    && rm -rf /var/lib/apt/lists/*
COPY --from=freesurfer /opt/freesurfer /opt/freesurfer
COPY licenses/FreeSurfer-LICENSE.txt /opt/freesurfer/LICENSE-FreeSurfer.txt
# SAMSEG (run_samseg, run_samseg_long): its own environment, see stage 3c. Not on
# PATH image-wide either; the tools call it by its path.
COPY --from=samseg /opt/samseg /opt/samseg
# SynthSeg and SynthSR (run_synthseg, run_synthsr): see stage 3d. Their own minimal
# FreeSurfer home and environment, set for their child process only
# (tools/freesurfer/synth.py).
COPY --from=synth /opt/synth /opt/synth
COPY licenses/FreeSurfer-LICENSE.txt /opt/synth/LICENSE-FreeSurfer.txt
# FreeSurfer's environment is NOT set image-wide: FREESURFER_HOME and its bin/ on
# PATH would change what FastSurfer, ANTs and the other tools find. The tools that
# run FreeSurfer build it for their own child processes (tools/freesurfer/_env.py).
# Here: every program must find its libraries, on this architecture, now rather than
# in the middle of a one-hour run; recon-all must start; and the tree must never
# carry a licence key.
RUN set -eu; \
    missing=$(find /opt/freesurfer -type f -perm -u+x -exec sh -c \
        'for f; do file -b "$f" | grep -q "^ELF" && ldd "$f" 2>&1 | sed -n "s|^\t*\(.*not found\)|$f: \1|p"; done; true' _ {} +); \
    if [ -n "$missing" ]; then echo "$missing" | head -40; exit 1; fi; \
    for k in /opt/freesurfer/license.txt /opt/freesurfer/.license; do test ! -e "$k"; done; \
    test -s /opt/freesurfer/MEDMCP-MODIFIED.txt; \
    export FREESURFER_HOME=/opt/freesurfer FS_V8_XOPTS=0 PATH=/opt/freesurfer/bin:$PATH; \
    for p in recon-all talairach_avi imgreg_4dfp t4imgs_4dfp mri_convert mris_make_surfaces \
             mri_ca_register AntsN4BiasFieldCorrectionFs mri_mc mris_place_surface \
             mris_remesh mri_cc mris_sample_parc mri_segstats \
             mri_robust_template mri_vol2vol mri_concatenate_lta; do command -v "$p" > /dev/null; done; \
    recon-all -version; \
    /opt/samseg/bin/run_samseg --help > /dev/null; \
    /opt/samseg/bin/run_samseg_long --help > /dev/null; \
    /opt/samseg/bin/python -c "import samseg.gems, tensorflow.compat.v1"; \
    for m in synthseg_2.0 synthseg_robust_2.0 synthseg_parc_2.0 synthseg_qc_2.0 \
             synthsr_v20_230130 synthsr_lowfield_v20_230130; do test -s "/opt/synth/models/$m.h5"; done; \
    test -s /opt/synth/FreeSurferColorLUT.txt; test -s /opt/synth/LICENSE-FreeSurfer.txt; \
    TF_USE_LEGACY_KERAS=1 /opt/synth/venv/bin/python -c "import tensorflow, tf_keras, surfa"

# The source, and the project itself, last: everything above depends only on the
# lock, so a code change now rebuilds seconds of work instead of the whole image.
# --inexact because FastSurfer's requirements were pip-installed into this venv
# and are deliberately absent from uv.lock; a plain sync would prune them.
COPY src ./src
# Third-party attributions (bundled weights, templates, atlases) travel with the image.
COPY NOTICE ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --inexact

# ECLARE and SMORE (super_resolve) come from the lock like any other dependency —
# they are self-supervised, so there are no weights to bake. pyproject overrides
# their stale numpy/scipy pins (ECLARE's scipy==1.11.4, degrade's numpy==1.23.5) to
# run on the locked versions, so import their CLI entry points here to fail the
# build, not the first tool call, if that ever stops working. Importing matplotlib
# also builds its font cache now rather than on the first offline run.
RUN /app/.venv/bin/python -c \
    "import eclare.main, smore.train, smore.test, matplotlib.pyplot" \
 && test -x /app/.venv/bin/run-eclare \
 && test -x /app/.venv/bin/smore-train \
 && test -x /app/.venv/bin/smore-test

# Bake the MNI152 templates so register_to_template runs with --network none. All
# variants (full-head and skull-stripped desc-brain for both MNI152NLin2009cAsym and
# MNI152NLin6Asym): the skull-stripped one is what the registration skill uses after
# skull_strip, so omitting it would leave that path broken offline. Populated through
# the tool's own resolver, so the cache location and filenames cannot drift from the
# code that reads them.
RUN retry /app/.venv/bin/python -c \
    "from medmcp_neuro_core.tools._template import get_mni152_1mm; [get_mni152_1mm(skull_stripped=s, name=n) for n in ('MNI152NLin2009cAsym', 'MNI152NLin6Asym') for s in (False, True)]"

# Bake the lesion-load atlases (lesion_load_by_atlas) for --network none, through the
# same resolver the tool reads them with. Only atlases cleared for redistribution are
# registered (Pandora CC BY 4.0, HCP1065 CC BY-SA 4.0, Schaefer 2018 MIT); each is
# fetched from a pinned URL and SHA-256-checked, and lands with its ATTRIBUTION.txt and
# upstream licence file in /root/.medmcp_neuro_core/atlases/<name>/. Preparing Pandora
# splits its 4-D volume and briefly needs ~2.5 GB RAM.
RUN retry /app/.venv/bin/python -c \
    "from medmcp_neuro_core.tools._atlas import prepare_all; prepare_all()"

ENV PATH=/opt/FastSurfer:/app/.venv/bin:$PATH \
    FASTSURFER_HOME=/opt/FastSurfer \
    FASTSURFER_PYTHON=/app/.venv/bin/python \
    PYTHONPATH=/opt/FastSurfer \
    UV_NO_SYNC=1

# tini reaps processes and forwards signals; stdio passes through. The MCP server
# is the default COMMAND rather than part of the ENTRYPOINT so the same image runs
# the background jobs too:
#   docker run ... <image>                                       -> stdio MCP server
#   docker run ... <image> medmcp-neuro-core-job call <tool> '<arguments>'
ENTRYPOINT ["tini", "--"]
CMD ["medmcp-neuro-core"]
