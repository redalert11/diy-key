# SPDX-License-Identifier: AGPL-3.0-or-later
#
# DIY-Key for a Linux x86-64 host. Build from the repository root:
#   docker build -f docker/Dockerfile -t diy-key .
# --build-arg ACCEL=openvino adds Intel's GPU runtime and OpenVINO (DIYKEY_ACCEL=openvino).
# --build-arg WITH_CLIP=0, WITH_FACE_ENHANCE=1, WITH_RAM_PLUS=1, WITH_PACKAGE=1: docs/docker.md,
# "Models in the image".
#
# Protect's ram_tags.csv is Ubiquiti's, so it is never in the image: mount it under /models and
# set DIYKEY_RAM_TAGS (see docs/docker.md).

ARG ACCEL=cpu
ARG WITH_CLIP=1

# torch and the export requirements, shared by the models stage and the converter.
FROM python:3.11-bookworm AS export-tools
# torch takes a thread per core otherwise, and the build often shares the host with an NVR.
ENV OMP_NUM_THREADS=8
WORKDIR /src/scripts/model_export
COPY scripts/model_export/requirements*.txt ./
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
        torch==2.15.0 torchvision==0.29.2 \
    && pip install --no-cache-dir -r requirements.txt
ARG WITH_CLIP
# open_clip needs timm 1.x, RAM++ timm 0.4.12: CLIP exports from a venv of its own.
RUN if [ "$WITH_CLIP" = 1 ]; then \
        python -m venv /clip-venv \
        && /clip-venv/bin/pip install --no-cache-dir \
           --index-url https://download.pytorch.org/whl/cpu torch==2.15.0 torchvision==0.29.2 \
        && /clip-venv/bin/pip install --no-cache-dir -r requirements-clip.txt; \
    fi
COPY scripts/model_export/ ./

FROM export-tools AS models
ARG WITH_CLIP
RUN python export_yolov9.py /work /out
# export_osnet.py and export_clip.py read these at ../../ from their own folder.
COPY rknn_convert/bus.jpg /src/rknn_convert/
COPY diykey/stage3_wss/reid_model.py /src/diykey/stage3_wss/
RUN python export_osnet.py /work /out/reid
ARG WITH_RAM_PLUS=0
RUN if [ "$WITH_RAM_PLUS" = 1 ]; then \
        python export_ram_plus.py /work /out/ram_plus; \
    fi
RUN if [ "$WITH_CLIP" = 1 ]; then \
        /clip-venv/bin/python export_clip.py /work /out/clip; \
    fi
ARG WITH_FACE_ENHANCE=0
RUN if [ "$WITH_FACE_ENHANCE" = 1 ]; then \
        python export_gfpgan.py /work /out/gfpgan; \
    fi
ARG WITH_PACKAGE=0
RUN if [ "$WITH_PACKAGE" = 1 ]; then \
        python export_owlv2.py /work /out/package; \
    fi

# The converter: runs the conversions the web console queues (scripts/model_export/run_job.py,
# compose profile "convert"). Not part of the key's image.
#   docker build -f docker/Dockerfile --target converter -t diy-key-converter .
FROM export-tools AS converter
COPY rknn_convert/bus.jpg /src/rknn_convert/
COPY diykey/stage3_wss/reid_model.py /src/diykey/stage3_wss/
COPY diykey/stage7_webui/convert_jobs.py /src/diykey/stage7_webui/
ENV DIYKEY_CONVERT_JOBS=/convert-jobs \
    DIYKEY_MODEL_LIBRARY=/models-lib \
    PYTHONUNBUFFERED=1
CMD ["python", "run_job.py"]

FROM python:3.11-slim-bookworm AS base-cpu

RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
       ca-certificates curl ffmpeg postgresql-client openssl iproute2 util-linux \
       libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    # The PostgreSQL image's uid: diy-key applies Protect's password rotation over their socket.
    && useradd --system --uid 999 --no-create-home --shell /usr/sbin/nologin postgres

WORKDIR /opt/diy-key/diykey

COPY diykey/requirements.txt diykey/requirements-lpr.txt diykey/lpr-models.sha256 ./
RUN pip install --no-cache-dir -r requirements.txt -r requirements-lpr.txt

# Plate models fetched at build time, so plate tasks never download them. Names only: a local
# OCR model is set at run time (DIYKEY_LPR_OCR_MODEL, docs/models.md).
ARG LPR_OCR_MODEL=cct-s-v2-global-model
ARG LPR_DETECTOR_MODEL=yolo-v9-t-384-license-plate-end2end
ENV DIYKEY_LPR_OCR_MODEL=${LPR_OCR_MODEL} DIYKEY_LPR_DETECTOR_MODEL=${LPR_DETECTOR_MODEL}
# The libraries' own downloaders put each file where they look for that name. A file whose name
# and sha256 are not in lpr-models.sha256 fails the check (--strict: a missing sum too).
RUN python -c "from fast_plate_ocr.inference.hub import download_model as ocr; from open_image_models.detection.core.hub import download_model as det; print(*ocr('${LPR_OCR_MODEL}'), det('${LPR_DETECTOR_MODEL}'))" > /tmp/lpr-files \
    && for f in $(cat /tmp/lpr-files); do \
         printf '%s  %s\n' "$(awk -v n="${f##*/}" '$2 == n {print $1}' lpr-models.sha256)" "$f"; \
       done | sha256sum --strict -c - \
    && rm /tmp/lpr-files
# No network: loading by name must find the checked files, not fetch others.
RUN --network=none python -c "from fast_alpr import ALPR; ALPR(ocr_model='${LPR_OCR_MODEL}', detector_model='${LPR_DETECTOR_MODEL}', detector_providers=['CPUExecutionProvider'], ocr_providers=['CPUExecutionProvider'])"

# Face models: OpenCV zoo, MIT / Apache-2.0.
ARG OPENCV_ZOO_REF=48b10fa505aeb51fbd127fc60a5c660040e823b7
RUN mkdir -p models \
    && z="https://github.com/opencv/opencv_zoo/raw/${OPENCV_ZOO_REF}/models" \
    && curl -fsSL -o models/face_detection_yunet_2023mar.onnx \
       "$z/face_detection_yunet/face_detection_yunet_2023mar.onnx" \
    && curl -fsSL -o models/face_recognition_sface_2021dec.onnx \
       "$z/face_recognition_sface/face_recognition_sface_2021dec.onnx" \
    && printf '%s  %s\n' \
       8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4 models/face_detection_yunet_2023mar.onnx \
       0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79 models/face_recognition_sface_2021dec.onnx \
       | sha256sum -c -

FROM base-cpu AS base-openvino
# Debian 12's intel-opencl-icd predates Arrow Lake, and Intel's releases after 25.13 need
# glibc 2.38. OpenVINO's GPU plugin uses OpenCL only, so no Level Zero.
ARG NEO=https://github.com/intel/compute-runtime/releases/download/25.13.33276.16
ARG IGC=https://github.com/intel/intel-graphics-compiler/releases/download/v2.10.8
RUN d=$(mktemp -d) && cd "$d" \
    && curl -fsSLO "$NEO/intel-opencl-icd_25.13.33276.16_amd64.deb" \
    && curl -fsSLO "$NEO/libigdgmm12_22.7.0_amd64.deb" \
    && curl -fsSLO "$IGC/intel-igc-core-2_2.10.8+18926_amd64.deb" \
    && curl -fsSLO "$IGC/intel-igc-opencl-2_2.10.8+18926_amd64.deb" \
    && printf '%s  %s\n' \
       db5245e061a2eb043af655f298b045a4ead5973b8e5d8f385a1d2887deb309b0 intel-opencl-icd_25.13.33276.16_amd64.deb \
       1c20bcbfbc3cc293e3a2ef7f8876ae771e0b9458f95a13bc80d2d69cf0bbef23 libigdgmm12_22.7.0_amd64.deb \
       85bb185f5c9f0700321c6ce9362a4aa85b6cdf02f74a7b8685424d0be024fb0e intel-igc-core-2_2.10.8+18926_amd64.deb \
       21e5ee9f0b5798335d82a88f98e80bccd9539380782e60893d6d050eb801d322 intel-igc-opencl-2_2.10.8+18926_amd64.deb \
       | sha256sum -c - \
    && apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends ./*.deb \
    && rm -rf /var/lib/apt/lists/* "$d"
# The NPU plugin needs Level Zero and Intel's NPU driver. 1.26.0 is the last release built for
# glibc 2.35; later ones need 2.39. The firmware package stays out: the host kernel loads it.
ARG NPU=https://github.com/intel/linux-npu-driver/releases/download/v1.26.0/linux-npu-driver-v1.26.0.20251125-19665715237-ubuntu2204.tar.gz
ARG LEVEL_ZERO=https://github.com/oneapi-src/level-zero/releases/download/v1.24.2/level-zero_1.24.2+u22.04_amd64.deb
RUN d=$(mktemp -d) && cd "$d" \
    && curl -fsSL -o npu.tar.gz "$NPU" \
    && curl -fsSL -o level-zero.deb "$LEVEL_ZERO" \
    && printf '%s  %s\n' \
       cfdbcc9adc1ea20d498ebd9cbdb5c212f6fc940e1034ef7a72e239a8636f653a npu.tar.gz \
       7c304e93835d96025c90f6a3d8f2ce5edf142c24da9f4871113a4f0225fef22e level-zero.deb \
       | sha256sum -c - \
    && mkdir npu && tar -xzf npu.tar.gz -C npu \
    && apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends ./level-zero.deb \
       $(find ./npu -name 'intel-driver-compiler-npu_*.deb' -o -name 'intel-level-zero-npu_*.deb') \
    && rm -rf /var/lib/apt/lists/* "$d"
COPY diykey/requirements*.txt ./
RUN if [ ! -f requirements-openvino.txt ]; then \
        echo "ACCEL=openvino: diykey/requirements-openvino.txt is missing; this checkout has no OpenVINO support" >&2; \
        exit 1; \
    fi \
    && pip install --no-cache-dir -r requirements-openvino.txt

FROM base-${ACCEL}
ARG WITH_CLIP
COPY diykey/requirements*.txt ./
# The constraint pins openvino-telemetry, which the CPU variant would otherwise take unpinned.
RUN if [ "$WITH_CLIP" = 1 ]; then \
        pip install --no-cache-dir -r requirements-clip-openvino.txt -c requirements-openvino.txt; \
    fi
COPY diykey/ ./
COPY --from=models /out/ models/

# Adoption state (token, TLS keypair the console pins): keep this volume across upgrades.
VOLUME ["/state"]

# Root binds to eth0 (SO_BINDTODEVICE); gRPC is off because no console dials it.
ENV DIYKEY_IFACE=eth0 \
    PYTHONUNBUFFERED=1
# Protect is offered Find Anything unless DIYKEY_CLIP is off, so an image without CLIP hides it.
ENV DIYKEY_CLIP=${WITH_CLIP}
# openvino-telemetry 2026.5.0 and later honour this (its README, "Consent"); older ones ignore it.
ENV OPENVINO_TELEMETRY_OPTOUT=1
# run_all.py returns a setting cleared in the web console to the value above.
RUN env | grep '^DIYKEY_' | sort > /opt/diy-key/image.env
CMD ["python", "run_all.py", "--state-dir", "/state", "--skip-grpc"]
