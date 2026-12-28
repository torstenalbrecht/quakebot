# Quake 1 bot with an LLM. Builds Quakespasm and (optionally) the free LibreQuake data.
#   docker build -t quakebot .                         # with LibreQuake
#   docker build -t quakebot --build-arg LIBREQUAKE=0 . # engine only, mount your own id1
FROM ubuntu:24.04 AS build
ARG LIBREQUAKE=1
RUN apt-get update && apt-get install -y --no-install-recommends \
      git ca-certificates build-essential cmake g++ libsdl2-dev libvorbis-dev libgl-dev \
      libembree-dev libtbb-dev zlib1g-dev && rm -rf /var/lib/apt/lists/*
COPY scripts/build_librequake.sh /build.sh
RUN if [ "$LIBREQUAKE" = "1" ]; then OUT=/quake bash /build.sh; \
    else mkdir -p /quake/qroot/id1 && git clone --depth 1 https://github.com/sezero/quakespasm.git /tmp/quakespasm \
         && make -C /tmp/quakespasm/Quake USE_SDL2=1 USE_CODEC_MP3=0 && cp /tmp/quakespasm/Quake/quakespasm /quake/; fi \
 && mkdir -p /out/qroot && cp /quake/quakespasm /out/ \
 && cp -rL /quake/qroot/id1 /out/qroot/id1

FROM python:3.13-slim
RUN apt-get update && apt-get install -y --no-install-recommends libsdl2-2.0-0 libvorbisfile3 libgl1 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=build /out /quake
WORKDIR /app
COPY pyproject.toml README.md ./
COPY quakebot ./quakebot
COPY training ./training
RUN pip install --no-cache-dir .
ENV QUAKE_ENGINE=/quake/quakespasm QUAKE_BASEDIR=/quake/qroot
EXPOSE 26000/udp
# Don't run as root. /app belongs to the bot, because server.log and the recordings (--record) go there.
RUN useradd --create-home --uid 1000 bot && chown bot:bot /app && chmod -R a+rX /quake
USER bot
ENTRYPOINT ["quakebot"]
CMD ["dm-bots", "--map", "lqdm1", "--bots", "3"]
