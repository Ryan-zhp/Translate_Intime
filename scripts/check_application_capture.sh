#!/usr/bin/env bash
# No physical sink, desktop server or existing user configuration required.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ ${1:-} == --hold-clock ]]; then
    # PortAudio enumerates ALSA before opening the selected index. A private
    # Pulse server alone cannot keep that enumeration away from hardware.
    exec timeout -k 3 65 bwrap --die-with-parent --unshare-pid --unshare-ipc --unshare-net \
        --ro-bind / / --dev /dev --proc /proc --tmpfs /sys --tmpfs /run --tmpfs /tmp \
        --clearenv --setenv PATH "$PWD/.venv/bin:/usr/bin:/bin" --setenv HOME /tmp \
        --setenv PYTHONDONTWRITEBYTECODE 1 --setenv OPENBLAS_NUM_THREADS 1 \
        --setenv SOUNDFERRY_CLOCK_SANDBOX 1 \
        dbus-run-session -- bash scripts/check_application_capture.sh --private --hold-clock
fi
if [[ ${1:-} != --private ]]; then
    exec dbus-run-session -- bash scripts/check_application_capture.sh --private "$@"
fi
if [[ ${2:-} == --hold-clock ]]; then
    [[ ${SOUNDFERRY_CLOCK_SANDBOX:-} == 1 && ! -e /dev/snd && ! -e /run/user ]] || exit 1
fi
work=$(mktemp -d)
export HOME=$work XDG_RUNTIME_DIR=$work XDG_CONFIG_HOME=$work/config XDG_DATA_HOME=$work/data
export PIPEWIRE_RUNTIME_DIR=$work PIPEWIRE_REMOTE=pipewire-0 GIO_USE_VFS=local
unset PIPEWIRE_NODE PIPEWIRE_PROPS PIPEWIRE_TARGET PULSE_SERVER PIPEWIRE_CONFIG_DIR PIPEWIRE_CONFIG_NAME
trap 'kill $(jobs -p) 2>/dev/null || :; wait || :; rm -rf "$work"' EXIT
mkdir -p "$XDG_CONFIG_HOME/wireplumber/wireplumber.conf.d"
cat > "$XDG_CONFIG_HOME/wireplumber/wireplumber.conf.d/90-test.conf" <<'EOF'
wireplumber.profiles = { main = { monitor.alsa = disabled monitor.bluez = disabled monitor.v4l2 = disabled monitor.libcamera = disabled } }
EOF
pipewire >"$work/pw.log" 2>&1 &
sleep .4
wireplumber >"$work/wp.log" 2>&1 &
pipewire-pulse >"$work/pulse.log" 2>&1 &
export PULSE_SERVER=unix:$work/pulse/native
sleep .8
pw-cli create-node adapter '{ factory.name=support.null-audio-sink node.name=test_sink media.class=Audio/Sink object.linger=true audio.position=[ FL FR ] }'
sleep .4
export SOUNDFERRY_TEST_GRAPH=1
if [[ ${2:-} == --hold-clock ]]; then
    export ALSA_CONFIG_PATH=$work/asound.conf JACK_NO_START_SERVER=1
    cat > "$ALSA_CONFIG_PATH" <<EOF
pcm.sf_loop_pulse { type pulse server "$PULSE_SERVER" device "test_sink.monitor" }
pcm.sf_loop_pw { type pipewire server "pipewire-0" capture_node "test_sink" }
pcm.sf_pulse { type pulse server "$PULSE_SERVER" device "sf_input" }
pcm.sf_pw { type pipewire server "pipewire-0" capture_node "sf_input" }
EOF
    # Separate processes: PortAudio can retain its initial device enumeration.
    timeout -k 2 12 python -m scripts.check_hold_clock --reject-monitors
    timeout -k 2 45 python -m scripts.check_hold_clock
elif [[ ${2:-} == --mic ]]; then
    timeout 30 python -m scripts.check_mic_routes
else
    timeout 20 python -m scripts.check_application_capture
fi
