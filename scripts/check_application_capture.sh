#!/usr/bin/env bash
# No physical sink, desktop server or existing user configuration required.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ ${1:-} != --private ]]; then
    exec dbus-run-session -- bash scripts/check_application_capture.sh --private "$@"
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
if [[ ${2:-} == --mic ]]; then
    timeout 30 python -m scripts.check_mic_routes
else
    timeout 20 python -m scripts.check_application_capture
fi
