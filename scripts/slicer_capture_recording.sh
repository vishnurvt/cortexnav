#!/usr/bin/env bash
# Record a private Xvfb screen as an H.264 MP4 while a command drives Slicer on it.
#
#   scripts/slicer_capture_recording.sh <output.mp4> [options] -- <command> [args...]
#
#   --fps N        frames per second (default 15)
#   --size WxH     screen and video size, both even (default 1920x1080)
#   --on-signal    record only between slicer_harness.start_recording() and stop_recording(),
#                  which leaves out Slicer's start-up; without it the whole run is recorded
#
# The command normally is scripts/slicer_run_script.sh, which then uses this screen instead of
# starting its own. Exit status: the command's, or 1 if it succeeded but the video is unusable.
set -uo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/slicer_env.sh"

usage() {
  echo "error: $*" >&2
  sed -n '2,/^set /p' "${BASH_SOURCE[0]}" | sed -n 's/^# \{0,1\}//p' >&2
  exit "$SLICER_EXIT_USAGE"
}

output="" fps=15 size=1920x1080 on_signal=0
while [ $# -gt 0 ]; do
  case "$1" in
    --fps | --size)
      [ $# -ge 2 ] || usage "$1 needs a value"
      if [ "$1" = --fps ]; then fps="$2"; else size="$2"; fi
      shift 2
      ;;
    --on-signal) on_signal=1; shift ;;
    --) shift; break ;;
    -*) usage "unknown option $1" ;;
    *) [ -z "$output" ] || usage "more than one output given"; output="$1"; shift ;;
  esac
done
[ -n "$output" ] || usage "no output given"
[[ "$output" = *.mp4 ]] || usage "the output must end in .mp4"
[ $# -gt 0 ] || usage "no command given after --"
[[ "$fps" =~ ^[1-9][0-9]?$ ]] || usage "--fps must be a whole number from 1 to 99"
[[ "$size" =~ ^[1-9][0-9]*[02468]x[1-9][0-9]*[02468]$ ]] || usage "--size must look like 1920x1080"
slicer_require ffmpeg ffprobe Xvfb setsid

mkdir -p "$(dirname "$output")"
work="$(mktemp -d "${TMPDIR:-/tmp}/cortexnav-recording.XXXXXX")"
XVFB_PID="" command_pid="" recorder_pid=""
cleanup() {
  trap - EXIT INT TERM HUP
  # A driving script gets the chance to stop the Slicer it started.
  slicer_kill_group "$command_pid"
  slicer_kill_group "$recorder_pid"
  slicer_kill_group "$XVFB_PID"
  rm -rf "$work"
}
trap cleanup EXIT
trap 'cleanup; exit 130' INT
trap 'cleanup; exit 143' TERM HUP

# x11grab stamps frames with the wall clock. WSL steps that clock to follow Windows, which would
# put a freeze of the same length into the video, so a gap between frames counts for 0.2 s at most.
steady_time="setpts='if(eq(N,0),0,PREV_OUTPTS+clip(PTS-PREV_INPTS,0,0.2/TB))'"

start_recorder() {
  setsid ffmpeg -hide_banner -loglevel warning -nostdin -y -progress "$work/progress" \
    -f x11grab -framerate "$fps" -video_size "$size" -i "$DISPLAY" \
    -vf "$steady_time" -r "$fps" -c:v libx264 -preset veryfast -crf 23 -pix_fmt yuv420p -movflags +faststart \
    "$work/video.mp4" >"$work/ffmpeg.log" 2>&1 &
  recorder_pid=$!
  local _
  for _ in $(seq 100); do
    if grep -q '^frame=[1-9]' "$work/progress" 2>/dev/null; then
      touch "$work/started"
      return 0
    fi
    kill -0 "$recorder_pid" 2>/dev/null || break
    sleep 0.1
  done
  echo "error: ffmpeg did not start recording" >&2
  cat "$work/ffmpeg.log" >&2
  return 1
}

stop_recorder() {
  # SIGINT makes ffmpeg write the index; without it the file would not play.
  kill -INT "$recorder_pid" 2>/dev/null
  wait "$recorder_pid"
  recorder_pid=""
  recorded=1
  touch "$work/stopped"
}

slicer_start_xvfb "$size" "$work/xvfb.log" || exit 1
export CORTEXNAV_RECORDING_DISPLAY="$DISPLAY" CORTEXNAV_RECORDING_SIZE="$size"
recorded=0
if [ "$on_signal" -eq 1 ]; then
  export CORTEXNAV_RECORDING_SIGNALS="$work"
else
  start_recorder || exit 1
fi

setsid "$@" </dev/null &
command_pid=$!
while kill -0 "$command_pid" 2>/dev/null; do
  if [ "$on_signal" -eq 1 ] && [ "$recorded" -eq 0 ]; then
    if [ -z "$recorder_pid" ] && [ -e "$work/start" ]; then
      start_recorder || exit 1
    elif [ -n "$recorder_pid" ] && [ -e "$work/stop" ]; then
      stop_recorder
    fi
  fi
  sleep 0.05
done
wait "$command_pid"
status=$?
command_pid=""
[ -z "$recorder_pid" ] || stop_recorder

if [ "$recorded" -eq 0 ]; then
  echo "error: nothing was recorded; the command never called start_recording()" >&2
  [ "$status" -ne 0 ] || status=1
  exit "$status"
fi
probe="$(ffprobe -v error -select_streams v:0 -show_entries \
  stream=codec_name,width,height,avg_frame_rate,nb_frames:format=duration \
  -of default=noprint_wrappers=1 "$work/video.mp4")"
if ! grep -qx 'codec_name=h264' <<<"$probe"; then
  echo "error: the recording is not playable" >&2
  cat "$work/ffmpeg.log" >&2
  [ "$status" -ne 0 ] || status=1
  exit "$status"
fi
# Kept even when the command failed: it shows what went wrong.
mv "$work/video.mp4" "$output"
echo "recorded $output ($(tr '\n' ' ' <<<"$probe"))" >&2
exit "$status"
