# Sourced after setting stage_exit_marker and stage_end_marker to absolute paths.
trap 'exit 143' TERM
trap 'exit 130' INT
trap 'stage_rc=$?; printf "%s\n" "$stage_rc" > "$stage_exit_marker"; date -Is > "$stage_end_marker"' EXIT
