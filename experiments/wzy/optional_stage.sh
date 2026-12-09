# Run an optional external stage without losing completed core results.
run_optional_stage() {
    local marker=$1
    shift
    local rc=0
    "$@" || rc=$?
    printf '%s\n' "$rc" > "$marker"
    return 0
}
