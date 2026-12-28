#!/bin/bash
# Look for bytes with which something does not hold: all targets in turns, for so many hours on so many cores.
#
#   fuzz/run.sh HOURS CORES [TARGET..]
#
# It brings along what is missing: nightly Rust and cargo-fuzz. A C compiler has to be there, and with clang the
# sanitizer also sees what the engines in C do. Everything that a run leaves is in fuzz/found, or in the folder $FOUND:
#
#   finds/TARGET/    a file for each find. `fuzz/README.md` says what to do with them
#   corpus/TARGET/   the cases that reach other lines than those before. The next run in this folder goes on with them
#   logs/            what libFuzzer has said, and `summary.txt`, which has a line for each turn
#
# The variables TURN (seconds that a target gets at once, 900) and MEMORY (megabytes for each process, 4000) change how
# it works. The result is 1 if there is a find, and Ctrl-C ends a run early.
set -euo pipefail

if [ $# -lt 2 ]; then
    sed -n 's/^#$//p; s/^# //p' "$0"
    exit 2
fi
HOURS=$1 CORES=$2
shift 2
HERE=$(cd "$(dirname "$0")" && pwd)
FOUND=${FOUND:-$HERE/found}
MEMORY=${MEMORY:-4000}
mkdir -p "$FOUND"/{finds,corpus,logs}
FOUND=$(cd "$FOUND" && pwd)
mapfile -t KNOWN < <(sed -n 's/^    ("\([a-z0-9_]*\)", .*/\1/p' "$HERE/checks/src/lib.rs")
TARGETS=("$@")
[ $# -gt 0 ] || TARGETS=("${KNOWN[@]}")
for target in "${TARGETS[@]}"; do
    [[ " ${KNOWN[*]} " == *" $target "* ]] || { echo "there is no target $target, only ${KNOWN[*]}" >&2; exit 2; }
done

# ---- the tools ----

export PATH="$PATH:${CARGO_HOME:-$HOME/.cargo}/bin:$FOUND/tools/bin"
if ! command -v rustup > /dev/null; then
    export CARGO_HOME=$FOUND/tools RUSTUP_HOME=$FOUND/tools/rustup
    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --no-modify-path --profile minimal
    export PATH="$CARGO_HOME/bin:$PATH"
fi
rustup run nightly rustc --version > /dev/null 2>&1 || rustup toolchain install nightly --profile minimal
cargo +nightly fuzz --version > /dev/null 2>&1 || cargo +nightly install cargo-fuzz --locked --root "$FOUND/tools"
if command -v clang > /dev/null; then
    export CC=clang CFLAGS="${CFLAGS:+$CFLAGS }-fsanitize=address -fno-omit-frame-pointer"
fi

# Optimized, but with overflow checks and debug assertions.
export CARGO_TARGET_DIR=${CARGO_TARGET_DIR:-$HERE/target} CARGO_PROFILE_RELEASE_DEBUG=line-tables-only
cargo +nightly fuzz build --fuzz-dir "$HERE" --release --debug-assertions --sanitizer address all
HOST=$(rustc +nightly -vV | sed -n 's/^host: //p')
# Somebody can build another one meanwhile.
cp "$CARGO_TARGET_DIR/$HOST/release/all" "$FOUND/program"

# ---- the turns ----

END=$(($(date +%s) + $(awk -v hours="$HOURS" 'BEGIN { print int(3600 * hours) }')))
# Everybody has a turn at least once, also in a short run.
TURN=${TURN:-900}
SHARE=$(((END - $(date +%s)) * CORES / ${#TARGETS[@]}))
[ "$SHARE" -ge "$TURN" ] || TURN=$((SHARE > 10 ? SHARE : 10))

fuzz() { # fuzz TARGET FOLDER.. OPTION..: runs libFuzzer, and is false after a find
    local process result=0
    TORCHFITS_TARGET=$1 "$FOUND/program" "${@:2}" -rss_limit_mb="$MEMORY" -malloc_limit_mb="$MEMORY" -timeout=60 \
        -report_slow_units=60 -dict="$HERE/fits.dict" -print_final_stats=1 &
    process=$!
    wait $process || result=$?
    # What it had no time to delete.
    rm -f {/dev/shm,"${TMPDIR:-/tmp}"}/torchfits-checks-$process-*
    return $result
}

ulimit -c 0
export ASAN_OPTIONS=${ASAN_OPTIONS:-allocator_may_return_null=1}
# Not every container lets one process look into another one, as the search for lost memory does.
if ! fuzz cards -runs=100 > "$FOUND/logs/start.log" 2>&1; then
    ASAN_OPTIONS+=:detect_leaks=0
    fuzz cards -runs=100 > "$FOUND/logs/start.log" 2>&1 || { tail "$FOUND/logs/start.log" >&2; exit 2; }
fi

turn() { # turn TARGET NUMBER: lets a target run until its time is over, and once more after each find
    local target=$1 log=$FOUND/logs/$1-$2.log corpus=$FOUND/corpus/$1 finds=$FOUND/finds/$1
    local stop last before
    stop=$(($(date +%s) + TURN))
    [ $stop -le "$END" ] || stop=$END
    mkdir -p "$corpus" "$finds"
    before=$(find "$finds" -type f | wc -l)
    : > "$log"
    for _ in {1..20}; do
        last=$((stop - $(date +%s)))
        [ $last -gt 0 ] || break
        fuzz "$target" "$corpus" "$HERE/corpus/$target" -artifact_prefix="$finds/" -max_total_time=$last \
            -max_len=20000 -len_control=50 >> "$log" 2>&1 && break
    done
    printf '%s %-18s %9s cases, %6s in the corpus, %s, %s new finds\n' "$(date '+%F %T')" "$target" \
        "$(awk '/number_of_executed_units/ { sum += $2 } END { print sum + 0 }' "$log")" "$(find "$corpus" -type f | wc -l)" \
        "$(grep -o 'cov: [0-9]*' "$log" | tail -1)" "$(($(find "$finds" -type f | wc -l) - before))" |
        tee -a "$FOUND/logs/summary.txt"
}

work() { # takes one turn after the other
    local number
    while [ "$(date +%s)" -lt "$END" ]; do
        number=$(flock "$FOUND/number" sh -c 'read -r n < "$1"; echo $((n + 1)) > "$1"; echo "$n"' - "$FOUND/number")
        turn "${TARGETS[number % ${#TARGETS[@]}]}" "$number"
    done
}

shrink() { # shrink TARGET: leaves out the cases that reach nothing new, because others reach it as well
    local corpus=$FOUND/corpus/$1
    rm -rf "$corpus.new" && mkdir -p "$corpus" "$corpus.new"
    if fuzz "$1" -merge=1 "$corpus.new" "$corpus" >> "$FOUND/logs/$1-merge.log" 2>&1; then
        rm -rf "$corpus" && mv "$corpus.new" "$corpus"
    fi
}

echo 0 > "$FOUND/number"
trap 'trap - INT TERM; kill 0' INT TERM
for ((core = 0; core < CORES; core++)); do
    work &
done
wait
for target in "${TARGETS[@]}"; do
    while [ "$(jobs -rp | wc -l)" -ge "$CORES" ]; do wait -n || true; done
    shrink "$target" &
done
wait
rm -f "$FOUND/number" "$FOUND/program"
if [ -n "$(find "$FOUND/finds" -type f)" ]; then
    echo "there are finds:" && find "$FOUND/finds" -type f
    exit 1
fi
echo "nothing was found"
