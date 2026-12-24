#!/usr/bin/env bash
# ff-linux-runtime setup: dependencies, build, data directory and a
# legitimate copy of the game APK supplied by the user.
#
# This script deliberately does NOT download the Free Fire APK from
# third-party sites: Garena only authorizes official stores, and APKs of
# dubious provenance are out of scope for this project. Instead it can
# pull your own installed copy from your own Android device over adb, or
# import APK files you already have.
set -euo pipefail

DATA_DIR="${FF_RUNTIME_DATA:-$HOME/.local/share/ff-linux-runtime}"
PACKAGE="com.dts.freefireth"
SKIP_BUILD=0
FROM_DEVICE=0
APKS=()

usage() {
    cat <<'EOF'
Usage: ./setup.sh [options] [base.apk split.apk ...]

Options:
  --from-device     Pull your installed Free Fire splits from your own
                    Android device over adb (USB debugging required).
  --package NAME    Android package for --from-device
                    (default: com.dts.freefireth; MAX: com.dts.freefiremax).
  --data-dir DIR    Data directory (default: ~/.local/share/ff-linux-runtime).
  --skip-build      Do not build the runtime.
  -h, --help        Show this help.

Without APK arguments and without --from-device, only dependencies,
the build and the data directory are set up.
EOF
}

while [ $# -gt 0 ]; do
    case "$1" in
        --from-device) FROM_DEVICE=1; shift ;;
        --package) PACKAGE="$2"; shift 2 ;;
        --data-dir) DATA_DIR="$2"; shift 2 ;;
        --skip-build) SKIP_BUILD=1; shift ;;
        -h|--help) usage; exit 0 ;;
        --) shift; while [ $# -gt 0 ]; do APKS+=("$1"); shift; done ;;
        -*) echo "unknown option: $1" >&2; usage >&2; exit 2 ;;
        *) APKS+=("$1"); shift ;;
    esac
done

log() { printf '[setup] %s\n' "$*"; }
die() { printf '[setup] error: %s\n' "$*" >&2; exit 1; }

# --- platform -------------------------------------------------------------
[ "$(uname -s)" = "Linux" ] || die "this runtime targets Linux"
ARCH="$(uname -m)"
log "Linux $ARCH"

# --- downloader -----------------------------------------------------------
DOWNLOADER=""
if command -v curl >/dev/null 2>&1; then
    DOWNLOADER="curl -fSL"
elif command -v wget >/dev/null 2>&1; then
    DOWNLOADER="wget -qO-"
else
    die "need curl or wget to fetch the Rust toolchain"
fi
log "downloader: ${DOWNLOADER%% *}"

# --- system build dependencies (best effort, apt only) --------------------
missing=()
command -v cc >/dev/null 2>&1 || missing+=(build-essential)
command -v pkg-config >/dev/null 2>&1 || missing+=(pkg-config)
if [ "${#missing[@]}" -gt 0 ]; then
    if command -v apt-get >/dev/null 2>&1; then
        log "installing system dependencies: ${missing[*]}"
        if [ "$(id -u)" -eq 0 ]; then
            apt-get update && apt-get install -y "${missing[@]}"
        elif command -v sudo >/dev/null 2>&1; then
            sudo apt-get update && sudo apt-get install -y "${missing[@]}"
        else
            die "missing ${missing[*]} and no sudo; install them manually"
        fi
    else
        die "missing build tools (${missing[*]}); install a C compiler and pkg-config"
    fi
fi

# --- Rust toolchain ---------------------------------------------------------
if ! command -v cargo >/dev/null 2>&1; then
    log "installing Rust via rustup"
    # Official rustup installer over HTTPS.
    $DOWNLOADER https://sh.rustup.rs | sh -s -- -y --profile minimal
    # shellcheck disable=SC1091
    . "$HOME/.cargo/env"
fi
log "cargo: $(cargo --version)"

# --- data directory ---------------------------------------------------------
mkdir -p "$DATA_DIR/apk" "$DATA_DIR/files"
cat > "$DATA_DIR/config.toml" <<EOF
# ff-linux-runtime configuration
data_dir = "$DATA_DIR"
package = "$PACKAGE"
EOF
log "data directory: $DATA_DIR"

# --- build ------------------------------------------------------------------
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
BIN="$SCRIPT_DIR/target/release/ff-runtime"
if [ "$SKIP_BUILD" -eq 0 ]; then
    log "building ff-runtime (release)"
    (cd "$SCRIPT_DIR" && cargo build --release -p ff-launcher)
fi

# --- obtain the game APK legitimately ---------------------------------------
verify_apk() {
    local f="$1"
    [ -f "$f" ] || die "not a file: $f"
    # ZIP magic PK\x03\x04
    local magic
    magic="$(head -c 4 "$f" | od -An -tx1 | tr -d ' \n')"
    [ "$magic" = "504b0304" ] || die "$f is not an APK/ZIP (magic $magic)"
}

if [ "$FROM_DEVICE" -eq 1 ]; then
    command -v adb >/dev/null 2>&1 || die "adb not found; install android-tools-adb"
    log "looking for $PACKAGE on your device"
    paths="$(adb shell pm path "$PACKAGE" | tr -d '\r' | sed 's/^package://')"
    [ -n "$paths" ] || die "$PACKAGE is not installed on the connected device"
    while IFS= read -r p; do
        [ -n "$p" ] || continue
        name="$(basename "$p")"
        log "pulling $name"
        adb pull "$p" "$DATA_DIR/apk/$name" >/dev/null
        APKS+=("$DATA_DIR/apk/$name")
    done <<EOF
$paths
EOF
fi

if [ "${#APKS[@]}" -gt 0 ]; then
    for apk in "${APKS[@]}"; do
        verify_apk "$apk"
        dest="$DATA_DIR/apk/$(basename "$apk")"
        if [ "$(readlink -f "$apk")" != "$(readlink -f "$dest" 2>/dev/null || echo "$dest")" ]; then
            cp "$apk" "$dest"
        fi
        log "APK ready: $dest"
    done
    if [ -x "$BIN" ]; then
        log "inspecting base APK"
        "$BIN" inspect "$DATA_DIR/apk/$(basename "${APKS[0]}")" || true
    fi
else
    log "no APK provided; later run:"
    log "  ./setup.sh --from-device        # pull your own installed copy"
    log "  ./setup.sh base.apk split.apk   # import files you already have"
fi

log "done. Binary: $BIN"
log "try: $BIN diagnose"
