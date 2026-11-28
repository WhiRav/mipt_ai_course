#!/bin/bash
# Install the Battlesnake bot on an Arch Linux host and put it behind HTTPS.
#
# Run it as your normal sudo user, not as root: the service runs as that same
# user, and the release lives in your home directory, so the bot never has
# root rights. Nothing here touches the firewall or DNS.
#
# The release directory comes from `sh tools/package_release.sh`. Copy it over
# by any means (USB stick, scp, rsync, file manager) and point --dist at it:
#
#   bash setup-server.sh --dist ~/snake-duels-0.1.0-c83eae8 --domain snake.whirav.ru
#
# The script is idempotent: re-running it with a newer --dist installs that
# binary, moves the `current` symlink and restarts the service. It checks the
# binary's sha256 against manifest.json, so a half-copied file from a stick is
# refused instead of deployed.
#
# It refuses to declare success. The last steps send the same requests the
# arena sends, through the public proxy, and fail if a move is not a legal
# move, if the service is not pinned to one core, or if any proxied response
# reaches the 500 ms wall.
set -euo pipefail

DOMAIN=""
DIST=""
RUN_USER=""
ROOT_DIR=""
PORT=8080
POLICY=""
CPU=""
BUDGET_MS=""
TLS="caddy"           # caddy | none
SHA256=""
ROLLBACK=""
MODE=install          # install | check | rollback | list
DRY_RUN=0
NO_UPGRADE=0
MOVE_SAMPLES=20
LOCAL_SAMPLES=10
UNIT_NAME=snake

usage() {
    sed -n '2,21p' "$0" | sed 's/^# \{0,1\}//'
    cat <<'EOF'

Options:
  --dist DIR        release directory from package_release.sh (may also be the
                    folder or stick you copied it into, or the binary itself)
  --domain NAME     public host name, for example snake.whirav.ru
  --root DIR        where to install (default ~/snake, i.e. $HOME/snake)
  --user NAME       account the bot runs as (default: you, or $SUDO_USER)
  --policy NAME     SNAKE_POLICY value; default comes from the manifest
  --port N          loopback port for the bot (default 8080)
  --cpu N           CPU to pin the bot to; default is the second core if present
  --budget-ms N     SNAKE_BUDGET_MS override; leave unset in production
  --sha256 HEX      expected binary checksum; default comes from the manifest
  --tls MODE        caddy (default) or none when TLS/HTTPS terminates elsewhere
  --samples N       proxied moves to measure at the end (default 20)
  --check-only      verify an existing installation, change nothing
  --rollback REF    repoint `current` to a release (name, sha prefix, or "prev")
  --list            list installed releases and exit
  --no-upgrade      install caddy without a full system upgrade
  --dry-run         print the plan, execute nothing
EOF
}

log() { printf '\n== %s\n' "$*"; }
die() { printf 'error: %s\n' "$*" >&2; exit 1; }

is_root() { [ "$(id -u)" = 0 ]; }
as_root() {
    if is_root; then "$@"; else sudo "$@"; fi
}
run() {
    if [ "$DRY_RUN" = 1 ]; then
        printf '   [dry-run] %s\n' "$*"
    else
        "$@"
    fi
}
run_as_root() {
    if [ "$DRY_RUN" = 1 ]; then
        if is_root; then printf '   [dry-run] %s\n' "$*"
        else printf '   [dry-run] sudo %s\n' "$*"; fi
    else
        as_root "$@"
    fi
}
# Every place this domain is used as a site address, as "file:line: text".
caddy_site_definitions() { # escaped domain
    for f in "$CADDY_DIR/Caddyfile" "$CADDY_DIR"/conf.d/*.caddy; do
        [ -f "$f" ] || continue
        grep -nE "^[[:space:]]*(https?://)?$1(:[0-9]+)?[[:space:]]*[,{]" "$f" 2>/dev/null \
            | sed "s|^|   $f:|" || true
    done
}

# Rewrite one Caddyfile so that it imports conf.d exactly once and defines the
# site exactly once; the result goes to $CADDY_TRY. Both rules get broken
# easily - a runbook step or an earlier attempt leaves a copy of the block, or
# the import line is appended twice - and Caddy then rejects the whole config
# with "ambiguous site definition" instead of serving one of them.
caddy_filter() { # file, add-import(1 for the main Caddyfile, 0 for conf.d)
    as_root awk -v re="$CADDY_RE_AWK" -v dom="$CADDY_DOM" -v add_import="$2" '
        function delta(text,   opened, closed) {
            opened = gsub(/\{/, "", text); closed = gsub(/\}/, "", text)
            return opened - closed
        }
        BEGIN { depth = 0; imports = 0 }
        {
            if (depth > 0) { depth += delta($0); print "# " $0; next }
            if ($0 ~ /^[[:space:]]*import[[:space:]].*conf\.d/) {
                imports++
                if (imports > 1) {
                    print "# setup-server.sh removed a duplicate import: " $0
                    next
                }
                print; next
            }
            if ($0 ~ ("^[[:space:]]*(https?://)?" re "(:[0-9]+)?[[:space:]]*[,{]")) {
                depth = delta($0)
                print "# setup-server.sh disabled a duplicate definition of " dom
                print "# " $0
                next
            }
            print
        }
        END { if (add_import == 1 && imports == 0) print "import conf.d/*.caddy" }
    ' "$1" | as_root tee "$CADDY_TRY" >/dev/null
}

caddy_validates() { # config
    # The redirect has to happen as root as well: a plain `> "$CADDY_LOG"`
    # would be opened by this shell, which has no write access to /etc/caddy.
    as_root sh -c 'caddy validate --config "$1" --adapter caddyfile >"$2" 2>&1' \
        sh "$1" "$CADDY_LOG"
}

need_number() {
    case "$2" in
        ''|*[!0-9]*) die "$1 must be a non-negative integer, got '$2'" ;;
    esac
}

while [ $# -gt 0 ]; do
    case "$1" in
        --dist) DIST=${2:?}; shift 2 ;;
        --domain) DOMAIN=${2:?}; shift 2 ;;
        --root) ROOT_DIR=${2:?}; shift 2 ;;
        --user) RUN_USER=${2:?}; shift 2 ;;
        --policy) POLICY=${2:?}; shift 2 ;;
        --port) PORT=${2:?}; shift 2 ;;
        --cpu) CPU=${2:?}; shift 2 ;;
        --budget-ms) BUDGET_MS=${2:?}; shift 2 ;;
        --sha256) SHA256=${2:?}; shift 2 ;;
        --tls) TLS=${2:?}; shift 2 ;;
        --samples) MOVE_SAMPLES=${2:?}; shift 2 ;;
        --check-only) MODE=check; shift ;;
        --rollback) ROLLBACK=${2:?}; MODE=rollback; shift 2 ;;
        --list) MODE=list; shift ;;
        --no-upgrade) NO_UPGRADE=1; shift ;;
        --dry-run) DRY_RUN=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) die "unknown argument: $1 (try --help)" ;;
    esac
done

# `--domain` is typed by hand and often pasted as a URL: normalise it once so
# the DNS check, the file name and the Caddy site address all agree.
if [ -n "$DOMAIN" ]; then
    DOMAIN_RAW=$DOMAIN
    DOMAIN=${DOMAIN#http://}
    DOMAIN=${DOMAIN#https://}
    DOMAIN=${DOMAIN%%/*}
    DOMAIN=$(printf '%s' "$DOMAIN" | tr '[:upper:]' '[:lower:]')
    DOMAIN=${DOMAIN%.}
    case "$DOMAIN" in
        *:443) DOMAIN=${DOMAIN%:443} ;;
        *:80) DOMAIN=${DOMAIN%:80} ;;
    esac
    case "$DOMAIN" in
        ''|*[!a-z0-9.-]*) die "invalid --domain '$DOMAIN_RAW' (want a host name like snake.whirav.ru)" ;;
    esac
    if [ "$DOMAIN" != "$DOMAIN_RAW" ]; then
        echo "   domain normalised: $DOMAIN_RAW -> $DOMAIN"
    fi
fi

need_number --port "$PORT"
need_number --samples "$MOVE_SAMPLES"
[ -z "$CPU" ] || need_number --cpu "$CPU"
[ -z "$BUDGET_MS" ] || need_number --budget-ms "$BUDGET_MS"

# Who runs the bot. `sudo bash setup-server.sh` is the normal case: the bot
# must not end up as root just because the installer needed privileges.
if [ -z "$RUN_USER" ]; then
    RUN_USER=${SUDO_USER:-$(id -un)}
fi
# Installing a root-owned bot is the failure this script exists to prevent;
# the other modes only move a symlink and can be run by whoever owns the tree.
if [ "$MODE" = install ] && [ "$RUN_USER" = root ]; then
    die "refusing to run the bot as root; pass --user <your login>"
fi
# `|| true`: getent exits 2 for an unknown name, and under `set -euo
# pipefail` that would abort the script with no message at all.
RUN_HOME=$(getent passwd "$RUN_USER" | cut -d: -f6 || true)
[ -n "$RUN_HOME" ] || die "unknown user '$RUN_USER' (does the account exist?)"
RUN_GROUP=$(id -gn "$RUN_USER" 2>/dev/null || true)
[ -n "$RUN_GROUP" ] || RUN_GROUP=$RUN_USER

# Overridable by environment only so the release logic can be tested off-target.
ROOT_DIR=${ROOT_DIR:-${SNAKE_ROOT:-$RUN_HOME/snake}}
UNIT=${SNAKE_UNIT:-/etc/systemd/system/$UNIT_NAME.service}
# Overridable only so the Caddy logic can be tested on a scratch directory.
CADDY_DIR=${CADDY_DIR:-/etc/caddy}
ROOT_DIR=$(realpath -m -- "$ROOT_DIR")

SCRIPT=$(readlink -f -- "$0")

# ------------------------------------------------------- argument validation
# Cheap and root-free on purpose: the person typing the command should learn
# about a missing argument before anything else.
[ "$MOVE_SAMPLES" -ge 1 ] || die "--samples must be at least 1"
if [ "$MODE" != list ]; then
    [ "$TLS" = caddy ] || [ "$TLS" = none ] || die "--tls must be caddy or none"
    [ -n "$DIST" ] || [ "$MODE" = check ] || [ "$MODE" = rollback ] \
        || die "--dist is required (or --check-only)"
    [ -n "$DOMAIN" ] || [ "$MODE" = check ] || [ "$MODE" = rollback ] || [ "$TLS" = none ] \
        || die "--domain is required for TLS"

    # Accept the binary itself, the release folder, or the folder/stick the
    # release was copied into: people copy directories by hand.
    if [ -n "$DIST" ]; then
        if [ -f "$DIST" ] && [ "$(basename -- "$DIST")" = snake-duels ]; then
            DIST=$(dirname -- "$DIST")
        fi
        if [ -d "$DIST" ] && [ ! -f "$DIST/snake-duels" ]; then
            FOUND=$(ls -1d -- "$DIST"/snake-duels-*/ 2>/dev/null | sed 's:/$::' || true)
            COUNT=$(printf '%s\n' "$FOUND" | grep -c . || true)
            if [ "$COUNT" = 1 ]; then
                DIST=$FOUND
            elif [ "$COUNT" -gt 1 ]; then
                printf '%s\n' "$FOUND" >&2
                die "$DIST holds several releases; pass the one you want to install"
            fi
        fi
    fi

    if [ -n "$DIST" ]; then
        log "release input"
        [ -f "$DIST/snake-duels" ] || die "$DIST/snake-duels not found"
        echo "   binary: $DIST/snake-duels"
        if [ -f "$DIST/manifest.json" ]; then
            [ -n "$SHA256" ] || SHA256=$(sed -n 's/.*"binary_sha256": *"\([0-9a-f]*\)".*/\1/p' "$DIST/manifest.json" || true)
            [ -n "$POLICY" ] || POLICY=$(sed -n 's/.*"policy": *"\([^"]*\)".*/\1/p' "$DIST/manifest.json" || true)
            echo "   manifest: policy=${POLICY:-?} sha256=${SHA256:0:16}..."
        fi
        [ -n "$SHA256" ] || die "no checksum: pass --sha256 or ship manifest.json"
        ACTUAL=$(sha256sum -- "$DIST/snake-duels" | cut -d' ' -f1)
        [ "$ACTUAL" = "$SHA256" ] || die "checksum mismatch: $ACTUAL != $SHA256
   (a truncated copy from a stick looks exactly like this)"
        echo "   checksum ok: ${SHA256:0:16}..."
    fi
fi
[ -n "$POLICY" ] || POLICY=joint-apex-late

# ---------------------------------------------------------------- preflight
log "preflight"
echo "   bot user: $RUN_USER (uid $(id -u "$RUN_USER")), group $RUN_GROUP"
echo "   install:  $ROOT_DIR"
if [ -f /etc/arch-release ]; then
    echo "   arch linux: $(cat /etc/arch-release)"
else
    echo "   warning: /etc/arch-release missing, this script expects Arch Linux"
fi

if [ "$MODE" = list ]; then
    log "installed releases"
    ls -1 "$ROOT_DIR/releases" 2>/dev/null || die "no releases under $ROOT_DIR/releases"
    printf '\n   current -> %s\n' "$(readlink -f "$ROOT_DIR/current" 2>/dev/null || echo none)"
    exit 0
fi

for required in systemctl curl install; do
    if command -v "$required" >/dev/null; then continue; fi
    [ "$DRY_RUN" = 1 ] && { echo "   warning: $required missing here; the target host needs it"; continue; }
    die "$required is required"
done

# Only the unit, the package and the proxy need privileges; the release and
# the health checks do not.
NEEDS_ROOT=0
if [ "$MODE" = install ] || [ "$MODE" = rollback ]; then NEEDS_ROOT=1; fi
if [ "$NEEDS_ROOT" = 1 ] && [ "$DRY_RUN" = 0 ] && ! is_root; then
    command -v sudo >/dev/null || die "sudo is required to install the unit and the proxy"
    # Ask for the password once, up front. Without a terminal there is nobody
    # to ask, so fail immediately instead of hanging on a prompt.
    if [ -t 0 ]; then
        sudo -v || die "sudo refused"
    else
        sudo -n -v || die "sudo needs a password and stdin is not a terminal;
   run this from a terminal, or pre-authorise with 'sudo -v'"
    fi
    echo "   sudo ok"
fi

CORES=$(nproc)
[ -n "$CPU" ] || CPU=$([ "$CORES" -ge 2 ] && echo 1 || echo 0)
[ "$CPU" -lt "$CORES" ] || die "cpu $CPU does not exist, host has $CORES cores"

if [ "$MODE" = rollback ]; then
    [ -d "$ROOT_DIR/releases" ] || die "no releases under $ROOT_DIR/releases"
    case "$ROLLBACK" in
        prev)
            CURRENT=$(readlink -f "$ROOT_DIR/current")
            # Newest release that is not the one currently serving.
            PICK=$(ls -1dt "$ROOT_DIR"/releases/*/ 2>/dev/null \
                | sed 's:/$::' | while read -r dir; do
                    [ "$dir" = "$CURRENT" ] || { echo "$dir"; break; }
                done || true)
            [ -n "$PICK" ] || die "no earlier release to roll back to"
            ;;
        /*) PICK=$ROLLBACK ;;
        *)  PICK="$ROOT_DIR/releases/$ROLLBACK"
            if [ ! -d "$PICK" ]; then
                # `|| true`: a failed ls must fall through to the error below,
                # not abort under `set -e` with no explanation.
                PICK=$(ls -1d "$ROOT_DIR"/releases/*"$ROLLBACK"* 2>/dev/null | head -1 || true)
            fi ;;
    esac
    if [ -z "${PICK:-}" ] || [ ! -d "$PICK" ]; then
        die "release '$ROLLBACK' not found (try --list)"
    fi
    log "rollback"
    run ln -sfn "$PICK" "$ROOT_DIR/current"
    run_as_root systemctl restart "$UNIT_NAME"
    echo "   current -> $PICK"
    if [ "$DRY_RUN" = 0 ]; then
        sleep 1
        systemctl is-active --quiet "$UNIT_NAME" || die "service did not come back after rollback"
        curl -fsS -m 3 "http://127.0.0.1:$PORT/" || die "bot does not answer after rollback"
        echo
    fi
    exit 0
fi

if [ "$MODE" = check ]; then
    [ -x "$ROOT_DIR/current/snake-duels" ] || die "nothing installed at $ROOT_DIR/current"
    echo "   installed: $(readlink -f "$ROOT_DIR/current")"
    if [ -r "$UNIT" ]; then
        UNIT_USER=$(sed -n 's/^User=//p' "$UNIT" | head -1 || true)
        [ "$UNIT_USER" != root ] || die "the unit runs the bot as root"
        echo "   unit:     $UNIT (User=${UNIT_USER:-?}, CPUAffinity=$(sed -n 's/^CPUAffinity=//p' "$UNIT" | head -1))"
    else
        echo "   warning: $UNIT is not readable, skipping the unit checks"
    fi
    if [ "$TLS" = caddy ] && [ -n "$DOMAIN" ]; then
        if ! command -v caddy >/dev/null; then
            echo "   caddy:    not installed"
        elif caddy validate --config "$CADDY_DIR/Caddyfile" --adapter caddyfile \
                >/tmp/snake-caddy-check.log 2>&1; then
            echo "   caddy:    config ok ($CADDY_DIR/Caddyfile)"
        else
            echo "   caddy:    config is rejected:" >&2
            sed 's/^/      /' /tmp/snake-caddy-check.log >&2
            echo "   definitions of $DOMAIN:" >&2
            caddy_site_definitions "$(printf '%s' "$DOMAIN" | sed 's/\./\\./g')" >&2
        fi
    fi
fi

# Refuse to build on top of an unrelated listener: the health check would
# pass and Caddy would proxy to somebody else's process.
if [ "$MODE" = install ] && [ "$DRY_RUN" = 0 ]; then
    OWNER_PID=$(systemctl show -p MainPID --value "$UNIT_NAME" 2>/dev/null || true)
    case "$OWNER_PID" in ''|*[!0-9]*) OWNER_PID=0 ;; esac
    if [ "$OWNER_PID" = 0 ] && ss -ltnH "sport = :$PORT" 2>/dev/null | grep -q .; then
        ss -ltnp "sport = :$PORT" >&2 || true
        die "port $PORT is already in use by another process"
    fi
    [ -w "$(dirname -- "$ROOT_DIR")" ] || [ -w "$ROOT_DIR" ] \
        || die "cannot write to $ROOT_DIR as $RUN_USER (choose --root)"
fi

if [ "$TLS" = caddy ] && [ -n "$DOMAIN" ] && [ "$MODE" = install ]; then
    # `|| true`: getent exits 2 when the name is unknown, and under
    # `set -euo pipefail` that would kill the script with no message.
    RESOLVED=$(getent hosts "$DOMAIN" | awk 'NR==1{print $1}' || true)
    if [ -z "$RESOLVED" ]; then
        if [ "$DRY_RUN" = 1 ]; then
            echo "   warning: $DOMAIN does not resolve from here; check DNS before applying"
        else
            die "$DOMAIN does not resolve; Caddy cannot issue a certificate"
        fi
    else
        echo "   $DOMAIN -> $RESOLVED"
    fi
fi

# The banner and /move checks are parsed without assuming a JSON tool exists.
json_field() { # file key
    sed -n 's/.*"'"$2"'": *"\?\([^",}]*\)"\?.*/\1/p' "$1" | head -1
}

# ------------------------------------------------------------------ packages
if [ "$MODE" = install ] && [ "$TLS" = caddy ]; then
    log "packages"
    if pacman -Q caddy >/dev/null 2>&1; then
        echo "   caddy already installed: $(pacman -Q caddy)"
    elif [ "$DRY_RUN" = 1 ]; then
        run_as_root pacman -Syu --needed --noconfirm caddy
    elif [ "$NO_UPGRADE" = 1 ]; then
        run_as_root pacman -S --needed --noconfirm caddy
    else
        # Arch does not support installing into a partially upgraded system,
        # so this performs the full upgrade the package manager expects.
        run_as_root pacman -Syu --needed --noconfirm caddy
    fi
    run_as_root systemctl enable --now caddy
fi

# -------------------------------------------------------------------- install
if [ "$MODE" = install ]; then
    log "release"
    SHORT=${SHA256:0:8}
    TARGET=$ROOT_DIR/releases/snake-duels-$SHORT
    run install -d -m 755 "$ROOT_DIR" "$ROOT_DIR/releases"
    run install -d -m 755 "$TARGET"
    if [ -f "$TARGET/snake-duels" ] \
        && [ "$(sha256sum -- "$TARGET/snake-duels" | cut -d' ' -f1)" = "$SHA256" ]; then
        echo "   binary already installed at $TARGET"
    else
        run install -m 755 -- "$DIST/snake-duels" "$TARGET/snake-duels"
    fi
    if [ -f "$DIST/manifest.json" ] && ! cmp -s -- "$DIST/manifest.json" "$TARGET/manifest.json"; then
        run install -m 644 -- "$DIST/manifest.json" "$TARGET/manifest.json"
    fi
    run ln -sfn "$TARGET" "$ROOT_DIR/current"
    echo "   current -> $TARGET (previous releases stay for --rollback)"
fi

# -------------------------------------------------------------------- systemd
if [ "$MODE" = install ]; then
    log "systemd unit"
    BUDGET_LINE=""
    if [ -n "$BUDGET_MS" ]; then BUDGET_LINE="Environment=SNAKE_BUDGET_MS=$BUDGET_MS"; fi
    render_unit() {
        cat <<EOF
[Unit]
Description=Battlesnake Duels bot
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
User=$RUN_USER
Group=$RUN_GROUP
WorkingDirectory=$ROOT_DIR
Environment=SNAKE_POLICY=$POLICY
Environment=SNAKE_BIND=127.0.0.1:$PORT
$BUDGET_LINE
ExecStart=$ROOT_DIR/current/snake-duels
Restart=always
RestartSec=1
TimeoutStopSec=5

# One search per core: pinning is what keeps the budget honest, and running as
# a normal user is what keeps a compromised bot away from root.
CPUAffinity=$CPU
MemoryMax=512M
TasksMax=64
NoNewPrivileges=yes
PrivateTmp=yes
PrivateDevices=yes
ProtectSystem=strict
# ProtectHome is deliberately unset: the release lives in this user's home,
# and ProtectSystem=strict already mounts it read-only.
ProtectKernelTunables=yes
ProtectControlGroups=yes
RestrictAddressFamilies=AF_INET AF_INET6
RestrictNamespaces=yes
LockPersonality=yes
SystemCallArchitectures=native

[Install]
WantedBy=multi-user.target
EOF
    }
    if [ "$DRY_RUN" = 1 ]; then
        echo "   [dry-run] would write $UNIT (user=$RUN_USER policy=$POLICY port=$PORT cpu=$CPU)"
        run_as_root systemctl daemon-reload
    else
        render_unit | as_root tee "$UNIT" >/dev/null
        as_root systemctl daemon-reload
        if command -v systemd-analyze >/dev/null; then
            systemd-analyze verify "$UNIT" >/dev/null 2>&1 \
                || echo "   warning: systemd-analyze verify complained about $UNIT"
        fi
    fi
    run_as_root systemctl enable "$UNIT_NAME"
    run_as_root systemctl restart "$UNIT_NAME"
fi

if [ "$DRY_RUN" = 1 ]; then
    log "dry run finished"
    echo "   nothing was changed; re-run without --dry-run to apply"
    exit 0
fi

# -------------------------------------------------------------- local health
log "local health on 127.0.0.1:$PORT"
for attempt in $(seq 1 50); do
    if curl -fsS -m 2 "http://127.0.0.1:$PORT/" -o /tmp/snake-info.json 2>/dev/null; then
        break
    fi
    if [ "$attempt" = 50 ]; then
        as_root journalctl -u "$UNIT_NAME" -n 30 --no-pager >&2 || true
        die "bot did not answer on 127.0.0.1:$PORT"
    fi
    sleep 0.2
done
cat /tmp/snake-info.json; echo
[ "$(json_field /tmp/snake-info.json apiversion)" = "1" ] || die "banner has no apiversion 1"
echo "   apiversion ok, version $(json_field /tmp/snake-info.json version)"

# A body with distinct segments, the way the arena sends it.
MOVE_PAYLOAD='{"game":{"id":"setup-smoke","timeout":500,"ruleset":{"name":"standard","settings":{"hazardDamagePerTurn":15}}},"turn":1,"board":{"width":11,"height":11,"food":[{"x":5,"y":5}],"hazards":[],"snakes":[{"id":"you","health":100,"body":[{"x":1,"y":1},{"x":0,"y":1},{"x":0,"y":0}]},{"id":"rival","health":100,"body":[{"x":9,"y":9},{"x":9,"y":10},{"x":10,"y":10}]}]},"you":{"id":"you","latency":"0"}}'
MOVE=$(curl -fsS -m 5 -X POST "http://127.0.0.1:$PORT/move" -H 'Content-Type: application/json' -d "$MOVE_PAYLOAD")
echo "   move: $MOVE"
case "$MOVE" in
    *'"move":"up"'*|*'"move":"down"'*|*'"move":"left"'*|*'"move":"right"'*) ;;
    *) die "unexpected /move answer: $MOVE" ;;
esac

# The pin is what makes the budget meaningful: an unpinned process shares a
# core with the proxy and the search loses its deadline.
MAIN_PID=$(systemctl show -p MainPID --value "$UNIT_NAME" 2>/dev/null || echo 0)
systemctl is-active --quiet "$UNIT_NAME" || die "service $UNIT_NAME is not active"
case "$MAIN_PID" in ''|*[!0-9]*) MAIN_PID=0 ;; esac
if [ "$MAIN_PID" != 0 ] && command -v taskset >/dev/null; then
    AFFINITY=$(taskset -pc "$MAIN_PID" | sed 's/.*: //')
    [ "$AFFINITY" = "$CPU" ] || die "bot pid $MAIN_PID runs on cpu '$AFFINITY', expected '$CPU'"
    echo "   pid $MAIN_PID pinned to cpu $AFFINITY"
fi

# One keepalive connection, N bodies: closest local stand-in for the arena.
sample() { # url label count out
    local url=$1 label=$2 count=$3 out=$4
    local args=(-sS -m 8 -X POST -H 'Content-Type: application/json' -d "$MOVE_PAYLOAD" -w '%{time_total}\n')
    local i
    for i in $(seq 1 "$count"); do args+=(-o /dev/null "$url"); done
    : > "$out"
    curl "${args[@]}" > "$out" 2>/dev/null || die "$label: request failed"
    sort -n "$out" | awk -v label="$label" '
        {v[NR]=$1}
        END{
            if (NR == 0) { printf "   %s: no samples\n", label; exit 1 }
            p50=v[int(NR*0.5)+1]; max=v[NR];
            printf "   %-18s p50 %.3f s, max %.3f s over %d requests\n", label, p50, max, NR;
            if (max >= 0.5) { print "   FAIL: a response reached the 500 ms wall"; exit 1 }
            if (max >= 0.4) { print "   warning: max is close to the wall; consider --budget-ms 150" }
        }'
}

log "local latency (loopback, no proxy)"
sample "http://127.0.0.1:$PORT/move" "loopback" "$LOCAL_SAMPLES" /tmp/snake-local.txt \
    || die "loopback latency check failed"

# ---------------------------------------------------------------------- tls
configure_caddy() { # domain
    local domain=$1 site main stamp f
    site=$CADDY_DIR/conf.d/$1.caddy
    main=$CADDY_DIR/Caddyfile
    CADDY_DOM=$1
    # grep wants one backslash before a dot, awk -v eats one, so double it.
    CADDY_RE=$(printf '%s' "$1" | sed 's/\./\\./g')
    CADDY_RE_AWK=${CADDY_RE//\\/\\\\}
    CADDY_TRY=$CADDY_DIR/.Caddyfile.try
    CADDY_LOG=/tmp/snake-caddy-validate.log
    stamp=$(date +%Y%m%d-%H%M%S)
    BACKUPS=""

    # Backups live outside conf.d on purpose: the packaged Caddyfile imports
    # `conf.d/*`, so a `.bak` left there would be imported and would define the
    # site a second time - the very error this function removes.
    BACKUP_DIR=$CADDY_DIR/disabled
    backup_file() {
        as_root install -d -m 700 "$BACKUP_DIR"
        as_root cp -a "$1" "$BACKUP_DIR/$(basename -- "$1").$stamp"
        BACKUPS="$BACKUPS $1"
    }
    restore_backups() {
        local f
        for f in $BACKUPS; do
            as_root mv -f "$BACKUP_DIR/$(basename -- "$f").$stamp" "$f"
        done
        echo "   restored:${BACKUPS}" >&2
    }

    as_root install -d -m 755 "$CADDY_DIR" "$CADDY_DIR/conf.d"

    # Our block lives in its own file, so a re-run overwrites it instead of
    # stacking a second definition of the same site.
    cat <<EOF | as_root tee "$site" >/dev/null
$domain {
    reverse_proxy 127.0.0.1:$PORT {
        transport http {
            keepalive 30s
            response_header_timeout 2s
        }
    }
    encode zstd gzip
}
EOF
    echo "   site:     $site"

    # A copy of this site under another name conflicts exactly as well.
    for f in "$CADDY_DIR"/conf.d/*; do
        [ -f "$f" ] || continue
        [ "$f" = "$site" ] && continue
        grep -qE "^[[:space:]]*(https?://)?$CADDY_RE(:[0-9]+)?[[:space:]]*[,{]" "$f" 2>/dev/null || continue
        backup_file "$f"
        caddy_filter "$f" 0
        as_root mv -f "$CADDY_TRY" "$f"
        echo "   disabled the duplicate definition in $f (backup kept)"
    done

    if [ ! -f "$main" ]; then
        printf 'import conf.d/*.caddy\n' | as_root tee "$main" >/dev/null
        echo "   created $main"
    else
        backup_file "$main"
        caddy_filter "$main" 1
        if cmp -s "$main" "$CADDY_TRY"; then
            as_root rm -f "$CADDY_TRY"
            echo "   $main already imports conf.d once and defines $domain once"
        else
            as_root mv -f "$CADDY_TRY" "$main"
            echo "   $main rebuilt (backup: $main.bak.$stamp)"
        fi
    fi

    if ! caddy_validates "$main"; then
        as_root cat "$CADDY_LOG" >&2 || true
        echo "   definitions of $domain:" >&2
        caddy_site_definitions "$CADDY_RE" >&2
        restore_backups
        die "caddy rejects $main; nothing was reloaded"
    fi
    as_root rm -f "$CADDY_LOG"
    if ! as_root systemctl reload caddy 2>/dev/null; then
        as_root systemctl restart caddy \
            || die "caddy did not reload; check 'systemctl status caddy'"
    fi
}

# Only install writes the proxy: --check-only configures nothing, it just
# reported the state of the config above.
if [ "$TLS" = caddy ] && [ -n "$DOMAIN" ] && [ "$MODE" = install ]; then
    log "caddy for $DOMAIN"
    configure_caddy "$DOMAIN"

    log "public HTTPS on https://$DOMAIN"
    for attempt in $(seq 1 40); do
        if curl -fsS -m 8 "https://$DOMAIN/" -o /tmp/snake-public.json 2>/dev/null; then
            break
        fi
        if [ "$attempt" = 40 ]; then
            as_root journalctl -u caddy -n 30 --no-pager >&2 || true
            die "https://$DOMAIN/ did not answer; certificate issuance usually means DNS or port 80/443"
        fi
        sleep 2
    done
    cat /tmp/snake-public.json; echo
    [ "$(json_field /tmp/snake-public.json apiversion)" = "1" ] \
        || die "the public banner is not our bot (check the Caddy site and DNS)"
    PUBLIC_MOVE=$(curl -fsS -m 8 -X POST "https://$DOMAIN/move" -H 'Content-Type: application/json' -d "$MOVE_PAYLOAD")
    echo "   public move: $PUBLIC_MOVE"
    case "$PUBLIC_MOVE" in
        *'"move"'*) ;;
        *) die "public /move did not return a move: $PUBLIC_MOVE" ;;
    esac

    log "proxied latency over $MOVE_SAMPLES moves"
    sample "https://$DOMAIN/move" "https+proxy" "$MOVE_SAMPLES" /tmp/snake-latency.txt \
        || die "proxied latency check failed - lower the budget and re-run"
fi

# ------------------------------------------------------------------- summary
log "installed"
echo "   release   $(readlink -f "$ROOT_DIR/current")"
echo "   policy    $POLICY"
echo "   user      $RUN_USER (uid $(id -u "$RUN_USER"))"
echo "   unit      $UNIT"
echo "   service   systemctl status $UNIT_NAME --no-pager"
echo "   logs      journalctl -u $UNIT_NAME -f"
echo "   restart   sudo systemctl restart $UNIT_NAME"
if [ "$TLS" = caddy ] && [ -n "$DOMAIN" ]; then
    echo "   public    https://$DOMAIN/"
    echo "   proxy log journalctl -u caddy -f"
else
    echo "   tls       not configured here; the arena needs HTTPS, so put this"
    echo "             behind your own proxy or re-run with --domain"
fi
cat <<EOF

Next steps, in this order:
  1. Register https://${DOMAIN:-<host>} on play.battlesnake.com and let the arena
     call GET /, POST /start, POST /move, POST /end.
  2. Play Duels (Standard 11x11) against the four course references:
        novice     25fb8ade-c6db-40e5-ba50-6827fac1549c
        apprentice 99768fce-10ea-4529-bb33-09e59f936a32
        journeyman d53a9228-e6da-4b17-b362-a5c27f7b95ef
        expert     96f71577-d275-4d92-b11a-c457e2eeada4
  3. Keep the game links: the replay analysis tooling lives in the project's
     working repository, not in this package.

Rollback:
  bash $SCRIPT --list
  bash $SCRIPT --rollback prev                 # newest release that is not current
  bash $SCRIPT --rollback snake-duels-<sha8>   # or one exact release
  sudo systemctl restart $UNIT_NAME            # after editing Environment= by hand
EOF
