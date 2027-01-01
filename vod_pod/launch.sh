#!/usr/bin/env bash
# Run from the Ubuntu workstation. No data leaves it in setup mode.
set -euo pipefail
umask 077
action=${1:-setup}
host=${2:?Pass the pod public IP as the second argument}
port=${3:?Pass the public TCP port mapped to 22}
rev=${4:?Pass a pinned source revision}
[[ "$action" =~ ^(setup|run)$ && "$host" =~ ^[0-9A-Za-z][A-Za-z0-9.-]*$ && "$port" =~ ^[0-9]{1,5}$ && "$rev" =~ ^[0-9a-f]{40}$ ]] || exit 2
SSD=/mnt/3D10B36523559581
JOB=/workspace/vod-r2
remote="root@$host"
src="$JOB/code-$rev"
dir=$(mktemp -d /tmp/vod-r2.XXXXXXXX)
key=()
if [[ -n "${POD_KEY:-}" ]]; then key=(-o IdentitiesOnly=yes -i "$POD_KEY"); fi
conn=(ssh -p "$port" -o ConnectTimeout=20 -o ServerAliveInterval=30 -o ServerAliveCountMax=6 -S "$dir/socket" "${key[@]}")
finish() {
    "${conn[@]}" -O exit "$remote" 2>/dev/null || true
    rm -f -- "$dir"/{paths,manifest.json,files.py}
    rmdir "$dir" 2>/dev/null || true
}
trap finish EXIT
if [[ $action == run ]]; then
    mountpoint -q "$SSD" || { echo "SSD1 is not mounted"; exit 1; }
    echo "Use only a host specifically permitted by your VoD authorization."
    echo "Checking the radar5 transfer list. No files have been uploaded."
    curl -fsSL --retry 4 "https://raw.githubusercontent.com/Gianluca3103/Thesis---1/$rev/vod_pod/files.py" -o "$dir/files.py"
    python3 -u "$dir/files.py" list "$dir"
fi
"${conn[@]}" -MNf "$remote"
"${conn[@]}" "$remote" "set -eu; umask 077; mkdir -p $JOB; if [ ! -e $src/.complete ]; then
    curl -fsSL --retry 4 https://codeload.github.com/Gianluca3103/Thesis---1/tar.gz/$rev -o $JOB/$rev.tar.gz
    mkdir -p $src
    tar -xzf $JOB/$rev.tar.gz --strip-components=1 -C $src
    touch $src/.complete
fi
bash $src/vod_pod/pod.sh setup"
if [[ $action == setup ]]; then exit 0; fi
echo "Transferring the private allowlist to $remote via SSH"
"${conn[@]}" "$remote" "umask 077; mkdir -p $JOB/ssd1"
if command -v rsync >/dev/null; then
    rs=(rsync -e "ssh -p $port -S $dir/socket" --partial-dir=.rsync-partial --checksum --times --no-perms)
    "${rs[@]}" --copy-links --files-from="$dir/paths" --info=progress2 --compress "$SSD/" "$remote:$JOB/ssd1/"
    "${rs[@]}" "$dir/manifest.json" "$remote:$JOB/"
else
    echo "No local rsync. Streaming the same allowlist over SSH. Interrupted transfers restart."
    tar -C "$SSD" --no-recursion --dereference --checkpoint=10000 --checkpoint-action=dot \
        -czf - --verbatim-files-from -T "$dir/paths" |
        "${conn[@]}" "$remote" "umask 077; tar -xzf - --no-same-owner --no-same-permissions -C $JOB/ssd1"
    "${conn[@]}" "$remote" "umask 077; cat > $JOB/manifest.json" < "$dir/manifest.json"
fi
"${conn[@]}" "$remote" "bash $src/vod_pod/pod.sh start"
echo "The job is detached. Press Ctrl+C to stop watching."
"${conn[@]}" "$remote" "tail --pid=\$(cat $JOB/training.pid) -n 25 -F $JOB/training.log"
