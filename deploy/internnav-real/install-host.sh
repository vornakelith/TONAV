#!/usr/bin/env bash
# Install only the Docker/GPU prerequisites on Ubuntu 22.04.
set -euo pipefail
[[ $EUID == 0 ]] || { echo 'Run with sudo in a local terminal.' >&2; exit 1; }
if [[ -n ${INTERNNAV_PROXY_CONFIG:-} ]]; then
    eval "$(/usr/bin/python3 - "$INTERNNAV_PROXY_CONFIG" <<'PY'
import json, shlex, sys
for key, value in json.load(open(sys.argv[1])).items():
    if key.lower() in ('http_proxy', 'https_proxy', 'all_proxy', 'no_proxy'):
        print(f'export {key}={shlex.quote(value)}')
PY
)"
fi
source /etc/os-release
[[ $ID == ubuntu && $VERSION_ID == 22.04 ]] || { echo 'Requires Ubuntu 22.04' >&2; exit 1; }
apt-get update
apt-get -o DPkg::Lock::Timeout=600 install -y ca-certificates curl gnupg
install -m 0755 -d /etc/apt/keyrings
curl -fsSL --connect-timeout 15 --max-time 120 --retry 3 https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
chmod a+r /etc/apt/keyrings/docker.asc
printf 'deb [arch=%s signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/ubuntu jammy stable\n' "$(dpkg --print-architecture)" > /etc/apt/sources.list.d/docker.list
curl -fsSL --connect-timeout 15 --max-time 120 --retry 3 https://nvidia.github.io/libnvidia-container/gpgkey | gpg --dearmor --yes -o /etc/apt/keyrings/nvidia-container-toolkit.gpg
curl -fsSL --connect-timeout 15 --max-time 120 --retry 3 https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | sed 's#deb https://#deb [signed-by=/etc/apt/keyrings/nvidia-container-toolkit.gpg] https://#g' > /etc/apt/sources.list.d/nvidia-container-toolkit.list
apt-get update
apt-get -o DPkg::Lock::Timeout=600 install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin nvidia-container-toolkit
if [[ -f /etc/docker/daemon.json ]]; then
    cp -a /etc/docker/daemon.json "/etc/docker/daemon.json.internnav-backup.$(date +%Y%m%d%H%M%S)"
fi
nvidia-ctk runtime configure --runtime=docker
if [[ -n ${INTERNNAV_PROXY_CONFIG:-} ]]; then
    /usr/bin/python3 - "$INTERNNAV_PROXY_CONFIG" <<'PY'
import json, sys
from pathlib import Path
data=json.load(open(sys.argv[1]))
folder=Path('/etc/systemd/system/docker.service.d')
folder.mkdir(parents=True,exist_ok=True)
lines=['[Service]']
for key in ('HTTP_PROXY','HTTPS_PROXY','NO_PROXY'):
    value=data.get(key,data.get(key.lower(),''))
    if value:
        value=value.replace('%','%%').replace('\\','\\\\').replace('"','\\"')
        lines.append(f'Environment="{key}={value}"')
(folder/'10-internnav-proxy.conf').write_text('\n'.join(lines)+'\n')
PY
    systemctl daemon-reload
fi
systemctl enable --now docker
systemctl restart docker
docker version
docker run --rm --gpus all ubuntu:22.04 nvidia-smi
echo 'Host prerequisites installed. Docker commands can be run with sudo.'
