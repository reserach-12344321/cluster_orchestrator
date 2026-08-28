#!/usr/bin/env bash
# Stand up a single-node SLURM cluster on THIS machine, which is what the integration tests in this
# directory run against. One node ("localhost") with a gpu:1 GRES, and two partitions sharing it:
# "debug", the default, with no time limit, and "short", capped at 10 minutes so the suite can
# exercise checkpointing driven by a wall-time limit.
#
# Run once:  sudo bash cluster_orchestrator/test/setup_local_slurm.sh
# Idempotent: safe to re-run (rewrites config, restarts daemons).
#
# It reads the node's real cpu/memory/gpu out of the machine it runs on, so there is nothing to edit.
# Debian/Ubuntu only: it installs slurm-wlm and munge with apt.
#
# The tests reach this SLURM over `ssh localhost`, exactly as they would a real cluster, so you also
# need an sshd you can key into as yourself. LocalSlurmTest skips rather than fails when either half
# is missing.
set -euo pipefail

[ "$(id -u)" -eq 0 ] || { echo "ERROR: run as root:  sudo bash $0"; exit 1; }

echo "== installing slurm + munge =="
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y slurm-wlm slurmctld slurmd slurm-client munge

echo "== munge key + service =="
if [ ! -s /etc/munge/munge.key ]; then
    if command -v mungekey >/dev/null; then
        mungekey --create --keyfile /etc/munge/munge.key
    else
        dd if=/dev/urandom bs=1 count=1024 of=/etc/munge/munge.key status=none
    fi
fi
chown munge:munge /etc/munge/munge.key
chmod 400 /etc/munge/munge.key
systemctl enable munge >/dev/null 2>&1 || true
systemctl restart munge

echo "== detect node resources =="
CPUS=$(nproc)
SOCKETS=$(lscpu | awk -F: '/^Socket\(s\):/{gsub(/ /,"",$2); print $2}')
CORES=$(lscpu | awk -F: '/^Core\(s\) per socket:/{gsub(/ /,"",$2); print $2}')
THREADS=$(lscpu | awk -F: '/^Thread\(s\) per core:/{gsub(/ /,"",$2); print $2}')
MEM_TOTAL=$(awk '/MemTotal/{print int($2/1024)}' /proc/meminfo)
REALMEM=$(( MEM_TOTAL - 16000 ))                 # below actual so the node isn't marked Low-RealMemory
GPU_DEV=$(ls /dev/nvidia[0-9]* 2>/dev/null | head -1)
echo "  CPUs=$CPUS Sockets=$SOCKETS Cores=$CORES Threads=$THREADS RealMemory=${REALMEM}MB GPU=$GPU_DEV"

echo "== write /etc/slurm/slurm.conf + gres.conf =="
mkdir -p /etc/slurm
cat > /etc/slurm/slurm.conf <<EOF
ClusterName=localdev
SlurmctldHost=localhost
SlurmUser=slurm
AuthType=auth/munge
StateSaveLocation=/var/spool/slurmctld
SlurmdSpoolDir=/var/spool/slurmd
SlurmctldPidFile=/run/slurmctld/slurmctld.pid
SlurmdPidFile=/run/slurm/slurmd.pid
SlurmctldLogFile=/var/log/slurm/slurmctld.log
SlurmdLogFile=/var/log/slurm/slurmd.log
ProctrackType=proctrack/linuxproc
TaskPlugin=task/none
ReturnToService=2
SchedulerType=sched/backfill
# Dispatch promptly on this idle single-node dev cluster: the default bf_interval=30 makes a job wait
# up to ~30s to start even with cores free, which dominates the orchestrator test suite's runtime.
SchedulerParameters=bf_interval=2,bf_resolution=1
SelectType=select/cons_tres
SelectTypeParameters=CR_Core
GresTypes=gpu
MpiDefault=none
NodeName=localhost NodeAddr=127.0.0.1 CPUs=$CPUS Sockets=$SOCKETS CoresPerSocket=$CORES ThreadsPerCore=$THREADS RealMemory=$REALMEM Gres=gpu:1 State=UNKNOWN
PartitionName=debug Nodes=localhost Default=YES MaxTime=INFINITE State=UP
PartitionName=short Nodes=localhost MaxTime=00:10:00 State=UP
EOF
echo "NodeName=localhost Name=gpu File=$GPU_DEV" > /etc/slurm/gres.conf

echo "== spool/log dirs (owned by SlurmUser) =="
mkdir -p /var/spool/slurmctld /var/spool/slurmd /var/log/slurm
chown -R slurm:slurm /var/spool/slurmctld /var/log/slurm
chmod 755 /var/spool/slurmd

echo "== start daemons =="
systemctl enable slurmctld slurmd >/dev/null 2>&1 || true
systemctl restart slurmctld || true; sleep 2
systemctl restart slurmd     || true; sleep 3
scontrol update nodename=localhost state=resume 2>/dev/null || true
sleep 1

echo "== health check =="
ok=1
for svc in munge slurmctld slurmd; do
    if systemctl is-active --quiet "$svc"; then echo "  $svc: active"; else echo "  $svc: NOT ACTIVE"; ok=0; fi
done
echo "----- sinfo -----"; sinfo || ok=0
echo "----- node -----";  scontrol show node localhost 2>/dev/null | grep -oE "State=[^ ]+|Gres=[^ ]+|CPUTot=[0-9]+|RealMemory=[0-9]+" || true

if [ "$ok" -ne 1 ]; then
    echo; echo "!! something is not healthy -- recent logs:"
    journalctl -u slurmctld -n 15 --no-pager 2>/dev/null || true
    journalctl -u slurmd -n 15 --no-pager 2>/dev/null || true
    tail -n 15 /var/log/slurm/slurmctld.log 2>/dev/null || true
    exit 1
fi

echo
echo "DONE. Verify as your normal user (not root):"
echo "    sinfo"
echo "    srun -p debug --gres=gpu:1 nvidia-smi -L"
