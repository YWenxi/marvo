"""Repo-local Python startup customizations (auto-imported by every Python
process with this repo on PYTHONPATH — the site module imports
``sitecustomize`` at interpreter startup).

RZ2-SECURITY: keep Ray on loopback. Ray 2.53's CLI deliberately promotes
--node-ip-address 127.0.0.1/localhost to the outward-facing IP
(ray._private.services.resolve_ip_for_localhost), which makes every
training run's GCS + raylet listen on the PUBLIC interface — the entry
vector for 13+ run_shell intrusions since 2026-05 (see
.claude/skills/malware-watch/SKILL.md). This patch makes loopback mean
loopback; non-loopback arguments pass through unchanged. Verified
2026-09-08: with the identity patch, GCS binds 127.0.0.1:<port> and a full
cluster (init + remote task) works on loopback only.

Caveat: an attacker with code exec on the box can delete this file — it is
defense-in-depth, not a substitute for the host-level firewall.
"""

try:
    import ray._private.services as _ray_services

    _ray_services.resolve_ip_for_localhost = lambda host: host
except Exception:
    # Ray not installed / import side effects unavailable — never break
    # interpreter startup over a hardening patch.
    pass
