"""
Strict Egress Network Firewall and Domain Whitelist Enforcer.
Feature 70: Air-gap network firewall validating all outbound HTTP/WebSocket requests,
blocking unauthorized external endpoints and SSRF cloud metadata exfiltration vectors.
"""

from __future__ import annotations

import ipaddress
import logging
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Set
from urllib.parse import urlparse

logger = logging.getLogger("krone.security.egress_firewall")


@dataclass
class FirewallDecision:
    allowed: bool
    url: str
    host: str
    port: int
    reason: str
    rule_matched: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class FirewallStats:
    total_checks: int
    allowed_count: int
    blocked_count: int
    blocked_history: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_checks": self.total_checks,
            "allowed_count": self.allowed_count,
            "blocked_count": self.blocked_count,
            "blocked_history": self.blocked_history[-20:],
        }


class EgressNetworkFirewall:
    """
    Enforces air-gapped egress traffic policies, ensuring autonomous agents
    never transmit data to arbitrary external domains or cloud metadata IP ranges.
    """

    DEFAULT_ALLOWED_DOMAINS: Set[str] = {
        "localhost",
        "127.0.0.1",
        "::1",
        "api.groq.com",
        "api.openai.com",
        "api.anthropic.com",
        "generativelanguage.googleapis.com",
        "huggingface.co",
        "crates.io",
        "pypi.org",
    }

    # Prohibited SSRF destinations
    PROHIBITED_METADATA_IPS: Set[str] = {
        "169.254.169.254",          # AWS / GCP / Azure metadata endpoint
        "metadata.google.internal", # GCP internal metadata
        "100.100.100.200",          # Alibaba Cloud metadata
    }

    def __init__(self, airgap_mode: bool = False) -> None:
        self.airgap_mode = airgap_mode
        self._whitelisted_domains = set(self.DEFAULT_ALLOWED_DOMAINS)
        self._total_checks = 0
        self._allowed_count = 0
        self._blocked_count = 0
        self._blocked_history: List[str] = []

    def is_private_ip(self, host: str) -> bool:
        """Determines if host is within RFC 1918 LAN ranges."""
        try:
            ip = ipaddress.ip_address(host)
            return ip.is_private or ip.is_loopback
        except ValueError:
            return False

    def validate_url(self, url: str) -> FirewallDecision:
        """
        Validates target URL against SSRF filters, loopback policies,
        and approved domain whitelists.
        """
        self._total_checks += 1
        try:
            parsed = urlparse(url)
            host = (parsed.hostname or "").lower()
            port = parsed.port or (443 if parsed.scheme == "https" else 80)
        except Exception as e:
            self._blocked_count += 1
            self._blocked_history.append(f"malformed: {url}")
            return FirewallDecision(
                allowed=False,
                url=url,
                host="",
                port=0,
                reason=f"Malformed URL: {e}",
                rule_matched="URL_PARSE_ERROR",
            )

        # 1. SSRF Metadata Guard
        if host in self.PROHIBITED_METADATA_IPS:
            self._blocked_count += 1
            self._blocked_history.append(f"ssrf: {host}")
            logger.critical("Blocked SSRF metadata exfiltration attempt to %s", host)
            return FirewallDecision(
                allowed=False,
                url=url,
                host=host,
                port=port,
                reason=f"Prohibited cloud metadata endpoint '{host}' (SSRF defense)",
                rule_matched="SSRF_METADATA_BLOCK",
            )

        # 2. Airgap Mode: only local loopback permitted
        if self.airgap_mode:
            if host in ("localhost", "127.0.0.1", "::1"):
                self._allowed_count += 1
                return FirewallDecision(
                    allowed=True,
                    url=url,
                    host=host,
                    port=port,
                    reason="Permitted local loopback under Airgap mode",
                    rule_matched="AIRGAP_LOOPBACK_ALLOW",
                )
            else:
                self._blocked_count += 1
                self._blocked_history.append(f"airgap: {host}")
                return FirewallDecision(
                    allowed=False,
                    url=url,
                    host=host,
                    port=port,
                    reason=f"Outbound connection to '{host}' blocked under strict Airgap mode",
                    rule_matched="AIRGAP_RESTRICTION",
                )

        # 3. LAN P2P Swarm Allowance
        if self.is_private_ip(host):
            self._allowed_count += 1
            return FirewallDecision(
                allowed=True,
                url=url,
                host=host,
                port=port,
                reason="Permitted private network LAN communication",
                rule_matched="LAN_PRIVATE_IP_ALLOW",
            )

        # 4. Whitelisted Domain Check
        if host in self._whitelisted_domains:
            self._allowed_count += 1
            return FirewallDecision(
                allowed=True,
                url=url,
                host=host,
                port=port,
                reason=f"Host '{host}' is in approved domain whitelist",
                rule_matched="DOMAIN_WHITELIST_ALLOW",
            )

        # Check subdomains (e.g. *.huggingface.co)
        for allowed in self._whitelisted_domains:
            if host.endswith("." + allowed):
                self._allowed_count += 1
                return FirewallDecision(
                    allowed=True,
                    url=url,
                    host=host,
                    port=port,
                    reason=f"Host '{host}' matches subdomain pattern for '{allowed}'",
                    rule_matched="SUBDOMAIN_WHITELIST_ALLOW",
                )

        # Default Deny
        self._blocked_count += 1
        self._blocked_history.append(f"unwhitelisted: {host}")
        logger.warning("Blocked outbound request to unwhitelisted host: %s", host)
        return FirewallDecision(
            allowed=False,
            url=url,
            host=host,
            port=port,
            reason=f"Host '{host}' is not in approved egress whitelist",
            rule_matched="DEFAULT_DENY_POLICY",
        )

    def enforce_url(self, url: str) -> None:
        """Enforces firewall rule, raising PermissionError if destination is blocked."""
        decision = self.validate_url(url)
        if not decision.allowed:
            raise PermissionError(f"[Egress Network Firewall] Outbound traffic to '{decision.host}' BLOCKED: {decision.reason}")

    def add_whitelist_domain(self, domain: str) -> None:
        """Adds a domain to the approved egress whitelist."""
        self._whitelisted_domains.add(domain.strip().lower())

    def get_stats(self) -> FirewallStats:
        """Returns statistics on firewall checks and blocked destinations."""
        return FirewallStats(
            total_checks=self._total_checks,
            allowed_count=self._allowed_count,
            blocked_count=self._blocked_count,
            blocked_history=self._blocked_history,
        )
