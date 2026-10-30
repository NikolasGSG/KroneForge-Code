"""
KroneForge v2.0 - Sandboxed Headless Browser & DOM Parser for Web Research
Feature Reference: Feature 85 (Sandboxed Headless Browser & DOM Parser for Web Research)

Provides SSRF-protected sandboxed web fetching, DOM tree sanitization,
structured HTML-to-Markdown conversion, and link extraction for AI agent research tasks.
"""

from __future__ import annotations

import asyncio
import ipaddress
import logging
import re
import socket
import urllib.parse
from dataclasses import dataclass, field
from html.parser import HTMLParser
from typing import Any, Dict, List, Optional, Set
import urllib.request

logger = logging.getLogger("krone.tools.web_sandbox")


class WebSecurityViolationError(Exception):
    """Raised when a URL violates SSRF, loopback, or domain security policy."""
    pass


@dataclass
class ExtractedLink:
    text: str
    href: str


@dataclass
class WebPageSnapshot:
    url: str
    status_code: int
    title: str
    markdown_content: str
    plain_text: str
    headings: List[str] = field(default_factory=list)
    links: List[ExtractedLink] = field(default_factory=list)
    content_length: int = 0


class MinimalDOMParser(HTMLParser):
    """Clean, dependency-free HTML-to-Markdown and text extractor."""

    def __init__(self) -> None:
        super().__init__()
        self.title = ""
        self.headings: List[str] = []
        self.links: List[ExtractedLink] = []
        self.text_chunks: List[str] = []
        self.markdown_lines: List[str] = []

        self._in_title = False
        self._in_script_or_style = False
        self._current_tag = ""
        self._current_link_href = ""
        self._current_link_text: List[str] = []

    def handle_starttag(self, tag: str, attrs: List[tuple[str, Optional[str]]]) -> None:
        attr_dict = dict(attrs)
        self._current_tag = tag.lower()

        if self._current_tag in ("script", "style", "noscript"):
            self._in_script_or_style = True
        elif self._current_tag == "title":
            self._in_title = True
        elif self._current_tag == "a":
            self._current_link_href = attr_dict.get("href", "")
            self._current_link_text = []
        elif self._current_tag in ("h1", "h2", "h3", "h4", "h5", "h6"):
            level = int(self._current_tag[1])
            self.markdown_lines.append(f"\n{'#' * level} ")

    def handle_endtag(self, tag: str) -> None:
        tag_lower = tag.lower()
        if tag_lower in ("script", "style", "noscript"):
            self._in_script_or_style = False
        elif tag_lower == "title":
            self._in_title = False
        elif tag_lower == "a":
            link_text = "".join(self._current_link_text).strip()
            if self._current_link_href and link_text:
                self.links.append(ExtractedLink(text=link_text, href=self._current_link_href))
                self.markdown_lines.append(f"[{link_text}]({self._current_link_href})")
            self._current_link_href = ""
            self._current_link_text = []
        elif tag_lower in ("p", "div", "section", "article", "li"):
            self.markdown_lines.append("\n")

    def handle_data(self, data: str) -> None:
        if self._in_script_or_style:
            return

        clean_text = data.strip()
        if not clean_text:
            return

        if self._in_title:
            self.title = clean_text
            return

        if self._current_link_href:
            self._current_link_text.append(clean_text)
            return

        if self._current_tag in ("h1", "h2", "h3", "h4", "h5", "h6"):
            self.headings.append(clean_text)

        self.text_chunks.append(clean_text)
        self.markdown_lines.append(clean_text)


class SandboxedWebResearcher:
    """
    Executes sandboxed web scraping with SSRF prevention,
    private IP blocklists, and automated DOM extraction.
    """

    def __init__(
        self,
        max_bytes: int = 5 * 1024 * 1024,  # 5 MB
        timeout_seconds: float = 15.0,
        allowed_domains: Optional[List[str]] = None,
        blocked_domains: Optional[List[str]] = None,
    ) -> None:
        self.max_bytes = max_bytes
        self.timeout_seconds = timeout_seconds
        self.allowed_domains = allowed_domains
        self.blocked_domains = blocked_domains or ["localhost", "metadata.google.internal"]
        self._lock = asyncio.Lock()

    def _validate_url_security(self, url: str) -> None:
        parsed = urllib.parse.urlparse(url)
        if parsed.scheme not in ("http", "https"):
            raise WebSecurityViolationError(f"Prohibited URL scheme '{parsed.scheme}'. Only HTTP/HTTPS allowed.")

        host = parsed.hostname
        if not host:
            raise WebSecurityViolationError("Invalid host in URL.")

        if host.lower() in self.blocked_domains:
            raise WebSecurityViolationError(f"Host '{host}' is in the security blocked domains list.")

        if self.allowed_domains and not any(host.lower().endswith(d.lower()) for d in self.allowed_domains):
            raise WebSecurityViolationError(f"Host '{host}' is not in the allowed domains allowlist.")

        # Resolve IP and block private / loopback IP spaces (SSRF protection)
        try:
            ip_str = socket.gethostbyname(host)
            ip_obj = ipaddress.ip_address(ip_str)

            if ip_obj.is_private or ip_obj.is_loopback or ip_obj.is_link_local or ip_obj.is_reserved:
                raise WebSecurityViolationError(
                    f"SSRF Protection: Host '{host}' resolves to non-routable/private IP {ip_str}."
                )
        except (socket.gaierror, ValueError) as err:
            if isinstance(err, WebSecurityViolationError):
                raise
            raise WebSecurityViolationError(f"Unable to safely resolve host '{host}': {err}") from err

    async def fetch_page(self, url: str) -> WebPageSnapshot:
        """Fetches web page safely and returns parsed snapshot."""
        self._validate_url_security(url)

        def _fetch_sync() -> WebPageSnapshot:
            req = urllib.request.Request(
                url,
                headers={
                    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) KroneForge-ResearchAgent/2.0",
                    "Accept": "text/html,application/xhtml+xml",
                },
            )

            with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                status_code = resp.status
                raw_bytes = resp.read(self.max_bytes)

            html_text = raw_bytes.decode("utf-8", errors="replace")
            parser = MinimalDOMParser()
            parser.feed(html_text)

            clean_markdown = re.sub(r"\n{3,}", "\n\n", "".join(parser.markdown_lines)).strip()
            plain_text = " ".join(parser.text_chunks)

            return WebPageSnapshot(
                url=url,
                status_code=status_code,
                title=parser.title or url,
                markdown_content=clean_markdown,
                plain_text=plain_text,
                headings=parser.headings,
                links=parser.links[:50],  # Top 50 links
                content_length=len(raw_bytes),
            )

        async with self._lock:
            return await asyncio.to_thread(_fetch_sync)
