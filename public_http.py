"""Pinned public HTTP downloads with optional local Mihomo and encrypted DNS.

Resolve and validate before sending; the HTTP request and proxy CONNECT both use
the validated IP, while Host, TLS SNI and certificate checks use the original name.
"""
from __future__ import annotations

import asyncio
import ipaddress
import json
import socket
from contextlib import asynccontextmanager
from urllib.parse import urljoin, urlparse
from urllib.request import getproxies, proxy_bypass

import httpx

MIHOMO = 'http://127.0.0.1:7890'
DOH_URL = 'https://dns.google/resolve'


class PublicFetchError(ValueError):
    pass


class PublicTimeout(PublicFetchError):
    pass


def dns_answers(body: bytes, host: str, kind: int) -> list[str]:
    try:
        obj = json.loads(body)
        question, = obj['Question']
        if (obj['Status'] != 0 or obj.get('TC') or question['type'] != kind
                or question['name'].rstrip('.').lower() != host.lower()):
            raise ValueError
        answers = obj.get('Answer', [])
        if not isinstance(answers, list):
            raise ValueError
        addresses = []
        for record in answers:
            if record['type'] == 5:  # CNAME; the terminal address is pinned below.
                continue
            if record['type'] != kind or not isinstance(record['data'], str):
                raise ValueError
            ip = ipaddress.ip_address(record['data'])
            if ip.version != (4 if kind == 1 else 6) or '%' in record['data']:
                raise ValueError
            addresses.append(str(ip))
        return addresses
    except (ValueError, KeyError, TypeError, AttributeError, RecursionError) as exc:
        raise PublicFetchError('可信 DNS 解析失败或响应无效') from exc


async def doh_query(session, host: str, kind: int) -> list[str]:
    import aiohttp
    try:
        async with session.request('GET', DOH_URL, params={'name': host, 'type': str(kind)},
                                   headers={'Accept': 'application/dns-json'}, proxy=MIHOMO,
                                   ssl=True, allow_redirects=False) as response:
            if response.status != 200:
                raise PublicFetchError(f'可信 DNS 返回 HTTP {response.status}')
            body = bytearray()
            async for part in response.content.iter_chunked(8192):
                if len(body) + len(part) > 65536:
                    raise PublicFetchError('可信 DNS 响应过大')
                body.extend(part)
            return dns_answers(bytes(body), host, kind)
    except TimeoutError as exc:
        raise PublicTimeout('可信 DNS 查询超时') from exc
    except aiohttp.ClientProxyConnectionError as exc:
        raise PublicFetchError('可信 DNS 无法连接本机 Mihomo') from exc
    except aiohttp.ClientError as exc:
        raise PublicFetchError('可信 DNS 请求失败') from exc


async def resolve_addresses(client, host, resolver):
    try:
        async with asyncio.timeout(10):
            if isinstance(client, PublicClient) and client.mihomo:
                # Await both families and check every address before connecting.
                results = await asyncio.gather(*(doh_query(client.session, host, kind) for kind in (1, 28)),
                                               return_exceptions=True)
                addresses = []
                for family in results:
                    if isinstance(family, BaseException):
                        raise family
                    addresses.extend(family)
                return addresses
            return await asyncio.to_thread(resolver or default_resolver, host)
    except TimeoutError as exc:
        raise PublicTimeout('DNS 解析超时') from exc
    except OSError as exc:
        raise PublicFetchError('DNS 解析失败') from exc


def canonical_ip(raw: str) -> str:
    ip = ipaddress.ip_address(raw)
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped:
        ip = ip.ipv4_mapped
    return str(ip)


def is_public_ip(raw: str) -> bool:
    try:
        ip = ipaddress.ip_address(raw)
        if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped:
            ip = ip.ipv4_mapped
        return ip.is_global and not (ip.is_multicast or ip.is_reserved or ip.is_unspecified)
    except ValueError:
        return False


def validate_url(raw: str) -> str | None:
    try:
        if not isinstance(raw, str) or not raw.strip() or len(raw) > 2000:
            return "地址为空或过长"
        if any(ord(c) < 32 for c in raw):
            return "地址包含控制字符"
        parsed = urlparse(raw.strip())
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            return "只接受 http 或 https 地址"
        if parsed.username is not None or parsed.password is not None:
            return "地址里不能带账号或密码"
        if parsed.port not in {None, 80, 443}:
            return "只接受 80 或 443 端口"
        host = parsed.hostname.lower().rstrip(".")
        if host in {"localhost", "localhost.localdomain", "metadata.google.internal", "metadata.internal"} or host.endswith((".localhost", ".local", ".internal")):
            return "不能获取本机或内网域名"
        try:
            ip = ipaddress.ip_address(host)
        except ValueError:
            ip = None
        if ip is not None and not is_public_ip(str(ip)):
            return "不能获取内网或本机地址"
        httpx.URL(raw.strip())  # Also reject invalid IDNA/authority syntax.
    except (ValueError, UnicodeError, httpx.InvalidURL):
        return "地址格式无效"
    return None


def default_resolver(host: str) -> list[str]:
    try:
        return list(dict.fromkeys(str(info[4][0]) for info in socket.getaddrinfo(host, None)))
    except OSError as exc:
        raise PublicFetchError("无法解析域名") from exc


def local_addresses() -> set[str]:
    found = {"127.0.0.1", "::1"}
    try:
        found.update(default_resolver(socket.gethostname()))
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect(("8.8.8.8", 80))
            found.add(str(sock.getsockname()[0]))
    except (OSError, PublicFetchError):
        pass
    return found


async def download_public(client, url: str, *, resolver=None, blocked_ips=None,
                          max_image_bytes=8 * 1024 * 1024, page_bytes=None):
    current = url.strip()
    blocked = {canonical_ip(ip) for ip in (blocked_ips or ())}
    for _ in range(4):
        reason = validate_url(current)
        if reason:
            raise PublicFetchError(reason)
        original = httpx.URL(current)
        host = original.raw_host.decode("ascii").rstrip(".")
        try:
            addresses = [str(ipaddress.ip_address(host))]
        except ValueError:
            addresses = await resolve_addresses(client, host, resolver)
        if not addresses:
            raise PublicFetchError("DNS 未返回可用地址")
        for address in addresses:
            if not is_public_ip(address) or canonical_ip(address) in blocked:
                raise PublicFetchError("不能获取内网或本机地址")
        # Neither direct transport nor a proxy gets a domain to resolve again.
        pinned = original.copy_with(host=canonical_ip(addresses[0]))
        try:
            async with client.stream("GET", str(pinned), headers={"Host": original.netloc.decode("ascii")},
                                     extensions={"sni_hostname": host, "public_original_url": str(original)}) as response:
                if response.status_code in {301, 302, 303, 307, 308}:
                    location = response.headers.get("location")
                    if not location:
                        raise PublicFetchError("重定向没有目标")
                    try:
                        current = urljoin(str(original), location)
                    except ValueError as exc:
                        raise PublicFetchError("重定向地址无效") from exc
                    continue
                if response.status_code != 200:
                    raise PublicFetchError(f"HTTP {response.status_code}")
                content_type = response.headers.get("content-type", "")
                declared = content_type.split(";", 1)[0].strip().lower()
                limit = max_image_bytes
                if page_bytes is not None and not declared.startswith("image/") and declared not in {"", "application/octet-stream", "binary/octet-stream"}:
                    limit = min(limit, page_bytes)
                result = bytearray()
                async for chunk in response.aiter_bytes():
                    if len(result) + len(chunk) > limit:
                        raise PublicFetchError("文件超过大小限制")
                    result.extend(chunk)
                return bytes(result), content_type, str(original)
        except httpx.HTTPError as exc:
            raise PublicFetchError("下载失败或超时") from exc
    raise PublicFetchError("重定向次数过多")


class PublicClient:
    """Small streaming adapter; no implicit redirects or environment routing."""
    def __init__(self, *, timeout=60, proxy=None, trust_env=False, headers=None, mihomo=False):
        self.mihomo = mihomo
        if mihomo:
            proxy, trust_env = MIHOMO, False
        self.timeout, self.proxy, self.trust_env, self.headers = timeout, proxy, trust_env, headers
        self.session = None

    async def __aenter__(self):
        import aiohttp
        self.session = aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=self.timeout, connect=min(10, self.timeout)), headers=self.headers,
            cookie_jar=aiohttp.DummyCookieJar(),
            connector=aiohttp.TCPConnector(force_close=True), trust_env=False,
        )
        return self

    async def __aexit__(self, *args):
        await self.session.close()

    @asynccontextmanager
    async def stream(self, method, url, *, headers, extensions):
        import aiohttp
        original = urlparse(extensions["public_original_url"])
        proxy = self.proxy
        if proxy is None and self.trust_env and not proxy_bypass(original.hostname):
            proxies = getproxies()
            proxy = proxies.get(original.scheme) or proxies.get("all")
        if proxy and urlparse(proxy).scheme not in {"http", "https"}:
            raise PublicFetchError("公网下载仅支持 HTTP/HTTPS 代理，请改用对应的代理端口")
        try:
            async with self.session.request(method, url, headers=headers, proxy=proxy,
                                            allow_redirects=False, server_hostname=extensions["sni_hostname"], ssl=True) as response:
                class StreamResponse:
                    status_code = response.status
                    headers = response.headers

                    def aiter_bytes(self):
                        return response.content.iter_chunked(64 * 1024)
                yield StreamResponse()
        except aiohttp.ConnectionTimeoutError as exc:
            raise PublicTimeout('建立连接超时') from exc
        except TimeoutError as exc:
            raise PublicTimeout('读取响应超时') from exc
        except aiohttp.ClientProxyConnectionError as exc:
            raise PublicFetchError('无法连接代理') from exc
        except aiohttp.ClientHttpProxyError as exc:
            raise PublicFetchError(f'代理建立隧道失败（HTTP {exc.status}）') from exc
        except aiohttp.ClientSSLError as exc:
            raise PublicFetchError('TLS 握手或证书校验失败') from exc
        except aiohttp.ClientConnectionError as exc:
            raise PublicFetchError('网络连接失败或中断') from exc
        except aiohttp.ClientError as exc:
            raise PublicFetchError('读取响应失败') from exc
