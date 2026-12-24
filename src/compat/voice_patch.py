"""Pinned optional voice assets and reversible installation into the discovered 002 client."""

from __future__ import annotations

import configparser
import hashlib
import http.client
import io
import json
import os
import re
import stat
import struct
import threading
import time
import urllib.error
import urllib.request
import uuid
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from urllib.parse import urlsplit

from src.compat.backups import has_link_or_junction_ancestor, is_link_or_junction
from src.game_path import DEFAULT_GAME_EXE, discover_client_installs
from src.telemetry import detect_channel

PLUGIN = "BepInEx/plugins/BD2VoiceRestore/BD2VoiceRestore.dll"
VOICE_CONFIG = "BepInEx/config/com.bd2.voicerestore.cfg"
BASE_CONFIG = "BepInEx/config/BepInEx.cfg"
LOG_FILE = "BepInEx/LogOutput.log"
UPSTREAM_REPO_URL = "https://github.com/Haoo-7/BD2VoiceRestore"
_RUNTIME_ARTIFACTS = (
    LOG_FILE,
    "BepInEx/cache/chainloader_typeloader.dat",
    "BepInEx/cache/harmony_interop_cache.dat",
)
_BEPINEX6_MARKERS = (
    "BepInEx/core/BepInEx.Core.dll",
    "BepInEx/core/BepInEx.Unity.Mono.dll",
    "BepInEx/core/BepInEx.Unity.IL2CPP.dll",
)
_DEFAULT_BEPINEX_CONFIG = {
    "caching": {"enableassemblycache": "true"},
    "chainloader": {"hidemanagergameobject": None},
    "harmony.logger": {"logchannels": "warn, error"},
    "logging": {"unityloglistening": "true", "logconsoletounitylog": "false"},
    "logging.console": {
        "enabled": "false",
        "preventclose": "false",
        "shiftjisencoding": "false",
        "standardouttype": "auto",
        "loglevels": "fatal, error, warning, message, info",
    },
    "logging.disk": {
        "writeunitylog": "false",
        "appendlog": "false",
        "enabled": "true",
        "loglevels": "fatal, error, warning, message, info",
    },
    "preloader": {
        "applyruntimepatches": "true",
        "harmonybackend": "auto",
        "dumpassemblies": "false",
        "loaddumpedassemblies": "false",
        "breakbeforeloadassemblies": "false",
    },
    "preloader.entrypoint": {
        "assembly": "unityengine.coremodule.dll",
        "type": "application",
        "method": ".cctor",
    },
}
MODES = {"FullOriginal": "原版", "HybridFallback": "混搭", "OfficialR18": "官方"}
OLD_PLUGIN_SHA = "4cee9ed8d47b3143d38281d313aee09577238f1ae53c809c11a04e8c9cf50db2"
_LOCK = threading.RLock()
_HOSTS = {
    "cnb.cool",
    "github.com",
    "release-assets.githubusercontent.com",
    "objects.githubusercontent.com",
}


class VoicePatchError(ValueError):
    pass


class Cancelled(VoicePatchError):
    pass


@dataclass(frozen=True)
class Asset:
    name: str
    sha256: str
    limit: int
    china: str
    global_url: str


ASSETS = {
    "plugin": Asset(
        "BD2VoiceRestore-1.2.4.dll",
        "e6e757592de8c19f911b522fa47225a1d4812ef873ab6cd2d3704406c6978d40",
        512 * 1024,
        "https://cnb.cool/GodRaymond233/ok-bd2-addons/-/git/raw/main/voice-patch/"
        "BD2VoiceRestore/v1.2.4/BD2VoiceRestore.dll",
        "https://github.com/Haoo-7/BD2VoiceRestore/releases/download/v1.2.4/BD2VoiceRestore.dll",
    ),
    "bepinex": Asset(
        "BepInEx_win_x64_5.4.23.3.zip",
        "41a089e5b1b1f0713b331346baf6677b1184c69eabebf51101097954e854c749",
        5 * 1024 * 1024,
        "https://cnb.cool/GodRaymond233/ok-bd2-addons/-/git/raw/main/voice-patch/"
        "BepInEx/v5.4.23.3/BepInEx_win_x64_5.4.23.3.zip",
        "https://github.com/BepInEx/BepInEx/releases/download/v5.4.23.3/"
        "BepInEx_win_x64_5.4.23.3.zip",
    ),
}

# File identities also admit the plugin-only and community full ZIP containers offline.
BASE_HASHES = {
    ".doorstop_version": "84fa42545c0993edf8a5559d2a0772260f85f4a7ed29ec75e6590be64ed98067",
    "doorstop_config.ini": "4d5c6dfa0f771c6a5b1b0c559aca0bd0ece7d08b08fff894708dc3b73ce73cfc",
    "winhttp.dll": "93406d0a02e7c164b89828cbfe3b289930a112d2eca50bd4a52e72ece169e6a8",
    "BepInEx/core/0Harmony.dll": (
        "1a21cc03424fc82c3dd1346905d16494536b9595ae4162228d99fb7c285c1031"
    ),
    "BepInEx/core/0Harmony20.dll": (
        "553f73c1beba0f0401612820e2c5ba44bed2e1ec4db96596daea8b4766477070"
    ),
    "BepInEx/core/BepInEx.dll": (
        "9fe4a88d4f949fcdb3222a05c1902fec94f99655501e5eb60408543492ce9884"
    ),
    "BepInEx/core/BepInEx.Harmony.dll": (
        "05d5a58c532dcd7e95bcc0835243b133c56954b11847f818c105e5b842e4ade3"
    ),
    "BepInEx/core/BepInEx.Preloader.dll": (
        "9ab1376bb0d4ca87b6b63d493d3ffd5f025e94ac401d47243f0e46fd771909bd"
    ),
    "BepInEx/core/HarmonyXInterop.dll": (
        "c5f3c4f55e80f463b68ae61f63f01cbec2d1fa03153c6d16eeed8233708e6a3f"
    ),
    "BepInEx/core/Mono.Cecil.dll": (
        "7ae470288fff4a402899c254d0a76cefef55877f5c54f96e83c797cc5bb6e2f6"
    ),
    "BepInEx/core/Mono.Cecil.Mdb.dll": (
        "5896d1898f616701fff18f3b2c71e6b844d2390ef9f41e1c5fccce8cb27c698e"
    ),
    "BepInEx/core/Mono.Cecil.Pdb.dll": (
        "174db44a067f58561510af746f3caeb032037762c57a31c8d9ee32db25174984"
    ),
    "BepInEx/core/Mono.Cecil.Rocks.dll": (
        "54ac539fb5ddc8b44c0e9acd0fcb7324f89d1a072edf8ebc1b06dd691e3d3927"
    ),
    "BepInEx/core/MonoMod.RuntimeDetour.dll": (
        "40e49bb314391cd7bddc2644f8553eeba92c194b940836b103df16955c464e0c"
    ),
    "BepInEx/core/MonoMod.Utils.dll": (
        "9d1495f147ac93c4f81f84538c1a326e8f8a6aefc78d6289d798f3ce1162c5e9"
    ),
}
_V3_LOADER_SHA = "cf9dd372ca0ddbe01153502c49f8f756197bb260001792fe766f6c0242dc7fc0"
_KNOWN_CORES = {
    BASE_HASHES["BepInEx/core/BepInEx.dll"],
    "2674d3aecf3097bee817abe7e8bbcc42bf583df51402069d5fcd4fbed55017ce",
}
_KNOWN_PRELOADERS = {
    BASE_HASHES["BepInEx/core/BepInEx.Preloader.dll"],
    "d247b6a3b9a04f0d96105cda2961864a404aedb9193c59663aac5fa153d6ffbd",
}


def _format_progress(name: str, current: int, total: int) -> str:
    cur_kb = max(1, (current + 1023) // 1024)
    if total > 0:
        tot_kb = max(cur_kb, (total + 1023) // 1024)
        return f"正在下载 {name}… {cur_kb} / {tot_kb} KB"
    return f"正在下载 {name}… {cur_kb} KB"


def manifest_has_managed_files(manifest_path, game_dir) -> bool:
    """Return True only when the manifest exists for ``game_dir`` and still tracks files."""
    if game_dir is None:
        return False
    try:
        path = _local_path(manifest_path)
        record = _manifest(path, Path(game_dir))
    except (OSError, VoicePatchError):
        return False
    return bool(record and record.get("files"))


def _sha(raw_bytes):
    return hashlib.sha256(raw_bytes).hexdigest()


def _cancel(event):
    if event is not None and event.is_set():
        raise Cancelled("操作已取消")


def asset_urls(asset, channel):
    return (
        (asset.china, asset.global_url)
        if channel == "china"
        else (
            asset.global_url,
            asset.china,
        )
    )


def _validate_url(url):
    parsed = urlsplit(url)
    if (
        parsed.scheme != "https"
        or parsed.hostname not in _HOSTS
        or parsed.username
        or parsed.password
        or parsed.port not in (None, 443)
    ):
        raise VoicePatchError("下载地址必须为受信任主机的 HTTPS 地址")


class _Redirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        _validate_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _atomic(path, payload_bytes):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.part")
    try:
        with temp.open("xb") as stream:
            stream.write(payload_bytes)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def download_asset(key, *, cache_dir=None, channel=None, cancel=None, progress=None):
    """Download a pinned voice-patch asset with SHA-256 verification and caching.

    @param key Asset key in ``ASSETS`` (``"plugin"`` or ``"bepinex"``).
    @param cache_dir Optional directory for cached downloads.
    @param channel Optional release channel (``"china"`` or global) controlling mirror order.
    @param cancel Optional ``threading.Event`` used to abort the download.
    @param progress Optional callback receiving Chinese progress text.
    @returns Verified raw asset bytes.
    @raises Cancelled If ``cancel`` is set during download.
    @raises VoicePatchError If both mirrors fail, exceed limits, or fail SHA-256 verification.
    """
    asset = ASSETS[key]
    cache = Path(cache_dir or "cache/voice_patch")
    _local_path(cache / asset.name)
    _local_path(cache / ".staging")
    cache.mkdir(parents=True, exist_ok=True)
    target = cache / asset.name
    _cancel(cancel)
    if target.is_file() and target.stat().st_size <= asset.limit:
        cached_bytes = target.read_bytes()
        if _sha(cached_bytes) == asset.sha256:
            return cached_bytes
    staging = cache / ".staging"
    staging.mkdir(exist_ok=True)
    part = staging / f"{uuid.uuid4().hex}.part"
    failures = []
    for url in asset_urls(asset, channel or detect_channel(Path.cwd())):
        try:
            _validate_url(url)
            _cancel(cancel)
            opener = urllib.request.build_opener(_Redirects())
            request = urllib.request.Request(url, headers={"User-Agent": "ok-bd2-voice-patch"})
            started = time.monotonic()
            with opener.open(request, timeout=20) as response, part.open("wb") as stream:
                _validate_url(response.geturl())
                declared = int(response.headers.get("Content-Length") or 0)
                if declared > asset.limit:
                    raise VoicePatchError("下载文件超过大小上限")
                count = 0
                while True:
                    _cancel(cancel)
                    if time.monotonic() - started > 120:
                        raise VoicePatchError("下载超时")
                    block = response.read(64 * 1024)
                    if not block:
                        break
                    count += len(block)
                    if count > asset.limit:
                        raise VoicePatchError("下载文件超过大小上限")
                    stream.write(block)
                    if progress:
                        progress(_format_progress(asset.name, count, declared))
            downloaded_bytes = part.read_bytes()
            if _sha(downloaded_bytes) != asset.sha256:
                raise VoicePatchError("下载文件 SHA-256 不匹配")
            _cancel(cancel)
            os.replace(part, target)
            return downloaded_bytes
        except Cancelled:
            raise
        except (OSError, ValueError, urllib.error.URLError, http.client.HTTPException) as error:
            failures.append(f"{urlsplit(url).hostname}: {error}")
        finally:
            part.unlink(missing_ok=True)
    raise VoicePatchError("两个下载源均失败：" + "；".join(failures))


def _relative(value):
    value = value.replace("\\", "/")
    path = PurePosixPath(value)
    if (
        not value
        or value.startswith("/")
        or path.is_absolute()
        or any(p in ("", ".", "..") or ":" in p or p.endswith((" ", ".")) for p in value.split("/"))
    ):
        raise VoicePatchError("文件清单包含不安全路径")
    return path.as_posix()


def _safe(root, relative):
    target = root / _relative(relative)
    if (
        is_link_or_junction(root)
        or has_link_or_junction_ancestor(target, stop_at=root) is not None
    ):
        raise VoicePatchError("安装路径不能经过符号链接或 junction")
    if not target.resolve().is_relative_to(root.resolve()):
        raise VoicePatchError("文件路径超出目标目录")
    return target


def _zip_files(archive_bytes):
    if len(archive_bytes) > 5 * 1024 * 1024:
        raise VoicePatchError("压缩包超过 5 MB")
    result = {}
    try:
        with zipfile.ZipFile(io.BytesIO(archive_bytes)) as archive:
            if len(archive.infolist()) > 256:
                raise VoicePatchError("压缩包文件数量过多")
            total = 0
            names = set()
            for entry in archive.infolist():
                name = _relative(entry.filename.rstrip("/"))
                if name.casefold() in names or stat.S_ISLNK(entry.external_attr >> 16):
                    raise VoicePatchError("压缩包包含重复路径或符号链接")
                names.add(name.casefold())
                if entry.is_dir():
                    continue
                total += entry.file_size
                if total > 16 * 1024 * 1024:
                    raise VoicePatchError("压缩包解压大小超过上限")
                result[name] = archive.read(entry)
    except (zipfile.BadZipFile, RuntimeError) as error:
        raise VoicePatchError(f"无法读取压缩包：{error}") from error
    return result


def _verified_files(files):
    expected = {**BASE_HASHES, PLUGIN: ASSETS["plugin"].sha256}
    selected = {}
    for name, file_bytes in files.items():
        if name in expected:
            if _sha(file_bytes) != expected[name]:
                raise VoicePatchError(f"文件 SHA-256 不匹配：{name}")
            selected[name] = file_bytes
    return selected


def import_local_voice_patch(path, *, cancel=None):
    """Import pinned runtime files from a local plugin DLL or BepInEx/patch ZIP.

    @param path Local DLL or ZIP file path (at most 5 MB).
    @param cancel Optional ``threading.Event`` used to abort the import.
    @returns Mapping of verified relative install paths to raw file bytes.
    @raises Cancelled If ``cancel`` is set during import.
    @raises VoicePatchError If the file is oversized, invalid, unsupported, or incomplete.
    """
    _cancel(cancel)
    path = Path(path)
    if path.stat().st_size > 5 * 1024 * 1024:
        raise VoicePatchError("本地文件超过 5 MB")
    raw_bytes = path.read_bytes()
    if _sha(raw_bytes) == ASSETS["plugin"].sha256:
        return {PLUGIN: raw_bytes}
    files = _verified_files(_zip_files(raw_bytes))
    if not files:
        raise VoicePatchError("文件中没有受支持的 v1.2.4 插件或 v5.4.23.3 底座")
    if any(name in BASE_HASHES for name in files) and not BASE_HASHES.keys() <= files.keys():
        raise VoicePatchError("本地底座不完整，请导入官方 BepInEx x64 ZIP 或完整懒人包")
    _cancel(cancel)
    return files


def _read(path):
    if not path.exists():
        return None
    if not path.is_file() or path.stat().st_size > 5 * 1024 * 1024:
        raise VoicePatchError(f"文件不是普通文件或超过上限：{path.name}")
    return path.read_bytes()


def _parse_ini(config_bytes):
    if config_bytes is None:
        return None
    parser = configparser.ConfigParser(interpolation=None, inline_comment_prefixes=(";", "#"))
    try:
        parser.read_string(config_bytes.decode("utf-8-sig"))
    except (UnicodeError, configparser.Error) as error:
        raise VoicePatchError("配置文件格式无法识别，未作修改") from error
    return parser


def _ini_value(config_bytes, section, key):
    parser = _parse_ini(config_bytes)
    if parser is None:
        return None
    return parser.get(section, key, fallback=None)


def _ini_bool(config_bytes, section, key, default=False):
    value = _ini_value(config_bytes, section, key)
    if value is None:
        return default
    lowered = value.strip().lower()
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    return default


def _is_managed_voice_config(config_bytes):
    """Return True when com.bd2.voicerestore.cfg only has plugin defaults and managed settings."""
    if config_bytes is None:
        return True
    try:
        parser = _parse_ini(config_bytes)
    except VoicePatchError:
        return False
    mode_keys = {k.lower() for k in MODES}
    for section in parser.sections():
        sec = section.lower()
        for key, raw_value in parser.items(section):
            k = key.lower()
            v = raw_value.strip().lower()
            if sec == "general":
                if (
                    (k == "mode" and v in mode_keys)
                    or (k == "stubthresholdbytes" and v == "51200")
                    or (k == "restorevoiceactornames" and v in {"true", "false"})
                ):
                    continue
                return False
            if sec == "logging":
                if k == "enabledebuglogs" and v == "true":
                    continue
                return False
            if sec == "ui":
                if (k == "showfloatingbutton" and v == "false") or (
                    k == "togglehotkey" and v == "f8"
                ):
                    continue
                return False
            return False
    return True


def _is_default_bepinex_config(config_bytes):
    """Return True when BepInEx.cfg only contains standard BepInEx 5 default entries."""
    if config_bytes is None:
        return True
    try:
        parser = _parse_ini(config_bytes)
    except VoicePatchError:
        return False
    for section in parser.sections():
        expected_section = _DEFAULT_BEPINEX_CONFIG.get(section.lower())
        if expected_section is None:
            return False
        for key, raw_value in parser.items(section):
            k = key.lower()
            if k not in expected_section:
                return False
            expected_value = expected_section[k]
            v = raw_value.strip().lower()
            if expected_value is None:
                if v not in {"true", "false"}:
                    return False
            elif v != expected_value:
                return False
    return True


def _parse_pe_header(binary_bytes):
    if not binary_bytes or len(binary_bytes) < 0x40 or not binary_bytes.startswith(b"MZ"):
        return None
    pe_offset = struct.unpack_from("<I", binary_bytes, 0x3C)[0]
    if (
        pe_offset + 26 > len(binary_bytes)
        or binary_bytes[pe_offset : pe_offset + 4] != b"PE\x00\x00"
    ):
        return None
    machine = struct.unpack_from("<H", binary_bytes, pe_offset + 4)[0]
    opt_offset = pe_offset + 24
    magic = struct.unpack_from("<H", binary_bytes, opt_offset)[0]
    if magic == 0x20B:
        clr_offset = opt_offset + 224
    elif magic == 0x10B:
        clr_offset = opt_offset + 208
    else:
        return None
    if clr_offset + 8 > len(binary_bytes):
        return None
    clr_rva, clr_size = struct.unpack_from("<II", binary_bytes, clr_offset)
    return machine, magic, clr_rva, clr_size


def _contains_text(binary_bytes, needle: str) -> bool:
    return needle.encode("ascii") in binary_bytes or needle.encode("utf-16le") in binary_bytes


def _detect_doorstop_pe(loader: bytes | None) -> str | None:
    header = _parse_pe_header(loader)
    if header is None:
        return None
    machine, magic, clr_rva, _clr_size = header
    if machine != 0x8664 or magic != 0x20B or clr_rva != 0:
        return None
    if not _contains_text(loader, "doorstop_config.ini"):
        return None
    has_v3 = _contains_text(loader, "UnityDoorstop")
    has_v4 = _contains_text(loader, "target_assembly")
    if has_v4 and not has_v3:
        return "Doorstop v4"
    if has_v3 and not has_v4:
        return "Doorstop v3"
    return None


def _is_dotnet_pe(binary_bytes: bytes | None, *markers: bytes) -> bool:
    header = _parse_pe_header(binary_bytes)
    if header is None:
        return False
    _machine, _magic, clr_rva, clr_size = header
    if clr_rva == 0 or clr_size == 0 or b"BSJB" not in binary_bytes:
        return False
    return all(marker in binary_bytes for marker in markers)


def _inspect_plugin_log(root: Path, installed: bool) -> tuple[bool, str, str]:
    path = _safe(root, LOG_FILE)
    if not path.exists() or not path.is_file():
        return False, "", ""
    try:
        size = path.stat().st_size
        with path.open("rb") as stream:
            if size > 256 * 1024:
                stream.seek(size - 256 * 1024)
            tail = stream.read().decode("utf-8", errors="replace")
    except OSError:
        return False, "", ""
    loaded_match = None
    has_mismatch = False
    for line in tail.splitlines():
        if "BD2 Voice Restore" not in line:
            continue
        if match := re.search(
            r"\[BD2 Voice Restore v([^\]]+)\]\s+Loaded\.(?:.*?AppliedPatches=(\d+))?",
            line,
        ):
            loaded_match = match
        if "Target method not found, skipping patch" in line or "Failed to patch " in line:
            has_mismatch = True
    warning = (
        "上次运行日志检测到补丁接口失配（游戏可能已更新），"
        "无需重装 BepInEx，请等待 BD2VoiceRestore 更新。"
        if has_mismatch
        else ""
    )
    if loaded_match:
        version = loaded_match.group(1)
        patches = loaded_match.group(2)
        status = (
            f"上次运行已加载 v{version}（{patches} 项补丁生效）"
            if patches
            else f"上次运行已加载 v{version}"
        )
    elif installed:
        status = "日志中尚未记录本插件加载（重启 002 后更新）"
    else:
        status = ""
    return True, status, warning


def _edit_ini(config_bytes, section, key, value):
    """Change one key, retaining comments, encoding BOM and other settings."""
    if config_bytes is None:
        config_bytes = b""
    _ini_value(config_bytes, section, key)
    text = config_bytes.decode("utf-8-sig")
    newline = "\r\n" if "\r\n" in text else "\n"
    lines = text.splitlines(keepends=True)
    is_active = False
    start = None
    end = len(lines)
    for index, line in enumerate(lines):
        if match := re.match(r"\s*\[([^]]+)\]", line):
            if is_active:
                end = index
                break
            is_active = match[1] == section
            if is_active:
                start = index
        elif is_active and (
            match := re.match(
                r"(\s*" + re.escape(key) + r"\s*=\s*)(.*?)(\r?\n)?$", line, re.IGNORECASE
            )
        ):
            comment = re.search(r"\s+[;#].*$", match[2])
            suffix = comment[0] if comment else ""
            lines[index] = (
                (match[1] + value + suffix + (match[3] or "")) if value is not None else ""
            )
            break
    else:
        index = None
    bom = b"\xef\xbb\xbf" if config_bytes.startswith(b"\xef\xbb\xbf") else b""
    if start is None:
        if value is not None:
            text = text.rstrip("\r\n") + (newline * 2 if text else "")
            text += f"[{section}]{newline}{key} = {value}{newline}"
        return bom + text.encode("utf-8")
    if index is None or (end < len(lines) and index == end):
        if value is not None:
            if end and not lines[end - 1].endswith("\n"):
                lines[end - 1] += newline
            lines.insert(end, f"{key} = {value}{newline}")
    result = "".join(lines).encode("utf-8")
    return bom + result


def _game_root(game_dir=None):
    install = discover_client_installs()["10000002"]
    if install.status not in {"ready", "unregistered_dir"} or not install.path:
        raise VoicePatchError("未发现有效的 002 无和谐客户端")
    root = Path(install.path).absolute()
    if game_dir is not None and Path(game_dir).resolve() != root.resolve():
        raise VoicePatchError("语音补丁只允许操作当前检测到的 002 目录")
    _safe(root, DEFAULT_GAME_EXE)
    if not (root / DEFAULT_GAME_EXE).is_file():
        raise VoicePatchError("002 游戏程序不存在")
    return root


def _running(root):
    import psutil

    target = root / DEFAULT_GAME_EXE
    for proc in psutil.process_iter(["name", "exe"]):
        try:
            exe = proc.info.get("exe")
            if exe and Path(exe).resolve() == target.resolve():
                return True
            if not exe and (proc.info.get("name") or "").casefold() == DEFAULT_GAME_EXE.casefold():
                raise VoicePatchError("无法核实游戏进程路径，请关闭游戏后重试")
        except (psutil.NoSuchProcess, psutil.ZombieProcess):
            continue
    return False


@dataclass(frozen=True)
class PatchState:
    game_dir: Path
    framework: str
    installed: bool
    mode: str
    hide_manager: str | None
    conflicts: tuple[str, ...]
    running: bool
    blocked: str = ""
    restore_va_names: bool = False
    log_status: str = ""
    log_warning: str = ""
    has_log: bool = False


def inspect_voice_patch(game_dir=None):
    """Inspect the discovered 002 client for BepInEx, plugin, conflicts, and log status.

    @param game_dir Optional expected 002 client directory path.
    @returns Snapshot ``PatchState`` describing installation and runtime status.
    @raises VoicePatchError If the 002 client is missing, invalid, or unsafe to inspect.
    """
    root = _game_root(game_dir)
    blocked = ""
    if (root / "GameAssembly.dll").exists() or not (root / "MonoBleedingEdge").is_dir():
        blocked = "只支持 Mono 客户端，未识别到 MonoBleedingEdge 或检测到 IL2CPP"
    loader = _read(_safe(root, "winhttp.dll"))
    doorstop = _read(_safe(root, "doorstop_config.ini"))
    framework = "未安装"
    if (
        loader is not None
        or doorstop is not None
        or (root / "BepInEx/core").exists()
        or (root / "BepInEx/patchers").exists()
    ):
        framework = "不兼容或不完整"
        v4_target = _ini_value(doorstop, "General", "target_assembly") or ""
        v4_enabled = _ini_value(doorstop, "General", "enabled") or ""
        v3_target = _ini_value(doorstop, "UnityDoorstop", "targetAssembly") or ""
        v3_enabled = _ini_value(doorstop, "UnityDoorstop", "enabled") or ""
        loader_sha = _sha(loader) if loader is not None else ""
        if loader_sha == _V3_LOADER_SHA:
            doorstop_label = "Doorstop v3"
        elif loader_sha == BASE_HASHES["winhttp.dll"]:
            doorstop_label = "Doorstop v4"
        else:
            doorstop_label = _detect_doorstop_pe(loader)
        if doorstop_label == "Doorstop v3":
            target, enabled = v3_target, v3_enabled
        elif doorstop_label == "Doorstop v4":
            target, enabled = v4_target, v4_enabled
        else:
            target, enabled = "", ""
        has_bepinex6 = any((root / marker).exists() for marker in _BEPINEX6_MARKERS)
        core = _read(_safe(root, "BepInEx/core/BepInEx.dll"))
        preloader = _read(_safe(root, "BepInEx/core/BepInEx.Preloader.dll"))
        harmony = _read(_safe(root, "BepInEx/core/0Harmony.dll"))
        is_core_ok = core is not None and (
            _sha(core) in _KNOWN_CORES or _is_dotnet_pe(core, b"BaseUnityPlugin", b"BepInEx")
        )
        is_preloader_ok = preloader is not None and (
            _sha(preloader) in _KNOWN_PRELOADERS or _is_dotnet_pe(preloader, b"BepInEx.Preloader")
        )
        is_harmony_ok = harmony is not None and (
            _sha(harmony) == BASE_HASHES["BepInEx/core/0Harmony.dll"]
            or _is_dotnet_pe(harmony, b"HarmonyLib")
        )
        if (
            loader is not None
            and doorstop_label is not None
            and not has_bepinex6
            and target.replace("\\", "/").casefold() == "bepinex/core/bepinex.preloader.dll"
            and enabled.strip().lower() == "true"
            and is_core_ok
            and is_preloader_ok
            and is_harmony_ok
        ):
            framework = f"BepInEx 5 Mono（{doorstop_label}）"
        else:
            if not blocked:
                blocked = "检测到未知加载器或不兼容的 BepInEx，保留现有文件，请先手动处理"
    conflicts = []
    plugins = _safe(root, "BepInEx/plugins")
    if plugins.exists():
        for path in plugins.rglob("*"):
            _safe(root, path.relative_to(root).as_posix())
            if not path.is_file() or path.suffix.lower() != ".dll":
                continue
            if path.name.casefold() == "bd2voicevariant.dll" or (
                path.stat().st_size <= 512 * 1024 and _sha(path.read_bytes()) == OLD_PLUGIN_SHA
            ):
                conflicts.append(path.relative_to(root).as_posix())
            if (
                path.name.casefold() == "bd2voicerestore.dll"
                and path.relative_to(root).as_posix() != PLUGIN
                and not blocked
            ):
                blocked = "检测到其他位置的 BD2VoiceRestore，请先手动整理，避免重复加载"
    plugin = _read(_safe(root, PLUGIN))
    installed = plugin is not None and _sha(plugin) == ASSETS["plugin"].sha256
    if plugin is not None and not installed and not blocked:
        blocked = "已有不同版本或未知的语音插件，请先备份并手动移除"
    voice_cfg = _read(_safe(root, VOICE_CONFIG))
    mode = _ini_value(voice_cfg, "General", "Mode") or "FullOriginal"
    restore_va_names = _ini_bool(voice_cfg, "General", "RestoreVoiceActorNames", default=False)
    has_log, log_status, log_warning = _inspect_plugin_log(root, installed)
    return PatchState(
        root,
        framework,
        installed,
        mode,
        _ini_value(_read(_safe(root, BASE_CONFIG)), "Chainloader", "HideManagerGameObject"),
        tuple(conflicts),
        _running(root),
        blocked,
        restore_va_names=restore_va_names,
        log_status=log_status,
        log_warning=log_warning,
        has_log=has_log,
    )


def _writable_state(game_dir):
    state = inspect_voice_patch(game_dir)
    if state.running:
        raise VoicePatchError("请先关闭 002 游戏；001 可以保持运行")
    if state.blocked:
        raise VoicePatchError(state.blocked)
    return state


class _Transaction:
    def __init__(self, cancel=None):
        self.cancel = cancel
        self.journal = []
        self.dirs = []

    def put(self, path, payload_bytes):
        _cancel(self.cancel)
        missing = []
        parent = path.parent
        while not parent.exists():
            missing.append(parent)
            parent = parent.parent
        self.dirs.extend(reversed(missing))
        self.journal.append((path, _read(path)))
        if payload_bytes is None:
            path.unlink(missing_ok=True)
        else:
            _atomic(path, payload_bytes)
        if _read(path) != payload_bytes:
            raise OSError(f"写入后文件回读不一致，可能被拦截：{path.name}")

    def rollback(self):
        failures = []
        for path, original in reversed(self.journal):
            try:
                if original is None:
                    path.unlink(missing_ok=True)
                else:
                    _atomic(path, original)
                if _read(path) != original:
                    raise OSError("回滚后文件回读不一致")
            except OSError as error:
                failures.append(f"{path}: {error}")
        for path in reversed(self.dirs):
            try:
                if path.exists() and not any(path.iterdir()):
                    path.rmdir()
            except OSError as error:
                failures.append(f"{path}: {error}")
        return failures


def _local_path(path):
    path = Path(path or "configs/voice_patch_manifest.json").absolute()
    if has_link_or_junction_ancestor(path) is not None:
        raise VoicePatchError("缓存或清单路径不能经过符号链接或 junction")
    return path


def _manifest(path, root):
    manifest_bytes = _read(path)
    if manifest_bytes is None:
        return None
    try:
        record = json.loads(manifest_bytes)
        if (
            record["schema"] != 1
            or Path(record["game_dir"]).resolve() != root.resolve()
            or not isinstance(record["files"], dict)
            or not isinstance(record["owns_bepinex"], bool)
        ):
            raise ValueError
        allowed = {*BASE_HASHES, PLUGIN, VOICE_CONFIG, BASE_CONFIG}
        if any(name not in allowed for name in record["files"]):
            raise ValueError
        return record
    except (ValueError, TypeError, KeyError) as error:
        raise VoicePatchError("补丁清单无效或属于另一游戏目录，请先保留清单并手动检查") from error


def _write_manifest(tx, path, record):
    tx.put(path, json.dumps(record, ensure_ascii=False, indent=2).encode("utf-8"))


def _apply_failed(tx, error):
    failures = tx.rollback()
    if failures:
        raise VoicePatchError(
            f"操作失败：{error}；部分文件回滚失败，请保留清单并检查：" + "；".join(failures)
        ) from error
    if isinstance(error, Cancelled):
        raise error
    raise VoicePatchError(
        f"操作失败，已回滚：{error}。若为访问拒绝或杀软拦截，请手动检查。"
    ) from error


def install_voice_patch(
    game_dir=None,
    *,
    confirmed=False,
    disable_conflicts=False,
    local_files=None,
    cache_dir=None,
    manifest_path=None,
    mode="FullOriginal",
    restore_va_names=None,
    channel=None,
    cancel=None,
    progress=None,
    offline=False,
):
    """Install the pinned voice restore plugin (and BepInEx 5 if clean) transactionally.

    @param game_dir Optional expected 002 client directory path.
    @param confirmed Whether the user explicitly acknowledged third-party plugin risks.
    @param disable_conflicts Whether to move legacy conflicting plugins to ``disabled_plugins``.
    @param local_files Optional mapping of pre-imported relative paths to raw bytes.
    @param cache_dir Optional directory for cached asset downloads.
    @param manifest_path Optional path to the ownership manifest JSON.
    @param mode Voice mode key from ``MODES``.
    @param restore_va_names Optional flag controlling ``RestoreVoiceActorNames``.
    @param channel Optional release channel controlling mirror order.
    @param cancel Optional ``threading.Event`` used to abort the installation.
    @param progress Optional callback receiving Chinese progress text.
    @param offline When True, forbid network downloads and require ``local_files``.
    @returns User-facing Chinese status message on success.
    @raises Cancelled If ``cancel`` is set before completion.
    @raises VoicePatchError If preconditions fail, state changes mid-install, or writes fail.
    """
    if not confirmed:
        raise VoicePatchError("请先确认第三方插件安装说明与风险")
    if mode not in MODES:
        raise VoicePatchError("未知语音模式")
    with _LOCK:
        state = _writable_state(game_dir)
        root = state.game_dir
        manifest_path = _local_path(manifest_path)
        record = _manifest(manifest_path, root)
        files = _verified_files(local_files or {})
        if state.conflicts and not disable_conflicts:
            raise VoicePatchError("发现旧 Bd2VoiceVariant 插件，请确认移到 disabled_plugins 后重试")
        if PLUGIN not in files:
            if offline:
                raise VoicePatchError("请先导入 v1.2.4 插件 DLL 或插件 ZIP")
            files[PLUGIN] = download_asset(
                "plugin", cache_dir=cache_dir, channel=channel, cancel=cancel, progress=progress
            )
        is_clean = state.framework == "未安装"
        if is_clean and not BASE_HASHES.keys() <= files.keys():
            if offline:
                raise VoicePatchError("干净目录还需要导入 BepInEx v5.4.23.3 x64 ZIP")
            archive_bytes = download_asset(
                "bepinex", cache_dir=cache_dir, channel=channel, cancel=cancel, progress=progress
            )
            files.update(_verified_files(_zip_files(archive_bytes)))
        if not is_clean:
            files = {PLUGIN: files[PLUGIN]}
        # Reinspect after downloads so a game started meanwhile never reaches the write phase.
        current = _writable_state(root)
        if current != state:
            raise VoicePatchError("游戏目录状态已变化，请刷新后重试")
        base_cfg = _read(_safe(root, BASE_CONFIG))
        voice_cfg = _read(_safe(root, VOICE_CONFIG))
        if (
            record
            and base_cfg is not None
            and _sha(base_cfg) != record["files"].get(BASE_CONFIG)
            and not _is_default_bepinex_config(base_cfg)
        ):
            record["base_config_created"] = False
        files[BASE_CONFIG] = _edit_ini(base_cfg, "Chainloader", "HideManagerGameObject", "true")
        has_created_voice_config = voice_cfg is None
        if voice_cfg is None:
            voice_cfg = b"[UI]\nShowFloatingButton = false\n"
        updated_voice = _edit_ini(voice_cfg, "General", "Mode", mode)
        if restore_va_names is not None:
            updated_voice = _edit_ini(
                updated_voice,
                "General",
                "RestoreVoiceActorNames",
                "true" if restore_va_names else "false",
            )
        files[VOICE_CONFIG] = updated_voice
        previous_backups = record.get("disabled_plugins", []) if record else []
        record = (record if record and record["files"] and not is_clean else None) or {
            "schema": 1,
            "game_dir": str(root),
            "files": {},
            "owns_bepinex": is_clean,
            "old_hide_manager": state.hide_manager,
            "base_config_created": base_cfg is None,
            "voice_config_created": has_created_voice_config,
            "disabled_plugins": previous_backups,
        }
        tx = _Transaction(cancel)
        try:
            for old in state.conflicts:
                source = _safe(root, old)
                backup = f"BepInEx/disabled_plugins/{uuid.uuid4().hex}-{source.name}.disabled"
                conflict_bytes = _read(source)
                tx.put(_safe(root, backup), conflict_bytes)
                tx.put(source, None)
                record["disabled_plugins"].append(
                    {"source": old, "backup": backup, "sha256": _sha(conflict_bytes)}
                )
            for name, file_bytes in files.items():
                if progress:
                    progress(f"正在安装 {name}")
                tx.put(_safe(root, name), file_bytes)
                record["files"][name] = _sha(file_bytes)
            _write_manifest(tx, manifest_path, record)
        except Exception as error:
            _apply_failed(tx, error)
    return "语音补丁已安装。首次加载原版语音时，游戏可能需要从官方 CDN 下载资源。"


def set_voice_patch_mode(game_dir, mode, *, restore_va_names=None, manifest_path=None):
    """Update the voice patch mode (and optional VA name flag) inside the game config.

    @param game_dir Expected 002 client directory path.
    @param mode Voice mode key from ``MODES``.
    @param restore_va_names Optional flag controlling ``RestoreVoiceActorNames``.
    @param manifest_path Optional path to the ownership manifest JSON.
    @returns User-facing Chinese confirmation message.
    @raises VoicePatchError If the mode is unknown, plugin is not installed, or writes fail.
    """
    if mode not in MODES:
        raise VoicePatchError("未知语音模式")
    with _LOCK:
        state = _writable_state(game_dir)
        if not state.installed:
            raise VoicePatchError("请先安装受支持的语音插件")
        path = _safe(state.game_dir, VOICE_CONFIG)
        updated_bytes = _edit_ini(_read(path), "General", "Mode", mode)
        if restore_va_names is not None:
            updated_bytes = _edit_ini(
                updated_bytes,
                "General",
                "RestoreVoiceActorNames",
                "true" if restore_va_names else "false",
            )
        manifest_path = _local_path(manifest_path)
        record = _manifest(manifest_path, state.game_dir)
        tx = _Transaction()
        try:
            tx.put(path, updated_bytes)
            if record:
                record["files"][VOICE_CONFIG] = _sha(updated_bytes)
                _write_manifest(tx, manifest_path, record)
        except Exception as error:
            _apply_failed(tx, error)
    return "设置已保存，下次启动游戏生效。"


def uninstall_voice_patch(game_dir=None, *, restore_cfg=False, manifest_path=None, cancel=None):
    """Remove manifest-owned voice patch files while preserving modified or third-party files.

    @param game_dir Optional expected 002 client directory path.
    @param restore_cfg Whether to restore ``Chainloader.HideManagerGameObject``.
    @param manifest_path Optional path to the ownership manifest JSON.
    @param cancel Optional ``threading.Event`` used to abort the uninstall.
    @returns User-facing Chinese summary listing retained items or cleanup notes.
    @raises Cancelled If ``cancel`` is set before completion.
    @raises VoicePatchError If no manifest exists, game state is blocked, or rollback fails.
    """
    with _LOCK:
        state = _writable_state(game_dir)
        root = state.game_dir
        manifest_path = _local_path(manifest_path)
        record = _manifest(manifest_path, root)
        if record is None:
            raise VoicePatchError("没有本脚本的安装清单，请手动卸载，保留现有底座")
        other_mods = []
        for folder in ("BepInEx/plugins", "BepInEx/patchers"):
            target = _safe(root, folder)
            if target.exists():
                for path in target.rglob("*"):
                    _safe(root, path.relative_to(root).as_posix())
                    if (
                        path.is_file()
                        and path.suffix.lower() == ".dll"
                        and path.relative_to(root).as_posix() != PLUGIN
                    ):
                        other_mods.append(path)
        is_base_changed = any(
            (existing_bytes := _read(_safe(root, name))) is not None
            and _sha(existing_bytes) != expected
            for name, expected in record["files"].items()
            if name in BASE_HASHES
        )
        should_remove_base = record["owns_bepinex"] and not other_mods and not is_base_changed
        tx = _Transaction(cancel)
        retained = []
        removed = []
        try:
            for name, expected in list(record["files"].items()):
                if name == BASE_CONFIG:
                    continue
                if name in BASE_HASHES and not should_remove_base:
                    if is_base_changed:
                        del record["files"][name]
                    continue
                path = _safe(root, name)
                existing_bytes = _read(path)
                if name == VOICE_CONFIG:
                    is_owned = record.get("voice_config_created") and _is_managed_voice_config(
                        existing_bytes
                    )
                else:
                    is_owned = existing_bytes is None or _sha(existing_bytes) == expected
                if existing_bytes is not None and not is_owned:
                    retained.append(name)
                    del record["files"][name]
                    continue
                tx.put(path, None)
                if existing_bytes is not None:
                    removed.append(path)
                del record["files"][name]
            path = _safe(root, BASE_CONFIG)
            base_bytes = _read(path)
            hide_val = (
                _ini_value(base_bytes, "Chainloader", "HideManagerGameObject") or ""
            ).strip()
            if restore_cfg and hide_val.lower() == "true":
                updated_base = _edit_ini(
                    base_bytes,
                    "Chainloader",
                    "HideManagerGameObject",
                    record.get("old_hide_manager"),
                )
                tx.put(path, updated_base)
            elif (
                should_remove_base
                and record.get("base_config_created")
                and base_bytes is not None
                and (
                    _sha(base_bytes) == record["files"].get(BASE_CONFIG)
                    or _is_default_bepinex_config(base_bytes)
                )
            ):
                tx.put(path, None)
                removed.append(path)
            # Retain ownership and backup locations for files preserved during uninstall.
            record["files"].pop(BASE_CONFIG, None)
            if should_remove_base or is_base_changed:
                record["owns_bepinex"] = False
            _write_manifest(tx, manifest_path, record)
        except Exception as error:
            _apply_failed(tx, error)
        cleanup_errors = []
        if should_remove_base:
            for artifact in _RUNTIME_ARTIFACTS:
                try:
                    artifact_path = _safe(root, artifact)
                    if artifact_path.exists() and artifact_path.is_file():
                        artifact_path.unlink(missing_ok=True)
                        removed.append(artifact_path)
                except (OSError, VoicePatchError) as error:
                    cleanup_errors.append(str(error))
        base = root / "BepInEx"
        directories = {p for file in removed for p in file.parents if p.is_relative_to(base)}
        if should_remove_base:
            directories.add(base / "patchers")
        for path in sorted(directories, key=lambda p: len(p.parts), reverse=True):
            try:
                _safe(root, path.relative_to(root).as_posix())
                if path.is_dir() and not any(path.iterdir()):
                    path.rmdir()
            except (OSError, VoicePatchError) as error:
                cleanup_errors.append(str(error))
        message = "语音补丁已卸载。"
        if record.get("disabled_plugins"):
            message += " 旧插件备份保留在 disabled_plugins，不会自动重新启用。"
        if not should_remove_base:
            message += " 已保留现有 BepInEx 底座。"
        if retained:
            message += " 以下文件已被修改并保留：" + "、".join(retained)
        if cleanup_errors:
            message += " 部分空目录无法清理，已保留：" + "；".join(cleanup_errors)
        return message
