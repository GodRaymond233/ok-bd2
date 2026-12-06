from __future__ import annotations

import json
import os
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

DEFAULT_GAME_EXE = "BrownDust II.exe"
DEFAULT_INSTALL_DIR = Path(r"D:\Neowiz\Browndust2\BrownDust2_10000002")
DEFAULT_LAUNCHER_EXE = "Browndust2Starter.exe"
CLIENT_001 = "001 原版客户端"
CLIENT_002 = "002 无和谐客户端"
CLIENT_GAME_IDS = {CLIENT_002: "10000002", CLIENT_001: "10000001"}
CLIENT_FOLDER_NAMES = {"10000001": "Browndust2_10000001", "10000002": "BrownDust2_10000002"}
LAUNCHER_SERVICE_GAME_IDS = {"bd2_gpg": "10000001", "bd2": "10000002"}
ENV_GAME_EXE = "OK_BD2_GAME_EXE"
ENV_GAME_PATH = "OK_BD2_GAME_PATH"
ENV_INSTALL_DIR = "OK_BD2_INSTALL_DIR"
ENV_LAUNCHER_EXE = "OK_BD2_LAUNCHER_EXE"
ENV_LAUNCHER_PATH = "OK_BD2_LAUNCHER_PATH"
ENV_LAUNCHER_INSTALL_DIR = "OK_BD2_LAUNCHER_INSTALL_DIR"
ENV_LAUNCH_GAME_ID = "OK_BD2_LAUNCH_GAME_ID"

NEOWIZ_STARTER_KEY = r"Software\Neowiz\Browndust2Starter"

REGISTRY_MATCH_TOKENS = ("browndust", "brown dust", "neowiz")
REGISTRY_VALUE_NAMES = (
    "DisplayIcon",
    "InstallLocation",
    "InstallSource",
    "UninstallString",
    "QuietUninstallString",
)


def get_game_exe_names(env: dict[str, str] | None = None) -> list[str]:
    value = _env(env, ENV_GAME_EXE, DEFAULT_GAME_EXE)
    names = [_clean_path_part(part) for part in value.split(",")]
    names = [name for name in names if name]
    return names or [DEFAULT_GAME_EXE]


def get_game_exe_config_value(env: dict[str, str] | None = None) -> str | list[str]:
    names = get_game_exe_names(env)
    return names[0] if len(names) == 1 else names


def get_launcher_exe_names(env: dict[str, str] | None = None) -> list[str]:
    value = _env(env, ENV_LAUNCHER_EXE, DEFAULT_LAUNCHER_EXE)
    names = [_clean_path_part(part) for part in value.split(",")]
    names = [name for name in names if name]
    return names or [DEFAULT_LAUNCHER_EXE]


def get_launcher_exe_config_value(env: dict[str, str] | None = None) -> str | list[str]:
    names = get_launcher_exe_names(env)
    return names[0] if len(names) == 1 else names


def get_configured_install_dir(env: dict[str, str] | None = None) -> str:
    return _env(env, ENV_INSTALL_DIR, str(DEFAULT_INSTALL_DIR))


def get_configured_game_path(env: dict[str, str] | None = None) -> str:
    configured = _env(env, ENV_GAME_PATH, "")
    if configured:
        return configured
    return str(Path(get_configured_install_dir(env)) / get_game_exe_names(env)[0])


def get_configured_launcher_install_dir(env: dict[str, str] | None = None) -> str:
    program_data = _env(env, "PROGRAMDATA", r"C:\ProgramData")
    default_dir = Path(program_data) / "Neowiz" / "Browndust2Starter"
    return _env(env, ENV_LAUNCHER_INSTALL_DIR, str(default_dir))


def get_configured_launcher_path(env: dict[str, str] | None = None) -> str:
    configured = _env(env, ENV_LAUNCHER_PATH, "")
    if configured:
        return configured
    return str(
        Path(get_configured_launcher_install_dir(env)) / get_launcher_exe_names(env)[0]
    )


@dataclass(frozen=True)
class ClientInstall:
    game_id: str
    path: str = ""
    status: str = "missing"


class LaunchClientError(ValueError):
    pass


def _settings_game_id(root: Path) -> str:
    try:
        data = json.loads((root / "launcher.settings").read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return ""
    service = data.get("service") if isinstance(data, dict) else None
    return LAUNCHER_SERVICE_GAME_IDS.get(service, "") if isinstance(service, str) else ""


def _folder_game_id(root: Path) -> str:
    return next((gid for gid, folder in CLIENT_FOLDER_NAMES.items()
                 if root.name.casefold() == folder.casefold()), "")


def discover_client_installs(env: dict[str, str] | None = None) -> dict[str, ClientInstall]:
    registered = {gid: (path, exe) for gid, path, exe in _neowiz_registered_games()}
    configured = Path(get_configured_install_dir(env))
    roots = [configured.parent, configured]
    roots.extend(Path(path).parent for path, _exe in registered.values())
    roots.extend(drive / "Neowiz" / "Browndust2" for drive in _windows_drive_roots())
    installs = {}
    for gid, folder in CLIENT_FOLDER_NAMES.items():
        if gid in registered:
            path, execute = registered[gid]
            root = Path(path)
            if not root.is_absolute() or execute.casefold() != DEFAULT_GAME_EXE.casefold():
                status = "bad_execute"
            elif not (root / execute).is_file():
                status = "exe_missing"
            elif (identity := _settings_game_id(root)) and identity != gid:
                status = "identity_mismatch"
            elif (identity := _folder_game_id(root)) and identity != gid:
                status = "identity_mismatch"
            else:
                status = "ready"
            installs[gid] = ClientInstall(gid, str(root), status)
            continue
        candidates = [root / folder for root in roots]
        candidates.append(configured)
        found = next(
            (
                root
                for root in candidates
                if (root / DEFAULT_GAME_EXE).is_file()
                and (
                    _settings_game_id(root) == gid
                    or (root.name.casefold() == folder.casefold() and not _settings_game_id(root))
                )
            ),
            None,
        )
        installs[gid] = (
            ClientInstall(gid, str(found), "unregistered_dir") if found else ClientInstall(gid)
        )
    return installs


def default_launch_client(installs: dict[str, ClientInstall] | None = None) -> str:
    installs = discover_client_installs() if installs is None else installs
    present = {
        gid for gid, install in installs.items() if install.status in {"ready", "unregistered_dir"}
    }
    return CLIENT_001 if present == {"10000001"} else CLIENT_002


def resolve_launch_client(choice: str, env=None, installs=None) -> str:
    override = _env(env, ENV_LAUNCH_GAME_ID, "")
    if override:
        return override
    if choice not in CLIENT_GAME_IDS:
        raise LaunchClientError("请在设置 → 游戏中选择启动客户端版本（001 或 002）")
    installs = discover_client_installs(env) if installs is None else installs
    install = installs[CLIENT_GAME_IDS[choice]]
    if install.status == "ready":
        return install.game_id
    if install.status == "unregistered_dir":
        raise LaunchClientError(
            f"已检测到文件夹 {install.path}，但 Neowiz 启动器未登记{choice}，"
            "请先通过官方启动器启动一次，或切回另一版本"
        )
    reason = {
        "missing": "未安装",
        "exe_missing": "登记目录内缺少游戏程序",
        "bad_execute": "启动器登记路径或程序无效",
        "identity_mismatch": "目录服务标识与版本不一致",
    }
    raise LaunchClientError(
        f"{choice}：{reason[install.status]}，请通过官方启动器修复，或选择另一版本"
    )


def get_launch_game_id(env: dict[str, str] | None = None, choice: str | None = None) -> str:
    if override := _env(env, ENV_LAUNCH_GAME_ID, ""):
        return override
    installs = discover_client_installs(env)
    return resolve_launch_client(
        choice if choice is not None else default_launch_client(installs), env, installs
    )


def game_id_for_exe(exe_path: str, installs=None) -> str:
    if not exe_path or Path(exe_path).name.casefold() != DEFAULT_GAME_EXE.casefold():
        return ""
    root = Path(exe_path).parent
    if identity := _settings_game_id(root):
        return identity
    if identity := _folder_game_id(root):
        return identity
    installs = discover_client_installs() if installs is None else installs
    for gid, install in installs.items():
        if install.path and str(root).casefold() == str(Path(install.path)).casefold():
            return gid
    return ""


def _neowiz_registered_games() -> list[tuple[str, str, str]]:
    """Return (game_id, install_path, exe_name) sorted by id from HKCU registration."""
    if os.name != "nt":
        return []

    try:
        import winreg
    except Exception:
        return []

    try:
        root_key = winreg.OpenKey(winreg.HKEY_CURRENT_USER, NEOWIZ_STARTER_KEY)
    except OSError:
        return []

    games: list[tuple[str, str, str]] = []
    with root_key:
        index = 0
        while True:
            try:
                subkey_name = winreg.EnumKey(root_key, index)
            except OSError:
                break
            index += 1
            if not subkey_name.isdigit():
                continue
            try:
                with winreg.OpenKey(root_key, subkey_name) as game_key:
                    install_path = str(winreg.QueryValueEx(game_key, "path")[0]).strip()
                    execute = str(winreg.QueryValueEx(game_key, "execute")[0] or "").strip()
            except OSError:
                continue
            if install_path:
                games.append((subkey_name, install_path, execute))
    return sorted(games)


def find_running_game_path(env: dict[str, str] | None = None) -> str:
    return _find_running_executable_path(get_game_exe_names(env))


def find_running_launcher_path(env: dict[str, str] | None = None) -> str:
    return _find_running_executable_path(get_launcher_exe_names(env))


def _find_running_executable_path(exe_names: Iterable[str]) -> str:
    allowed_names = {name.lower() for name in exe_names}
    try:
        import psutil
    except Exception:
        return ""

    for proc in psutil.process_iter(["name", "exe"]):
        try:
            name = (proc.info.get("name") or "").lower()
            exe_path = proc.info.get("exe") or ""
        except (psutil.AccessDenied, psutil.NoSuchProcess, psutil.ZombieProcess):
            continue

        if name not in allowed_names and Path(exe_path).name.lower() not in allowed_names:
            continue
        path = Path(exe_path)
        if path.is_file():
            return str(path)
    return ""


def resolve_game_exe_path(
    running_path: str | os.PathLike[str] | None = None,
    env: dict[str, str] | None = None,
) -> str:
    """Resolve the game executable for diagnostics and optional direct-launch use."""
    exe_names = get_game_exe_names(env)
    explicit_game_path = _env(env, ENV_GAME_PATH, "")
    if explicit_game_path:
        env_game_path = _existing_game_path([explicit_game_path], exe_names)
        if env_game_path:
            return env_game_path

    running_game_path = find_running_game_path(env)
    if running_game_path:
        return running_game_path

    candidates: list[Path] = []
    if running_path:
        candidates.extend(_candidate_paths_from_source(running_path, exe_names))

    candidates.extend(_registered_game_candidates(exe_names))
    candidates.append(Path(get_configured_game_path(env)))
    candidates.extend(_common_install_candidates(env, exe_names))
    candidates.extend(_registry_candidate_paths(exe_names))

    return _existing_game_path(candidates, exe_names)


def resolve_launcher_exe_path(
    running_path: str | os.PathLike[str] | None = None,
    env: dict[str, str] | None = None,
) -> str:
    launcher_names = get_launcher_exe_names(env)
    explicit_launcher_path = _env(env, ENV_LAUNCHER_PATH, "")
    if explicit_launcher_path:
        launcher_path = _existing_game_path([explicit_launcher_path], launcher_names)
        if launcher_path:
            return launcher_path

    running_launcher_path = find_running_launcher_path(env)
    if running_launcher_path:
        return running_launcher_path

    candidates: list[Path] = []
    if running_path:
        candidates.extend(_candidate_paths_from_source(running_path, launcher_names))

    candidates.append(Path(get_configured_launcher_path(env)))
    candidates.extend(_registry_candidate_paths(launcher_names))
    return _existing_game_path(candidates, launcher_names)


def calculate_pc_exe_path(running_path: str | os.PathLike[str] | None) -> str:
    """Return the Starter executable that ok-script should launch."""
    return resolve_launcher_exe_path(running_path)


def seed_device_manager_game_path(device_manager, env: dict[str, str] | None = None) -> str:
    """Seed a direct game path for diagnostics; normal startup seeds the Starter."""
    path = resolve_game_exe_path(env=env)
    if path and getattr(device_manager, "config", None) is not None:
        if device_manager.config.get("pc_full_path") != path:
            device_manager.config["pc_full_path"] = path
    return path


def seed_device_manager_launch_path(device_manager, env: dict[str, str] | None = None) -> str:
    path = resolve_launcher_exe_path(env=env)
    if path and getattr(device_manager, "config", None) is not None:
        if device_manager.config.get("pc_full_path") != path:
            device_manager.config["pc_full_path"] = path
    return path


def _env(env: dict[str, str] | None, key: str, default: str) -> str:
    return (env if env is not None else os.environ).get(key, default).strip()


def _clean_path_part(value: object) -> str:
    text = str(value or "").strip().strip("\"'")
    if text.lower().endswith(".exe,0"):
        text = text[:-2]
    return text.strip()


def _existing_game_path(candidates: Iterable[Path | str], exe_names: Iterable[str]) -> str:
    allowed_names = {name.lower() for name in exe_names}
    seen: set[str] = set()
    for candidate in candidates:
        path = Path(candidate).expanduser()
        key = str(path).lower()
        if key in seen:
            continue
        seen.add(key)
        if path.name.lower() in allowed_names and path.is_file():
            return str(path)
    return ""


def _candidate_paths_from_source(
    source: str | os.PathLike[str],
    exe_names: Iterable[str],
) -> list[Path]:
    path = Path(_clean_path_part(source)).expanduser()
    candidates: list[Path] = []
    if path.suffix.lower() == ".exe":
        candidates.append(path)
        roots = [path.parent, *list(path.parents)[:5]]
    else:
        roots = [path, *list(path.parents)[:5]]

    for root in roots:
        candidates.extend(_candidate_paths_from_root(root, exe_names))
    return candidates


def _candidate_paths_from_root(root: Path, exe_names: Iterable[str]) -> list[Path]:
    candidates: list[Path] = []
    for name in exe_names:
        candidates.append(root / name)
        candidates.extend(root / folder / name for folder in CLIENT_FOLDER_NAMES.values())
    return candidates


def _registered_game_candidates(exe_names: Iterable[str]) -> list[Path]:
    candidates: list[Path] = []
    for _game_id, install_path, execute in _neowiz_registered_games():
        root = Path(install_path)
        candidates.append(root / execute)
        candidates.extend(_candidate_paths_from_root(root, exe_names))
    return candidates


def _common_install_candidates(
    env: dict[str, str] | None,
    exe_names: Iterable[str],
) -> list[Path]:
    roots = [
        Path(get_configured_install_dir(env)),
        DEFAULT_INSTALL_DIR,
    ]

    for drive in _windows_drive_roots():
        roots.append(drive / "Neowiz" / "Browndust2")

    candidates: list[Path] = []
    for root in roots:
        candidates.extend(_candidate_paths_from_root(root, exe_names))
    return candidates


def _windows_drive_roots() -> list[Path]:
    roots: list[Path] = []
    if os.name != "nt":
        return roots

    for letter in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
        drive = Path(f"{letter}:\\")
        if drive.exists():
            roots.append(drive)
    return roots


def _registry_candidate_paths(exe_names: Iterable[str]) -> list[Path]:
    candidates: list[Path] = []
    for raw_value in _registry_install_values():
        extracted = _extract_registry_path(raw_value)
        if extracted:
            candidates.extend(_candidate_paths_from_source(extracted, exe_names))
    return candidates


def _registry_install_values() -> Iterable[str]:
    if os.name != "nt":
        return []

    try:
        import winreg
    except Exception:
        return []

    hives = (winreg.HKEY_CURRENT_USER, winreg.HKEY_LOCAL_MACHINE)
    subkeys = (r"SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall",)
    views = (0, winreg.KEY_WOW64_64KEY, winreg.KEY_WOW64_32KEY)

    values: list[str] = []
    for hive in hives:
        for subkey in subkeys:
            for view in views:
                try:
                    with winreg.OpenKey(hive, subkey, 0, winreg.KEY_READ | view) as root_key:
                        count = winreg.QueryInfoKey(root_key)[0]
                        for index in range(count):
                            try:
                                app_key_name = winreg.EnumKey(root_key, index)
                                app_values = _read_registry_app_values(
                                    winreg,
                                    root_key,
                                    app_key_name,
                                )
                            except (OSError, ValueError):
                                # 注册表键名是计长字符串，可能内嵌 \x00，
                                # OpenKey 对此类名称抛 ValueError。
                                continue

                            searchable = " ".join(app_values.values()).lower()
                            if not any(token in searchable for token in REGISTRY_MATCH_TOKENS):
                                continue
                            values.extend(app_values.get(name, "") for name in REGISTRY_VALUE_NAMES)
                except OSError:
                    continue
    return [value for value in values if value]


def _read_registry_app_values(winreg, root_key, app_key_name: str) -> dict[str, str]:
    with winreg.OpenKey(root_key, app_key_name) as app_key:
        values: dict[str, str] = {}
        for value_name in ("DisplayName", *REGISTRY_VALUE_NAMES):
            try:
                value, _ = winreg.QueryValueEx(app_key, value_name)
            except OSError:
                continue
            values[value_name] = str(value)
        return values


def _extract_registry_path(value: str) -> str:
    text = _clean_path_part(value)
    if not text:
        return ""

    if text.startswith('"'):
        end = text.find('"', 1)
        if end > 1:
            return text[1:end]

    lower_text = text.lower()
    exe_index = lower_text.find(".exe")
    if exe_index >= 0:
        return text[: exe_index + 4].strip()
    return text
