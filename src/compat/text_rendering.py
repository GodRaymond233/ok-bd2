"""Apply the application's text hinting before Qt creates the main window."""

import ctypes
import logging
import os
import sys
from functools import wraps
from typing import Literal

logger = logging.getLogger(__name__)
ENV_OVERRIDE = "OK_BD2_TEXT_HINTING"
_installed_class = None
_installed_init = None


def choose_hinting(override: str | None = None) -> Literal["none", "keep"]:
    value = (override or "").strip().lower()
    if value == "default":
        return "keep"
    if value not in ("", "none"):
        logger.warning("Invalid %s=%r; using no hinting", ENV_OVERRIDE, override)
    return "none"


def describe_dpi_awareness() -> str:
    if sys.platform != "win32":
        return "unknown"
    try:
        user32 = ctypes.WinDLL("user32", use_last_error=True)
        get_context = user32.GetThreadDpiAwarenessContext
        get_context.argtypes = []
        get_context.restype = ctypes.c_void_p
        equal = user32.AreDpiAwarenessContextsEqual
        equal.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        equal.restype = ctypes.c_bool
        context = get_context()
        for value, name in ((-4, "per-monitor-v2"), (-3, "per-monitor-v1"),
                            (-2, "system"), (-1, "unaware"), (-5, "unaware-gdi-scaled")):
            if equal(context, ctypes.c_void_p(value)):
                return name
    except Exception:
        pass
    return "unknown"


def apply_text_rendering_policy(app, *, override: str | None = None) -> dict:
    from PySide6.QtCore import qVersion
    from PySide6.QtGui import QFont
    from PySide6.QtWidgets import QApplication

    if not isinstance(app, QApplication):
        return {"decision": "not-qapplication"}
    override = os.environ.get(ENV_OVERRIDE) if override is None else override
    preference = choose_hinting(override)
    font = app.font()
    if font.hintingPreference() != QFont.HintingPreference.PreferDefaultHinting:
        decision = "upstream"
    elif preference == "none":
        font.setHintingPreference(QFont.HintingPreference.PreferNoHinting)
        app.setFont(font)
        decision = "none"
    else:
        decision = "keep"
    diagnostics = {
        "decision": decision,
        "override": override,
        "screens": [(screen.name(), screen.devicePixelRatio(), screen.logicalDotsPerInch())
                    for screen in app.screens()],
        "qt": qVersion(),
        "platform": app.platformName(),
        "dpi_awareness": describe_dpi_awareness(),
    }
    logger.info("Qt text rendering: %s", diagnostics)
    return diagnostics


def install_text_rendering_policy() -> bool:
    import ok

    global _installed_class, _installed_init
    app_class = getattr(ok, "App", None)
    if app_class is None:
        logger.warning("Qt text rendering: ok.App is unavailable")
        return False
    original = app_class.__init__
    if getattr(original, "_ok_bd2_text_rendering_enabled", False):
        return True

    @wraps(original)
    def initialize(self, *args, **kwargs):
        original(self, *args, **kwargs)
        try:
            apply_text_rendering_policy(self.app)
        except Exception:
            logger.warning("Qt text rendering policy failed", exc_info=True)

    initialize._ok_bd2_text_rendering_enabled = True
    _installed_class, _installed_init = app_class, initialize
    app_class.__init__ = initialize
    return True


def uninstall_text_rendering_policy() -> None:
    global _installed_class, _installed_init
    if _installed_class is not None and _installed_class.__init__ is _installed_init:
        _installed_class.__init__ = _installed_init.__wrapped__
    _installed_class = _installed_init = None
