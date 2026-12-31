import os
import unittest
from copy import deepcopy
from xml.etree import ElementTree

import numpy as np
from ok.ui.qt.kit.icons import is_single_color, load_icon
from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QImage, QPainter
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import QApplication

from src.tasks.debug_registry import install_debug_tasks
from src.ui.task_icons import ICON_DIR, TASK_ICONS, release_guard


class TaskIconsTest(unittest.TestCase):
    def test_release_and_development_registrations_have_artwork(self):
        from src.config import config

        base = {key: deepcopy(config[key]) for key in ("onetime_tasks", "trigger_tasks")}
        self.assertEqual([], release_guard(base))
        debug = install_debug_tasks(deepcopy(base))
        debug_only = release_guard(debug)
        self.assertEqual(19, len(debug_only))
        self.assertIn("GearCraftFarmTask", debug_only)
        self.assertEqual(set(TASK_ICONS), {cls for key in base for _, cls in debug[key]})
        for cls, stem in TASK_ICONS.items():
            if cls != "LauncherTask":
                self.assertTrue((ICON_DIR / f"{stem}.svg").is_file(), cls)

    def test_artwork_renders_as_a_single_tint_inside_safe_area(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        app = QApplication.instance() or QApplication([])
        self.assertIsNotNone(app)
        paths = list(ICON_DIR.glob("*.svg"))
        self.assertEqual(42, len(paths))
        for path in paths:
            with self.subTest(icon=path.stem):
                root = ElementTree.parse(path).getroot()
                self.assertEqual(("1.2", "tiny"),
                                 (root.get("version"), root.get("baseProfile")))
                self.assertIn("#f2f0e9", {node.get("fill") for node in root.iter()})
                renderer = QSvgRenderer(str(path))
                self.assertTrue(renderer.isValid())
                self.assertEqual(QRectF(0, 0, 32, 32), renderer.viewBoxF())
                image = QImage(320, 320, QImage.Format_RGBA8888)
                image.fill(Qt.transparent)
                with QPainter(image) as painter:
                    renderer.render(painter)
                rgba = np.frombuffer(image.constBits(), np.uint8).reshape(320, 320, 4)
                y, x = np.where(rgba[:, :, 3] >= 128)
                self.assertGreaterEqual(min(y.min(), x.min()), 19)
                self.assertLessEqual(max(y.max(), x.max()), 300)
                self.assertTrue(is_single_color(load_icon(str(path))))
