import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtGui import QFont  # noqa: E402
from PySide6.QtWidgets import QApplication, QLabel, QVBoxLayout, QWidget  # noqa: E402

from src.compat import text_rendering as rendering  # noqa: E402


class TextRenderingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        original = self.app.font()
        self.addCleanup(self.app.setFont, original)
        self.addCleanup(rendering.uninstall_text_rendering_policy)
        self.app.setFont(QFont("Segoe UI", 9))

    def test_hinting_override_and_upstream_preference(self):
        for value in (None, "", "none", "NONE"):
            self.assertEqual("none", rendering.choose_hinting(value))
        for value in ("default", "DEFAULT"):
            self.assertEqual("keep", rendering.choose_hinting(value))
        with self.assertLogs(rendering.logger, level="WARNING"):
            self.assertEqual("none", rendering.choose_hinting("invalid"))
        self.assertEqual("not-qapplication",
                         rendering.apply_text_rendering_policy(None)["decision"])
        self.assertEqual("keep", rendering.apply_text_rendering_policy(
            self.app, override="default")["decision"])
        self.assertEqual(QFont.PreferDefaultHinting, self.app.font().hintingPreference())
        self.assertEqual("none", rendering.apply_text_rendering_policy(
            self.app, override="none")["decision"])
        self.assertEqual(QFont.PreferNoHinting, self.app.font().hintingPreference())
        font = self.app.font()
        font.setHintingPreference(QFont.PreferFullHinting)
        self.app.setFont(font)
        self.assertEqual("upstream", rendering.apply_text_rendering_policy(
            self.app, override="none")["decision"])
        self.assertEqual(QFont.PreferFullHinting, self.app.font().hintingPreference())
        self.assertIsInstance(rendering.describe_dpi_awareness(), str)

    def test_installed_policy_is_idempotent_and_isolates_only_policy_errors(self):
        class App:
            def __init__(self, app):
                self.app = app

        original = App.__init__
        with patch("ok.App", App), patch.object(rendering, "apply_text_rendering_policy") as apply:
            self.assertTrue(rendering.install_text_rendering_policy())
            installed = App.__init__
            self.assertTrue(rendering.install_text_rendering_policy())
            self.assertIs(installed, App.__init__)
            App(self.app)
            apply.assert_called_once_with(self.app)
            apply.side_effect = RuntimeError("policy failure")
            with self.assertLogs(rendering.logger, level="WARNING"):
                self.assertIs(self.app, App(self.app).app)
            rendering.uninstall_text_rendering_policy()
            self.assertIs(original, App.__init__)
        with patch("ok.App", None), self.assertLogs(rendering.logger, level="WARNING"):
            self.assertFalse(rendering.install_text_rendering_policy())
        broken = SimpleNamespace(__init__=Mock(side_effect=RuntimeError("startup failed")))
        with patch("ok.App", broken):
            rendering.install_text_rendering_policy()
            with self.assertRaisesRegex(RuntimeError, "startup failed"):
                broken.__init__(SimpleNamespace())
            rendering.uninstall_text_rendering_policy()

    def test_kit_styles_and_repolish_preserve_application_hinting(self):
        from ok.ui.qt.kit import theme
        from ok.ui.qt.kit.theme import set_style_property

        for override, expected in (("none", QFont.PreferNoHinting),
                                   ("default", QFont.PreferDefaultHinting)):
            with self.subTest(override=override):
                self.app.setFont(QFont("Segoe UI", 9))
                rendering.apply_text_rendering_policy(self.app, override=override)
                root = QWidget()
                try:
                    theme.install(root)
                    layout = QVBoxLayout(root)
                    labels = {}
                    for role in ("subtitle", "secondary", "caption", "strong"):
                        label = QLabel("每日结算 / 选择窗口", root)
                        set_style_property(label, "role", role)
                        layout.addWidget(label)
                        label.ensurePolished()
                        labels[role] = label
                        self.assertEqual(expected, label.font().hintingPreference())
                    self.assertEqual(15, labels["subtitle"].font().pixelSize())
                    self.assertEqual(600, labels["subtitle"].font().weight())
                    self.assertIn(labels["secondary"].font().pixelSize(), (12, 13))
                    set_style_property(labels["caption"], "role", "strong")
                    self.assertEqual(expected, labels["caption"].font().hintingPreference())
                finally:
                    theme.uninstall(root)
                    root.close()
                    root.deleteLater()
