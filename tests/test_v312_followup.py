import unittest
from unittest.mock import Mock, patch

from src.tasks.map_trade.models import NavigationResult, ScreenState
from src.tasks.MapTradeTask import MapTradeTask


class FailureReasonTest(unittest.TestCase):
    def run_phase(self, action, warning=""):
        task = object.__new__(MapTradeTask)
        task.config, task.info = {}, {"Warning": warning}
        task.info_set, task.log_info = task.info.__setitem__, Mock()
        task.log_warning = lambda text: task.info_set("Warning", text)
        task._save_diagnostic = Mock()
        home_result = NavigationResult(True, ScreenState.HOME)
        self.assertFalse(task._run_phases(
            Mock(), (("卖", "卖", lambda: action(task)),), return_home=lambda: home_result))
        return task.info

    def test_banner_shows_the_reason_the_phase_reported(self):
        from src.ui.failure_alert import failure_detail

        info = self.run_phase(lambda task: task.log_warning("卖：特效药不足"))
        self.assertEqual("卖", info["失败"])
        self.assertIn("停止后续阶段", info["Warning"])
        self.assertEqual("卖：特效药不足", failure_detail({"info": info}))

    def test_an_older_warning_is_not_reported_as_the_reason(self):
        from src.ui.failure_alert import failure_detail

        info = self.run_phase(lambda task: False, warning="买：旧警告")
        self.assertEqual("-", info["失败原因"])
        self.assertEqual("卖", failure_detail({"info": info}))
        self.assertEqual("卖", failure_detail({"info": {"失败": "卖"}}))
