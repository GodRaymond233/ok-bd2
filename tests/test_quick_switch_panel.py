import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import cv2

from src.interaction.BD2Interaction import InputTargetChanged
from src.tasks.quick_switch_panel import QuickSwitchPanel
from src.utils.cartridge_quick_switch import KNOWN_TAB_ORDER, read_layout


class QuickSwitchLayoutTest(unittest.TestCase):
    def test_selected_text_and_border_agree_on_both_client_frames(self):
        folder = Path(__file__).parent / "fixtures" / "quick_switch"
        for panel, selected in (("life", "生活玩法游戏卡带"), ("story", "剧情游戏卡")):
            frame = cv2.imread(str(folder / f"panel_{panel}_20261204_fhd.png"))
            labels = KNOWN_TAB_ORDER[:-1]
            boxes = [SimpleNamespace(name=name, x=x - width // 2, y=818, width=width, height=28)
                     for name, x, width in zip(labels, (116, 318, 518, 719, 920, 1121, 1323),
                                               (52, 93, 108, 106, 105, 138, 138))]
            layout = read_layout(frame, boxes)
            self.assertEqual(selected, layout.selected)
            for label in KNOWN_TAB_ORDER:
                self.assertEqual(label == selected, layout.confirms(label, 0.05))
            self.assertEqual((), layout.pinned_slots)
            self.assertIsNone(read_layout(frame, boxes[:3]))
            self.assertIsNone(read_layout(frame, [*boxes, boxes[0]]))

    def test_select_relocates_only_unsent_input_and_requires_new_selection(self):
        folder = Path(__file__).parent / "fixtures" / "quick_switch"
        life, story = (cv2.imread(str(folder / f"panel_{name}_20261204_fhd.png"))
                       for name in ("life", "story"))
        boxes = [SimpleNamespace(name=name, x=x - 45, y=818, width=90, height=28)
                 for name, x in zip(KNOWN_TAB_ORDER, (116, 318, 518, 719, 920, 1121, 1323))]
        for scenario in ("selected", "absent", "missed", "unsent", "unknown", "page lost"):
            with self.subTest(scenario=scenario):
                now = [0.0]
                view = [story if scenario == "selected" else life]
                task = Mock(config={})
                task._active_time = lambda _: now[0]
                task.sleep.side_effect = lambda seconds: now.__setitem__(0, now[0] + seconds)
                vision = Mock(simplify=str)
                vision.capture.side_effect = lambda: view[0]
                vision.ocr_boxes.side_effect = lambda *_a, **_kw: (
                    [] if scenario == "page lost" else boxes
                )
                panel = QuickSwitchPanel(task, vision)

                def click(point, _shape):
                    self.assertEqual((719, 832), point)
                    if vision.click_client.call_count == 1:
                        if scenario in {"unsent", "unknown"}:
                            error = InputTargetChanged()
                            error.input_not_dispatched = scenario == "unsent"
                            raise error
                        return
                    view[0] = story

                vision.click_client.side_effect = click
                if scenario == "unknown":
                    with self.assertRaises(InputTargetChanged):
                        panel.select("剧情游戏卡")
                    self.assertEqual(1, vision.click_client.call_count)
                elif scenario == "absent":
                    self.assertFalse(panel.select("活动游戏卡"))
                    self.assertEqual("活动游戏卡", panel.absent)
                    self.assertGreaterEqual(now[0], 0.5)
                    vision.click_client.assert_not_called()
                else:
                    self.assertEqual(scenario != "page lost", panel.select("剧情游戏卡"))
                    self.assertEqual(2 if scenario in {"missed", "unsent"} else 0,
                                     vision.click_client.call_count)
