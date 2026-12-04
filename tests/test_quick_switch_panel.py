import unittest
from pathlib import Path
from types import SimpleNamespace

import cv2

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
