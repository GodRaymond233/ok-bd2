"""Unit tests for the pure-vision gear craft screen parser.

These tests use only unittest + numpy/OpenCV synthetic frames and lightweight
SimpleNamespace OCR boxes; they never touch the game or require OCR runtimes.
"""

import math
import unittest
from types import SimpleNamespace

import cv2
import numpy as np

from src.tasks.equipment_daily import (
    BULK_TARGET_STATE,
    DISMANTLE_BULK_CHECKBOXES,
    DISMANTLE_BULK_LEVEL_CENTERS,
    DISMANTLE_BULK_SWITCH_CENTERS,
    DISMANTLE_GRADE_FILES,
    GRID_CELL_SIZE,
    BulkControl,
    EquipmentScreen,
    dismantle_bulk_button_point,
    dismantle_bulk_n_only_ready,
    dismantle_cancel_button_point,
    dismantle_grade_points,
    unprotected_gear,
)
from src.tasks.gear_craft_vision import (
    BACK_POINT,
    CRAFT_POINT,
    FIRST_N_RECIPE_POINT,
    FIRST_N_RECIPE_POINT_NO_FOOTER,
    MAX_POINT,
    MINUS_POINT,
    PLUS_POINT,
    CraftAction,
    CraftScreen,
    read_craft_screen,
)
from src.utils.image_utils import read_template_image

WIDTH, HEIGHT = 960, 540


def make_box(name, cx, cy, width=70.0, height=24.0):
    """SimpleNamespace OCR box whose center is at normalized (cx, cy)."""
    return SimpleNamespace(
        name=name,
        x=cx * WIDTH - width / 2.0,
        y=cy * HEIGHT - height / 2.0,
        width=width,
        height=height,
    )


def make_frame(*, craft_bright=True, craft_gray=105, abort_overlap=False, grid=False):
    """Synthetic dark craft frame with a bright or grey craft button patch."""
    frame = np.full((HEIGHT, WIDTH, 3), (8, 10, 18), dtype=np.uint8)
    if craft_bright:
        fill = (224, 221, 213)  # cream, grayscale median ~219
    else:
        fill = (craft_gray, craft_gray, craft_gray)
    x0, x1 = int(0.660 * WIDTH), int(0.849 * WIDTH)
    y0, y1 = int(0.911 * HEIGHT), int(0.965 * HEIGHT)
    cv2.rectangle(frame, (x0, y0), (x1, y1), fill, thickness=-1)
    # Secondary button to the left (not the sampled region).
    cv2.rectangle(
        frame,
        (int(0.526 * WIDTH), y0),
        (int(0.651 * WIDTH), y1),
        fill if craft_bright else (craft_gray, craft_gray, craft_gray),
        thickness=-1,
    )
    if abort_overlap:
        # Bright 中止 pill overlaps the right side of the craft button on the
        # progress screen; the sampled left part must remain grey.
        cv2.rectangle(
            frame,
            (int(0.828 * WIDTH), int(0.905 * HEIGHT)),
            (int(0.931 * WIDTH), int(0.958 * HEIGHT)),
            (224, 221, 213),
            thickness=-1,
        )
    if grid:
        for row in range(2):
            for col in range(4):
                left = 0.14 + col * 0.18
                top = 0.20 + row * 0.30
                cv2.rectangle(
                    frame,
                    (int(left * WIDTH), int(top * HEIGHT)),
                    (int((left + 0.14) * WIDTH), int((top + 0.22) * HEIGHT)),
                    (60, 70, 90),
                    thickness=-1,
                )
    return frame


def _paint_normalized_box(frame, cx, cy, width, height, color):
    height_px, width_px = frame.shape[:2]
    cv2.rectangle(
        frame,
        (round((cx - width / 2) * width_px), round((cy - height / 2) * height_px)),
        (round((cx + width / 2) * width_px), round((cy + height / 2) * height_px)),
        color,
        thickness=-1,
    )


def make_n_list_frame(*, shift_y=0.0, grid=False):
    """Synthetic craft list with green N header and first-column N badges."""
    frame = make_frame(craft_bright=False, grid=grid)
    green = (80, 220, 90)
    _paint_normalized_box(frame, 0.3824, 0.7226 + shift_y, 0.0125, 0.0213, green)
    _paint_normalized_box(frame, 0.4279, 0.7608 + shift_y, 0.0099, 0.0157, green)
    _paint_normalized_box(frame, 0.4933, 0.7608 + shift_y, 0.0099, 0.0157, green)
    _paint_normalized_box(frame, 0.4279, 0.8774 + shift_y, 0.0099, 0.0157, green)
    return frame


def base_title(name="装备制作传说", cx=0.19, cy=0.045):
    return make_box(name, cx, cy, width=120, height=24)


def quantity_boxes(qty_text="2000个", title=True):
    result = []
    if title:
        result.append(base_title())
    result.extend([
        make_box("N佣兵剑", 0.158, 0.094),
        make_box("拥有0个", 0.148, 0.162),
        make_box("查看概率", 0.493, 0.105),
        make_box("所需材料", 0.140, 0.641),
        make_box("404985/6000 98877/6000", 0.165, 0.737, width=180),
        make_box("MIN", 0.159, 0.835),
        make_box("-10", 0.231, 0.835),
        make_box("+10", 0.303, 0.835),
        make_box("MAX", 0.375, 0.835),
        make_box(qty_text, 0.267, 0.889),
        make_box("强化设置", 0.588, 0.935),
        make_box("制作6,000", 0.758, 0.935),
        # Harmless OCR noise also seen in real captures/logs.
        make_box("356,631", 0.898, 0.050),
        make_box("每次进行100次制作，断开连接时退还部分材料。", 0.73, 0.852, width=250),
        make_box("十", 0.400, 0.938),
    ])
    return result


def material_boxes(materials_text, qty_text="2000个"):
    return [
        make_box(materials_text, 0.165, 0.737, width=180)
        if box.name == "404985/6000 98877/6000" else box
        for box in quantity_boxes(qty_text=qty_text)
    ]


class CraftScreenParserTest(unittest.TestCase):

    def test_bright_detail_parses_all_fields(self):
        frame = make_frame(craft_bright=True)
        screen = read_craft_screen(frame, quantity_boxes())
        self.assertIsInstance(screen, CraftScreen)
        self.assertEqual("detail", screen.kind)
        self.assertIs(True, screen.target_verified)
        self.assertEqual(0, screen.owned_count)
        self.assertEqual(2000, screen.quantity)
        self.assertEqual(((404985, 6000), (98877, 6000)), screen.materials)
        self.assertIsNone(screen.progress_done)
        self.assertIsNone(screen.progress_total)
        self.assertIsInstance(screen.craft, CraftAction)
        self.assertEqual(CRAFT_POINT, screen.craft.point)
        self.assertIs(True, screen.craft.enabled)
        self.assertEqual(6000, screen.craft.cost)
        self.assertEqual(MAX_POINT, screen.max_point)
        self.assertEqual(MINUS_POINT, screen.minus_point)
        self.assertEqual(PLUS_POINT, screen.plus_point)
        self.assertEqual(BACK_POINT, screen.back_point)
        # Static convenience wrapper returns the same parsed state.
        self.assertEqual("detail", CraftScreen.read(frame, quantity_boxes()).kind)

    def test_recipe_identity_rejects_other_grades_and_accepts_split_traditional_name(self):
        frame = make_frame(craft_bright=True)
        for wrong in ("SR佣兵剑", "R佣兵剑", "UR佣兵剑", "传说佣兵剑"):
            boxes = quantity_boxes()
            boxes[1] = make_box(wrong, 0.158, 0.094)
            with self.subTest(wrong=wrong):
                screen = read_craft_screen(frame, boxes)
                self.assertEqual("detail", screen.kind)
                self.assertIs(False, screen.target_verified)
        boxes = quantity_boxes()
        boxes[1] = make_box("N", 0.135, 0.094, width=20)
        boxes.insert(2, make_box("傭兵劍", 0.180, 0.094))
        self.assertIs(True, read_craft_screen(frame, boxes).target_verified)
        # The same name outside the recipe-name band is not identity evidence.
        boxes = quantity_boxes()
        boxes[1] = make_box("N佣兵剑", 0.158, 0.45)
        self.assertIs(False, read_craft_screen(frame, boxes).target_verified)

    def test_owned_quantity_materials_are_kept_distinct(self):
        frame = make_frame(craft_bright=False, craft_gray=85)
        boxes = quantity_boxes(qty_text="2000个")
        boxes[2] = make_box("拥有0个", 0.148, 0.162)
        boxes[5] = make_box("404985/6000", 0.137, 0.738)
        boxes[6] = make_box("98877/6000", 0.196, 0.738)
        # Extra numeric OCR text in unrelated regions must not become owned/qty.
        boxes.append(make_box("传说佣兵剑×100", 0.178, 0.461))
        boxes.append(make_box("99999/777", 0.50, 0.50))
        screen = read_craft_screen(frame, boxes)
        self.assertEqual("detail", screen.kind)
        self.assertEqual(0, screen.owned_count)
        self.assertEqual(2000, screen.quantity)
        self.assertEqual(((404985, 6000), (98877, 6000)), screen.materials)
        self.assertEqual(6000, screen.craft.cost)
        self.assertIs(False, screen.craft.enabled)

    def test_grey_detail_without_reward_is_disabled_detail(self):
        frame = make_frame(craft_bright=False, craft_gray=85)
        boxes = quantity_boxes()
        # OCR only saw the bare craft label, no cost number.
        boxes = [make_box("制作", 0.747, 0.935) if b.name == "制作6,000" else b for b in boxes]
        screen = read_craft_screen(frame, boxes)
        self.assertEqual("detail", screen.kind)
        self.assertIs(False, screen.craft.enabled)
        self.assertIsNone(screen.craft.cost)
        self.assertEqual(CRAFT_POINT, screen.craft.point)

    def test_progress_parses_fraction_and_grey_craft_despite_abort_overlap(self):
        frame = make_frame(craft_bright=False, craft_gray=105, abort_overlap=True)
        boxes = quantity_boxes()
        boxes = [base_title("装备制作", cx=0.18) if b.name == "装备制作传说" else b for b in boxes]
        boxes.extend([
            make_box("✓ 成就", 0.245, 0.045),
            make_box("铁匠9 完成！", 0.739, 0.045),
            make_box("进行中…600/2000", 0.50, 0.592, width=140),
            make_box("中止", 0.879, 0.929),
        ])
        screen = read_craft_screen(frame, boxes)
        self.assertEqual("progress", screen.kind)
        self.assertEqual(600, screen.progress_done)
        self.assertEqual(2000, screen.progress_total)
        self.assertEqual(0, screen.owned_count)
        self.assertEqual(2000, screen.quantity)
        self.assertEqual(((404985, 6000), (98877, 6000)), screen.materials)
        self.assertEqual(6000, screen.craft.cost)
        self.assertEqual(CRAFT_POINT, screen.craft.point)
        self.assertIs(False, screen.craft.enabled)
        self.assertIsNotNone(screen.max_point)
        self.assertIsNotNone(screen.minus_point)
        self.assertIsNotNone(screen.plus_point)
        self.assertIsNotNone(screen.back_point)

    def test_progress_fraction_can_be_split_across_boxes(self):
        frame = make_frame(craft_bright=False, craft_gray=105, abort_overlap=True)
        boxes = [
            base_title("装备制作"),
            make_box("拥有0个", 0.148, 0.162),
            make_box("404985/6000 98877/6000", 0.165, 0.737),
            make_box("2000个", 0.267, 0.889),
            make_box("制作6,000", 0.758, 0.935),
            make_box("进行中…", 0.465, 0.592),
            make_box("600 / 2000", 0.53, 0.592),
        ]
        screen = read_craft_screen(frame, boxes)
        self.assertEqual("progress", screen.kind)
        self.assertEqual((600, 2000), (screen.progress_done, screen.progress_total))
        self.assertIs(False, screen.craft.enabled)

    def test_completed_reward_overlay_is_result_then_fades_to_detail(self):
        frame = make_frame(craft_bright=False, craft_gray=85)
        boxes = [
            base_title(),
            make_box("拥有2000个", 0.152, 0.162),
            make_box("+", 0.192, 0.162),
            make_box("所需材料", 0.140, 0.641),
            make_box("398985/3", 0.141, 0.739),
            make_box("92877/3", 0.199, 0.739),
            make_box("MIN", 0.159, 0.835),
            make_box("MAX", 0.375, 0.835),
            make_box("1个", 0.267, 0.889),
            make_box("强化设置", 0.588, 0.935),
            make_box("制作", 0.747, 0.935),
        ]
        rewards = [
            make_box("传说佣兵剑×100", 0.178, 0.461),
            make_box("顶级佣兵剑×304", 0.178, 0.515),
            make_box("高级佣兵剑×548", 0.178, 0.569),
            make_box("佣兵剑×1048", 0.170, 0.623),
        ]
        screen = read_craft_screen(frame, boxes + rewards)
        self.assertEqual("result", screen.kind)
        self.assertEqual(2000, screen.owned_count)
        self.assertEqual(1, screen.quantity)
        self.assertEqual(((398985, 3), (92877, 3)), screen.materials)
        self.assertIs(False, screen.craft.enabled)
        self.assertIsNone(screen.craft.cost)
        self.assertEqual(CRAFT_POINT, screen.craft.point)
        self.assertIsNone(screen.progress_done)
        self.assertIsNone(screen.progress_total)

        # Reward list disappears while owned count/button stay as observed:
        # this is now an ordinary (disabled) detail screen.
        faded = read_craft_screen(frame, boxes)
        self.assertEqual("detail", faded.kind)
        self.assertEqual(2000, faded.owned_count)
        self.assertEqual(1, faded.quantity)
        self.assertIs(False, faded.craft.enabled)
        self.assertIsNone(faded.craft.cost)

    def test_list_recognized_by_top_title_and_go_to_equipment_marker(self):
        frame = make_frame(craft_bright=False)
        boxes = [
            base_title("装备制作"),
            make_box("立刻前往装备", 0.50, 0.86),
            make_box("传说", 0.50, 0.25),
        ]
        screen = read_craft_screen(frame, boxes)
        self.assertEqual("list", screen.kind)
        self.assertIsNone(screen.owned_count)
        self.assertIsNone(screen.quantity)
        self.assertEqual((), screen.materials)
        self.assertIsNone(screen.craft.point)
        self.assertIsNone(screen.craft.enabled)
        self.assertIsNone(screen.craft.cost)
        self.assertIsNone(screen.max_point)
        self.assertIsNone(screen.minus_point)
        self.assertIsNone(screen.plus_point)
        self.assertIsNotNone(screen.back_point)

    def test_list_fallback_detects_equipment_grid(self):
        frame = make_frame(craft_bright=False, grid=True)
        boxes = [base_title("装备制作")]
        screen = read_craft_screen(frame, boxes)
        self.assertEqual("list", screen.kind)
        self.assertIsNone(screen.owned_count)
        self.assertIsNone(screen.craft.point)

    def test_list_without_footer_tracks_first_n_card_dynamically(self):
        frame = make_n_list_frame(grid=True)
        boxes = [base_title("装备制作")]
        screen = read_craft_screen(frame, boxes)
        self.assertEqual("list", screen.kind)
        point = screen.first_n_recipe_point
        self.assertIsNotNone(point)
        self.assertAlmostEqual(point[0], 0.4065, delta=0.003)
        self.assertAlmostEqual(point[1], 0.8005, delta=0.003)

    def test_list_with_footer_tracks_shifted_first_n_card_dynamically(self):
        frame = make_n_list_frame(shift_y=-69.0 / 1080.0)
        boxes = [
            base_title("装备制作"),
            make_box("立刻前往装备", 0.50, 0.94),
        ]
        screen = read_craft_screen(frame, boxes)
        self.assertEqual("list", screen.kind)
        point = screen.first_n_recipe_point
        self.assertIsNotNone(point)
        self.assertAlmostEqual(point[0], 0.4065, delta=0.003)
        self.assertAlmostEqual(point[1], 0.7364, delta=0.003)

    def test_list_without_green_pixels_falls_back_by_footer_presence(self):
        footer_frame = make_frame(craft_bright=False)
        with_footer = read_craft_screen(
            footer_frame,
            [base_title("装备制作"), make_box("立刻前往装备", 0.50, 0.94)],
        )
        self.assertEqual("list", with_footer.kind)
        self.assertEqual(FIRST_N_RECIPE_POINT, with_footer.first_n_recipe_point)

        no_footer = read_craft_screen(
            make_frame(craft_bright=False, grid=True),
            [base_title("装备制作")],
        )
        self.assertEqual("list", no_footer.kind)
        self.assertEqual(
            FIRST_N_RECIPE_POINT_NO_FOOTER, no_footer.first_n_recipe_point,
        )

    def test_footer_craft_text_is_not_mistaken_for_top_title(self):
        frame = make_frame(craft_bright=False)
        boxes = [
            make_box("装备", 0.10, 0.05),
            make_box("装备制作", 0.50, 0.95),
            make_box("立刻前往装备", 0.72, 0.95),
        ]
        screen = read_craft_screen(frame, boxes)
        self.assertEqual("unknown", screen.kind)
        self.assertIsNone(screen.max_point)
        self.assertIsNone(screen.craft.point)

    def test_noise_whitespace_fullwidth_and_defensive_boxes(self):
        frame = make_frame(craft_bright=True)
        boxes = [
            make_box("  装 备 制 作 传 说  ", 0.19, 0.045),
            make_box(" 拥 有 2,000 个 ", 0.152, 0.162),
            make_box(
                " ４０４９８５ ／ ６０００   ９８８７７ ／ ６０００ ", 0.165, 0.737, width=180,
            ),
            make_box("MAX", 0.375, 0.835),
            make_box(" 2 0 0 0 个 ", 0.267, 0.889),
            make_box("制作 6,000", 0.758, 0.935),
            # Invalid boxes: missing/empty names, bad geometry, non-finite.
            SimpleNamespace(name=None, x=0, y=0, width=10, height=10),
            SimpleNamespace(name="", x=0, y=0, width=10, height=10),
            SimpleNamespace(name="拥有1个", x=1, y=1, width=0, height=10),
            SimpleNamespace(name="2000个", x=float("nan"), y=1, width=10, height=10),
            SimpleNamespace(name="制作9", x=1, y=1, width=10, height=-3),
            object(),
        ]
        screen = read_craft_screen(frame, boxes)
        self.assertEqual("detail", screen.kind)
        self.assertEqual(2000, screen.owned_count)
        self.assertEqual(2000, screen.quantity)
        self.assertEqual(((404985, 6000), (98877, 6000)), screen.materials)
        self.assertEqual(6000, screen.craft.cost)
        self.assertIs(True, screen.craft.enabled)

    def test_glued_materials_split_with_quantity_and_keep_insufficient_have(self):
        frame = make_frame(craft_bright=True)
        cases = [
            ("399360/600093192/6000", "2000个",
             ((399360, 6000), (93192, 6000))),
            ("399,360/6,00093,192/6,000", "2000个",
             ((399360, 6000), (93192, 6000))),
            ("100/600093192/6000", "2000个",
             ((100, 6000), (93192, 6000))),
            ("399360/600093192/600012345/6000", "2000个",
             ((399360, 6000), (93192, 6000), (12345, 6000))),
            ("399360/393192/3", "1个",
             ((399360, 3), (93192, 3))),
        ]
        for materials_text, qty_text, expected in cases:
            with self.subTest(materials=materials_text, qty=qty_text):
                screen = read_craft_screen(
                    frame, material_boxes(materials_text, qty_text))
                self.assertEqual("detail", screen.kind)
                self.assertEqual(expected, screen.materials)
        insufficient = read_craft_screen(
            frame, material_boxes("100/600093192/6000"))
        self.assertLess(insufficient.materials[0][0],
                        insufficient.materials[0][1])

    def test_ambiguous_or_unsupported_glued_materials_are_rejected(self):
        frame = make_frame(craft_bright=True)
        # quantity=1 leaves multiple valid prefixes and none matches last_need=7.
        ambiguous = read_craft_screen(
            frame, material_boxes("100/393192/7", "1个"))
        self.assertEqual((), ambiguous.materials)
        self.assertNotIn((100, 393192), ambiguous.materials)
        # quantity=2000 still leaves two valid multiples of 2000 in the middle;
        # neither equals last_need=6000, so the run must be rejected.
        ambiguous = read_craft_screen(
            frame, material_boxes("999999999999/200020004000/6000"))
        self.assertEqual((), ambiguous.materials)
        # Without a parsed quantity a glued run is not split speculatively.
        no_quantity_boxes = [
            box for box in material_boxes("399360/600093192/6000")
            if box.name != "2000个"
        ]
        self.assertEqual((),
                         read_craft_screen(frame, no_quantity_boxes).materials)

    def test_spaced_progress_and_title_are_normalized(self):
        frame = make_frame(craft_bright=False, craft_gray=105, abort_overlap=True)
        boxes = [
            make_box(" 装 备 制 作 ", 0.18, 0.045),
            make_box("拥 有 0 个", 0.148, 0.162),
            make_box("进行中 … 6 0 0 / 2 0 0 0", 0.50, 0.592, width=150),
            make_box("2000 个", 0.267, 0.889),
            make_box("制作 6,000", 0.758, 0.935),
        ]
        screen = read_craft_screen(frame, boxes)
        self.assertEqual("progress", screen.kind)
        self.assertEqual((600, 2000), (screen.progress_done, screen.progress_total))
        self.assertEqual(0, screen.owned_count)
        self.assertEqual(2000, screen.quantity)
        self.assertEqual(6000, screen.craft.cost)
        self.assertIs(False, screen.craft.enabled)

    def test_empty_or_unusable_input_returns_unknown_without_raising(self):
        screen = read_craft_screen(None, None)
        self.assertEqual("unknown", screen.kind)
        self.assertIsNone(screen.owned_count)
        self.assertIsNone(screen.quantity)
        self.assertEqual((), screen.materials)
        self.assertEqual(CraftAction(), screen.craft)
        self.assertIsNone(screen.max_point)
        self.assertIsNone(screen.back_point)

        screen = read_craft_screen(np.zeros((8, 8, 3), dtype=np.uint8), [])
        self.assertEqual("unknown", screen.kind)
        self.assertIsNone(screen.craft.enabled)

    def test_layout_points_are_normalized_and_match_measured_capture(self):
        for point in (MAX_POINT, MINUS_POINT, PLUS_POINT, BACK_POINT, CRAFT_POINT):
            self.assertEqual(2, len(point))
            for value in point:
                self.assertTrue(math.isfinite(value))
                self.assertGreater(value, 0.0)
                self.assertLess(value, 1.0)
        # Measured from the supplied 2730x1535 screenshots (MAX OCR box center).
        self.assertAlmostEqual(0.376, MAX_POINT[0], delta=0.005)
        self.assertAlmostEqual(0.836, MAX_POINT[1], delta=0.005)


class DismantleGradeVisionTests(unittest.TestCase):
    @staticmethod
    def _grid_frame(grade, *, alpha, rows=2, columns=3):
        templates = {
            name: read_template_image(path) for name, path in DISMANTLE_GRADE_FILES.items()
        }
        frame = np.full((1080, 1920, 3), 40, dtype=np.uint8)
        tile = templates[grade]
        tile = cv2.convertScaleAbs(tile, alpha=alpha)
        height, width = tile.shape[:2]
        for row in range(rows):
            for column in range(columns):
                cx = 821 + column * 126
                cy = 164 + row * 126
                frame[cy - height // 2 : cy - height // 2 + height,
                      cx - width // 2 : cx - width // 2 + width] = tile
        return frame, templates

    def test_dim_n_grade_cards_are_detected_on_real_card_grid(self):
        frame, templates = self._grid_frame("N", alpha=0.58)
        points = dismantle_grade_points(frame, templates, ("N",))
        self.assertEqual(len(points), 6)
        for row in range(2):
            for column in range(3):
                expected = ((821 + column * 126 - 40) / 1920, (164 + row * 126 + 44) / 1080)
                self.assertTrue(
                    any(abs(point[0] - expected[0]) < 0.002
                        and abs(point[1] - expected[1]) < 0.003 for point in points),
                    (row, column, expected, points),
                )
        self.assertEqual([], dismantle_grade_points(frame, templates, ("R",)))
        self.assertEqual([], dismantle_grade_points(frame, templates, ("SR",)))

    def test_bright_grade_cards_keep_existing_detection(self):
        frame, templates = self._grid_frame("N", alpha=1.0)
        self.assertEqual(6, len(dismantle_grade_points(frame, templates, ("N",))))
        frame, templates = self._grid_frame("R", alpha=1.0)
        self.assertEqual(6, len(dismantle_grade_points(frame, templates, ("R",))))
        self.assertEqual([], dismantle_grade_points(frame, templates, ("N",)))


class UnprotectedGearVisionTests(unittest.TestCase):
    @staticmethod
    def _draw_card(frame, row, column, kind, *, alpha=0.58):
        """Draw one selection-page card at the real 8-column badge grid."""
        height, width = frame.shape[:2]
        cell_w, cell_h = GRID_CELL_SIZE
        templates = {
            name: read_template_image(path) for name, path in DISMANTLE_GRADE_FILES.items()
        }
        badge_x, badge_y = 821 + column * 126, 164 + row * 126
        cv2.rectangle(
            frame,
            (badge_x - 105, badge_y - 25),
            (badge_x + 19, badge_y + 95),
            (45, 45, 45),
            thickness=-1,
        )
        tile = cv2.convertScaleAbs(templates["N"], alpha=alpha)
        tile_h, tile_w = tile.shape[:2]
        left, top = badge_x - tile_w // 2, badge_y - tile_h // 2
        frame[top : top + tile_h, left : left + tile_w] = tile
        point = ((badge_x - 40) / width, (badge_y + 44) / height)
        slot_x = round((point[0] - 0.34 * cell_w) * width)
        slot_y = round((point[1] - 0.345 * cell_h) * height)
        cv2.rectangle(
            frame,
            (slot_x - 12, slot_y - 12),
            (slot_x + 12, slot_y + 12),
            (48, 48, 48),
            thickness=-1,
        )
        if kind == "sword":
            cv2.line(frame, (slot_x - 7, slot_y + 7), (slot_x + 7, slot_y - 7),
                     (160, 160, 160), 2)
            cv2.line(frame, (slot_x - 4, slot_y + 1), (slot_x + 1, slot_y + 6),
                     (160, 160, 160), 2)
        elif kind == "armor":
            cv2.rectangle(frame, (slot_x - 7, slot_y - 7), (slot_x + 7, slot_y + 6),
                          (160, 160, 160), 2)
            cv2.line(frame, (slot_x - 7, slot_y - 1), (slot_x + 7, slot_y - 1),
                     (160, 160, 160), 2)
        elif kind == "helmet":
            cv2.ellipse(frame, (slot_x, slot_y), (7, 8), 0, 180, 360,
                        (160, 160, 160), 2)
            cv2.line(frame, (slot_x, slot_y), (slot_x, slot_y + 7),
                     (160, 160, 160), 2)
        elif kind == "accessory":
            points = np.array([
                [slot_x, slot_y - 8],
                [slot_x + 7, slot_y],
                [slot_x, slot_y + 8],
                [slot_x - 7, slot_y],
            ], dtype=np.int32)
            cv2.polylines(frame, [points], True, (160, 160, 160), 2)
        elif kind == "glove":
            for offset in (-4, -1, 2, 5):
                cv2.line(frame, (slot_x + offset, slot_y - 8),
                         (slot_x + offset, slot_y + 2), (160, 160, 160), 1)
            cv2.line(frame, (slot_x - 5, slot_y + 4), (slot_x + 6, slot_y + 4),
                     (160, 160, 160), 2)
        elif kind == "equipped":
            # Coloured, filled circular portrait; wide enough to stay under the
            # filled-area cap so the colour/neutrality check is exercised too.
            cv2.circle(frame, (slot_x, slot_y), 10, (80, 160, 230), -1)
            cv2.circle(frame, (slot_x - 2, slot_y - 2), 2, (230, 230, 230), -1)
        elif kind == "locked":
            cv2.line(frame, (slot_x - 7, slot_y + 7), (slot_x + 7, slot_y - 7),
                     (160, 160, 160), 2)
            cv2.line(frame, (slot_x - 4, slot_y + 1), (slot_x + 1, slot_y + 6),
                     (160, 160, 160), 2)
            lock_x = round((point[0] - 0.35 * cell_w) * width)
            lock_y = round((point[1] - 0.08 * cell_h) * height)
            cv2.rectangle(frame, (lock_x - 5, lock_y - 3), (lock_x + 5, lock_y + 5),
                          (170, 170, 170), -1)
            cv2.circle(frame, (lock_x, lock_y - 3), 4, (170, 170, 170), 2)
        else:
            raise ValueError(kind)
        return point

    def test_normal_type_icons_are_accepted_without_category_tabs(self):
        frame = np.full((1080, 1920, 3), 24, dtype=np.uint8)
        kinds = ("sword", "armor", "helmet", "accessory", "glove")
        expected = [
            self._draw_card(frame, 0, column, kind, alpha=0.58 if column % 2 else 1.0)
            for column, kind in enumerate(kinds)
        ]
        templates = {
            name: read_template_image(path) for name, path in DISMANTLE_GRADE_FILES.items()
        }
        detected = dismantle_grade_points(frame, templates, ("N",))
        self.assertEqual(len(expected), len(detected))
        for point in expected:
            self.assertTrue(unprotected_gear(frame, point), point)

    def test_equipped_and_locked_cards_are_rejected(self):
        frame = np.full((1080, 1920, 3), 24, dtype=np.uint8)
        normal = self._draw_card(frame, 0, 0, "sword", alpha=0.58)
        equipped = self._draw_card(frame, 0, 1, "equipped", alpha=0.58)
        locked = self._draw_card(frame, 0, 2, "locked", alpha=0.58)
        self.assertTrue(unprotected_gear(frame, normal))
        self.assertFalse(unprotected_gear(frame, equipped))
        self.assertFalse(unprotected_gear(frame, locked))
        # The raw grade detector still finds all three cards: rejection must
        # come from the equipped/locked status filter, not from hiding N cards.
        templates = {
            name: read_template_image(path) for name, path in DISMANTLE_GRADE_FILES.items()
        }
        detected = dismantle_grade_points(frame, templates, ("N",))
        self.assertEqual(3, len(detected))


class EquipmentCraftEntryTests(unittest.TestCase):
    @staticmethod
    def _frame(*, craft_bright=True):
        frame = np.full((HEIGHT, WIDTH, 3), 24, dtype=np.uint8)

        def paint(x0, x1, y0, y1, color):
            cv2.rectangle(
                frame,
                (int(x0 * WIDTH), int(y0 * HEIGHT)),
                (int(x1 * WIDTH), int(y1 * HEIGHT)),
                color,
                thickness=-1,
            )

        craft_color = (238, 238, 238) if craft_bright else (58, 58, 58)
        paint(0.60, 0.70, 0.925, 0.972, craft_color)
        paint(0.71, 0.82, 0.925, 0.972, (238, 238, 238))
        paint(0.835, 0.94, 0.925, 0.972, (238, 238, 238))
        return frame

    @staticmethod
    def _boxes(extra=()):
        return [
            make_box("装备 120/500", 0.15, 0.05, width=140, height=30),
            make_box("查看详情", 0.33, 0.05, width=80, height=24),
            make_box("装备制作", 0.6521, 0.9516, width=96, height=28),
            make_box("一键强化", 0.7626, 0.9523, width=96, height=28),
            make_box("一键分解", 0.8698, 0.9516, width=96, height=28),
            *extra,
        ]

    def test_craft_entry_matches_white_button_on_equipment_bag_main(self):
        screen = EquipmentScreen(self._frame(), self._boxes())
        point = screen.craft_entry
        self.assertIsNotNone(point)
        self.assertAlmostEqual(point[0], 0.6521, delta=0.005)
        self.assertAlmostEqual(point[1], 0.9516, delta=0.005)

    def test_craft_entry_matches_white_button_without_other_toolbar_text(self):
        screen = EquipmentScreen(
            self._frame(),
            [
                make_box("装备10/100", 0.15, 0.05, width=140, height=30),
                make_box("装备制作", 0.6521, 0.9516, width=96, height=28),
            ],
        )
        self.assertIsNotNone(screen.craft_entry)

    def test_craft_entry_rejects_selection_dialog_and_filter_overlay(self):
        selection = EquipmentScreen(
            self._frame(),
            self._boxes([
                make_box("请选择需要分解的装备。", 0.45, 0.915, width=220, height=28),
                make_box("0/2000", 0.40, 0.95, width=80, height=24),
            ]),
        )
        self.assertIsNone(selection.craft_entry)

        dialog = EquipmentScreen(
            self._frame(),
            self._boxes([
                make_box("取消", 0.42, 0.63, width=60, height=24),
                make_box("分解", 0.55, 0.63, width=60, height=24),
                make_box("共分解1个装备", 0.50, 0.58, width=160, height=24),
            ]),
        )
        self.assertIsNone(dialog.craft_entry)

        enhance_dialog = EquipmentScreen(
            self._frame(),
            self._boxes([make_box("强化设置", 0.588, 0.935, width=100, height=24)]),
        )
        self.assertIsNone(enhance_dialog.craft_entry)

        filtered = EquipmentScreen(
            self._frame(),
            self._boxes([make_box("装备筛选", 0.50, 0.245, width=100, height=24)]),
        )
        self.assertIsNone(filtered.craft_entry)

    def test_craft_entry_requires_white_button(self):
        screen = EquipmentScreen(self._frame(craft_bright=False), self._boxes())
        self.assertIsNone(screen.craft_entry)


def _normalized_box(name, cx, cy, width=0.03, height=0.045):
    return make_box(name, cx, cy, width=width * WIDTH, height=height * HEIGHT)


def _bulk_toolbar_frame(
    *,
    check=True,
    white_button=True,
    dots=True,
    cancel=False,
    cancel_white=True,
    red_x=True,
):
    frame = np.full((1080, 1920, 3), 20, dtype=np.uint8)
    if check:
        points = np.array([[1758, 1006], [1774, 1020], [1798, 992]], dtype=np.int32)
        cv2.polylines(frame, [points], False, (70, 220, 90), 6)
    if white_button:
        center = (round(0.8423 * 1920), round(0.9309 * 1080))
        cv2.circle(frame, center, 23, (245, 245, 245), -1)
        if dots:
            for dx in (-10, 0, 10):
                cv2.circle(frame, (center[0] + dx, center[1]), 3, (45, 45, 45), -1)
    if cancel:
        center = (round(0.8842 * 1920), round(0.9309 * 1080))
        if cancel_white:
            cv2.circle(frame, center, 23, (245, 245, 245), -1)
        if red_x:
            offset = 11
            cv2.line(
                frame,
                (center[0] - offset, center[1] - offset),
                (center[0] + offset, center[1] + offset),
                (40, 40, 225),
                5,
            )
            cv2.line(
                frame,
                (center[0] - offset, center[1] + offset),
                (center[0] + offset, center[1] - offset),
                (40, 40, 225),
                5,
            )
    return frame


def _bulk_panel_boxes(*, anchors=True, checkbox_labels=True, reward=False):
    boxes = []
    if anchors:
        boxes.extend([
            make_box("请选择需要分解的装备。", 0.45, 0.915, width=220, height=28),
            make_box("0/2000", 0.40, 0.95, width=80, height=24),
            make_box("级别", 0.5994, 0.4541, width=60, height=24),
            make_box("强化", 0.5999, 0.5376, width=60, height=24),
            make_box("存在已强化的装备", 0.7163, 0.5380, width=120, height=24),
            make_box("魔兽装备", 0.6098, 0.6122, width=80, height=24),
            make_box("存在魔兽装备", 0.7058, 0.6122, width=120, height=24),
            make_box("通用装备", 0.6104, 0.7078, width=80, height=24),
            make_box("专用装备", 0.6109, 0.8145, width=80, height=24),
        ])
    if checkbox_labels:
        boxes.extend([
            _normalized_box("普通", 0.7019, 0.6837, width=0.0230),
            _normalized_box("高级", 0.8368, 0.6837, width=0.0282),
            _normalized_box("顶级", 0.70135, 0.7328, width=0.0283),
            _normalized_box("传说", 0.84625, 0.7328, width=0.0283),
            _normalized_box("3★", 0.6998, 0.8135, width=0.0230),
            _normalized_box("4★", 0.79445, 0.8145, width=0.0199),
            _normalized_box("5★", 0.8886, 0.8145, width=0.0188),
        ])
    if reward:
        boxes.extend([
            make_box("取消", 0.42, 0.63, width=60, height=24),
            make_box("分解", 0.55, 0.63, width=60, height=24),
            make_box("分解", 0.475, 0.40, width=60, height=24),
            _normalized_box(
                "共分解3个装备。通过分解可以获得90个精炼粉末。", 0.50, 0.48, width=0.31,
            ),
        ])
    return boxes


def _bulk_panel_frame(
    *,
    levels=None,
    switches=None,
    commons=None,
    exclusives=None,
):
    levels = {} if levels is None else levels
    switches = {} if switches is None else switches
    commons = {} if commons is None else commons
    exclusives = {} if exclusives is None else exclusives
    frame = np.full((HEIGHT, WIDTH, 3), 18, dtype=np.uint8)
    for key, (cx, cy) in DISMANTLE_BULK_LEVEL_CENTERS:
        enabled = levels.get(key, key == "N")
        bw, bh = 0.0607, 0.0566
        left, top = round((cx - bw / 2) * WIDTH), round((cy - bh / 2) * HEIGHT)
        right, bottom = round((cx + bw / 2) * WIDTH), round((cy + bh / 2) * HEIGHT)
        cv2.rectangle(
            frame, (left, top), (right, bottom),
            (35, 35, 35) if enabled else (50, 50, 50), -1,
        )
        if enabled:
            cv2.rectangle(
                frame, (left, top), (right, bottom), (250, 250, 250),
                max(1, round(0.003 * HEIGHT)),
            )
    for key, (_cx, cy) in DISMANTLE_BULK_SWITCH_CENTERS:
        enabled = switches.get(key, False)
        cv2.rectangle(
            frame,
            (round(0.908 * WIDTH), round((cy - 0.014) * HEIGHT)),
            (round(0.933 * WIDTH), round((cy + 0.014) * HEIGHT)),
            (45, 45, 45), -1,
        )
        knob_x = round((0.9265 if enabled else 0.9145) * WIDTH)
        cv2.circle(
            frame, (knob_x, round(cy * HEIGHT)),
            max(2, round(0.010 * HEIGHT)), (245, 245, 245), -1,
        )
    for spec in DISMANTLE_BULK_CHECKBOXES:
        key = spec["key"]
        if key.startswith("common_"):
            enabled = commons.get(key, True)
        else:
            enabled = exclusives.get(key, False)
        x, y = spec["point"]
        half_x = max(2, round(0.0065 * WIDTH))
        half_y = max(2, round(0.011 * HEIGHT))
        cv2.rectangle(
            frame,
            (round(x * WIDTH) - half_x, round(y * HEIGHT) - half_y),
            (round(x * WIDTH) + half_x, round(y * HEIGHT) + half_y),
            (55, 195, 245) if enabled else (48, 48, 48),
            -1,
        )
    return frame


class BulkDismantleVisionTests(unittest.TestCase):
    def test_bulk_button_requires_green_check_and_white_dot_button(self):
        point = dismantle_bulk_button_point(_bulk_toolbar_frame())
        self.assertIsNotNone(point)
        self.assertAlmostEqual(point[0], 0.8423, delta=0.004)
        self.assertAlmostEqual(point[1], 0.9309, delta=0.004)
        self.assertIsNone(dismantle_bulk_button_point(_bulk_toolbar_frame(check=False)))
        self.assertIsNone(dismantle_bulk_button_point(_bulk_toolbar_frame(white_button=False)))
        self.assertIsNone(dismantle_bulk_button_point(_bulk_toolbar_frame(dots=False)))
        self.assertIsNone(dismantle_bulk_button_point(None))
        self.assertIsNone(dismantle_bulk_button_point(np.zeros((4, 4, 3), dtype=np.uint8)))

    def test_cancel_button_requires_green_check_white_button_and_red_x(self):
        frame = _bulk_toolbar_frame(cancel=True)
        point = dismantle_cancel_button_point(frame)
        self.assertIsNotNone(point)
        self.assertAlmostEqual(point[0], 0.8842, delta=0.004)
        self.assertAlmostEqual(point[1], 0.9309, delta=0.004)
        screen_frame = cv2.resize(frame, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
        screen = EquipmentScreen(screen_frame, _bulk_panel_boxes())
        self.assertIsNotNone(screen.dismantle_cancel_button)
        self.assertAlmostEqual(screen.dismantle_cancel_button[0], point[0], delta=0.001)

        self.assertIsNone(
            dismantle_cancel_button_point(_bulk_toolbar_frame(cancel=True, check=False))
        )
        self.assertIsNone(
            dismantle_cancel_button_point(_bulk_toolbar_frame(cancel=True, red_x=False))
        )
        self.assertIsNone(
            dismantle_cancel_button_point(_bulk_toolbar_frame(cancel=True, cancel_white=False))
        )
        self.assertIsNone(dismantle_cancel_button_point(None))
        self.assertIsNone(dismantle_cancel_button_point(np.zeros((4, 4, 3), dtype=np.uint8)))
        no_selection = EquipmentScreen(
            screen_frame, [make_box("装备 10/100", 0.15, 0.05)],
        )
        self.assertIsNone(no_selection.dismantle_cancel_button)
        reward_dialog = EquipmentScreen(screen_frame, _bulk_panel_boxes(reward=True))
        self.assertIsNone(reward_dialog.dismantle_cancel_button)

    def test_bulk_panel_requires_selection_page_core_anchors_and_no_reward(self):
        frame = _bulk_panel_frame()
        screen = EquipmentScreen(frame, _bulk_panel_boxes())
        self.assertTrue(screen.dismantle_bulk_panel)
        self.assertIsNotNone(screen.dismantle_bulk_state())

        reward_dialog = EquipmentScreen(frame, _bulk_panel_boxes(reward=True))
        self.assertIsNotNone(reward_dialog.dismantle_reward)
        self.assertFalse(reward_dialog.dismantle_bulk_panel)
        self.assertIsNone(reward_dialog.dismantle_bulk_state())
        self.assertIsNone(reward_dialog.dismantle_bulk_button)

        no_selection = EquipmentScreen(
            frame,
            [box for box in _bulk_panel_boxes()
             if not box.name.startswith("请选择需要") and box.name != "0/2000"],
        )
        self.assertFalse(no_selection.dismantle_bulk_panel)

        for missing in ("级别", "强化", "魔兽装备", "通用装备", "专用装备"):
            with self.subTest(missing=missing):
                boxes = [
                    box for box in _bulk_panel_boxes()
                    if box.name != missing
                ]
                # 强化 bounds exclude the longer 「存在已强化的装备」 label.
                if missing == "强化":
                    boxes = [
                        box for box in _bulk_panel_boxes()
                        if box.name not in (missing, "存在已强化的装备")
                    ]
                self.assertFalse(EquipmentScreen(frame, boxes).dismantle_bulk_panel)

    def test_bulk_state_reads_all_thirteen_controls_and_accepts_target(self):
        screen = EquipmentScreen(_bulk_panel_frame(), _bulk_panel_boxes())
        state = screen.dismantle_bulk_state()
        self.assertEqual(set(BULK_TARGET_STATE), set(state))
        for key, expected in BULK_TARGET_STATE.items():
            with self.subTest(key=key):
                self.assertIsInstance(state[key], BulkControl)
                self.assertIs(expected, state[key].enabled)
                self.assertIs(expected, state[key]["enabled"])
                self.assertEqual(state[key].point, state[key][1])
                self.assertEqual(2, len(state[key].point))
        self.assertTrue(dismantle_bulk_n_only_ready(state))
        self.assertAlmostEqual(state["N"].point[0], 0.7055, delta=0.002)
        self.assertAlmostEqual(state["common_normal"].point[0], 0.6768, delta=0.002)
        self.assertAlmostEqual(state["exclusive_5"].point[0], 0.8656, delta=0.002)

        # Missing checkbox OCR labels fall back to calibrated coordinates.
        fallback = EquipmentScreen(
            _bulk_panel_frame(), _bulk_panel_boxes(checkbox_labels=False),
        )
        fallback_state = fallback.dismantle_bulk_state()
        self.assertTrue(dismantle_bulk_n_only_ready(fallback_state))
        self.assertAlmostEqual(fallback_state["common_top"].point[0], 0.6736, delta=0.002)

    def test_bulk_n_only_ready_rejects_any_wrong_or_unknown_control(self):
        cases = (
            ("R", {"levels": {"R": True}}),
            ("UR", {"levels": {"UR": True}}),
            ("enhanced", {"switches": {"enhanced": True}}),
            ("fiend", {"switches": {"fiend": True}}),
            ("exclusive_3", {"exclusives": {"exclusive_3": True}}),
            ("common_legend", {"commons": {"common_legend": False}}),
        )
        for key, overrides in cases:
            with self.subTest(key=key):
                state = EquipmentScreen(
                    _bulk_panel_frame(**overrides), _bulk_panel_boxes(),
                ).dismantle_bulk_state()
                self.assertIs(
                    not BULK_TARGET_STATE[key], state[key].enabled,
                )
                self.assertFalse(dismantle_bulk_n_only_ready(state))

        # N unselected must also be rejected.
        state = EquipmentScreen(
            _bulk_panel_frame(levels={"N": False}), _bulk_panel_boxes(),
        ).dismantle_bulk_state()
        self.assertIs(False, state["N"].enabled)
        self.assertFalse(dismantle_bulk_n_only_ready(state))

        # Intermediate knob position is ambiguous and must never satisfy the gate.
        ambiguous_switch = _bulk_panel_frame()
        cy = round(0.5394 * HEIGHT)
        cv2.rectangle(
            ambiguous_switch,
            (round(0.908 * WIDTH), round((0.5394 - 0.014) * HEIGHT)),
            (round(0.933 * WIDTH), round((0.5394 + 0.014) * HEIGHT)),
            (45, 45, 45), -1,
        )
        cv2.circle(
            ambiguous_switch, (round(0.9205 * WIDTH), cy),
            max(2, round(0.010 * HEIGHT)), (245, 245, 245), -1,
        )
        state = EquipmentScreen(
            ambiguous_switch, _bulk_panel_boxes(),
        ).dismantle_bulk_state()
        self.assertIsNone(state["enhanced"].enabled)
        self.assertFalse(dismantle_bulk_n_only_ready(state))

        # Direct state mutations: None, missing key, non-bool never pass.
        good = EquipmentScreen(
            _bulk_panel_frame(), _bulk_panel_boxes(),
        ).dismantle_bulk_state()
        for mutated in (
            {**good, "common_normal": BulkControl(None, good["common_normal"].point)},
            {**good, "fiend": BulkControl(1, good["fiend"].point)},
            {key: value for key, value in good.items() if key != "common_legend"},
        ):
            self.assertFalse(dismantle_bulk_n_only_ready(mutated))
        self.assertFalse(dismantle_bulk_n_only_ready(None))
        self.assertFalse(dismantle_bulk_n_only_ready({}))

    def test_empty_toast_concatenates_split_boxes_sorted_by_x(self):
        frame = np.full((HEIGHT, WIDTH, 3), 24, dtype=np.uint8)
        split = EquipmentScreen(
            frame,
            [
                make_box("装备后重新尝试。", 0.56, 0.212),
                make_box("请选择", 0.425, 0.212),
            ],
        )
        self.assertTrue(split.dismantle_empty_toast)
        single = EquipmentScreen(
            frame, [make_box("请选择装备后重新尝试。", 0.50, 0.22)],
        )
        self.assertTrue(single.dismantle_empty_toast)
        three = EquipmentScreen(
            frame,
            [
                make_box("重新尝试。", 0.57, 0.23),
                make_box("请选择", 0.40, 0.23),
                make_box("装备后", 0.50, 0.23),
            ],
        )
        self.assertTrue(three.dismantle_empty_toast)
        outside_band = EquipmentScreen(
            frame, [make_box("请选择装备后重新尝试。", 0.50, 0.50)],
        )
        self.assertFalse(outside_band.dismantle_empty_toast)
        outside_x = EquipmentScreen(
            frame, [make_box("请选择装备后重新尝试。", 0.20, 0.22)],
        )
        self.assertFalse(outside_x.dismantle_empty_toast)
        unrelated = EquipmentScreen(
            frame, [make_box("请选择需要分解的装备。", 0.45, 0.915)],
        )
        self.assertFalse(unrelated.dismantle_empty_toast)
        with_interleaved_ur = EquipmentScreen(
            frame,
            [
                make_box("UR", 0.4231, 0.2681),
                make_box("请选择", 0.4527, 0.2180),
                make_box("UR", 0.4890, 0.2681),
                make_box("装备后重新尝试。", 0.5110, 0.2171),
            ],
        )
        self.assertTrue(with_interleaved_ur.dismantle_empty_toast)


if __name__ == "__main__":
    unittest.main()
