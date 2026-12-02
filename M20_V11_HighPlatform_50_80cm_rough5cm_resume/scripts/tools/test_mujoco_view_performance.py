"""CPU checks for the MuJoCo desktop render and fixed-step clock helpers."""
import sys
import unittest
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

from mujoco_desktop_view import RENDER_FPS, render_dimensions
from m20_workbench import control_steps_due


class ViewerPerformanceTests(unittest.TestCase):
    def test_render_target_supersamples_canvas_and_respects_pixel_budget(self):
        width, height = render_dimensions(1440, 800)
        self.assertGreaterEqual(width, 1800)
        self.assertGreaterEqual(height, 1000)
        self.assertLessEqual(width, 2560)
        self.assertLessEqual(width, 2560)
        self.assertLessEqual(height, 1600)
        self.assertEqual(round(width / height, 2), round(1440 / 800, 2))
        self.assertEqual(RENDER_FPS, 30)

    def test_large_canvas_uses_extended_framebuffer_size(self):
        width, height = render_dimensions(1460, 1270)
        self.assertGreaterEqual(width, 1800)
        self.assertGreaterEqual(height, 1500)

    def test_control_clock_catches_up_without_changing_nominal_step(self):
        self.assertEqual(control_steps_due(1.019, 1.0, .02), (1, 1.02))
        self.assertEqual(control_steps_due(1.041, 1.0, .02), (3, 1.06))

    def test_control_clock_bounds_a_large_render_stall(self):
        self.assertEqual(control_steps_due(2.0, 1.0, .02, 4), (4, 2.02))


if __name__ == "__main__":
    unittest.main()
