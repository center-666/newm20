"""CPU checks for stair front-leg swing order independent of tread choice."""
from pathlib import Path
import importlib.util
import unittest

import torch


ROOT = Path(__file__).resolve().parents[2]
TRANSITION_PATH = ROOT / "source/rl_training/rl_training/v11_platform_transition.py"
spec = importlib.util.spec_from_file_location("v11_platform_transition_fixture", TRANSITION_PATH)
transition = importlib.util.module_from_spec(spec)
spec.loader.exec_module(transition)


def make_state():
    return {
        "previous_loaded": torch.zeros((1, 2), dtype=torch.bool),
        "previous_valid": torch.zeros((1, 2), dtype=torch.bool),
        "previous_bottom": torch.zeros((1, 2)),
        "first_swing_side": torch.full((1,), -1, dtype=torch.long),
        "first_b1_confirmed": torch.zeros((1,), dtype=torch.bool),
        "next_swing_side": torch.full((1,), -1, dtype=torch.long),
        "swing_order_violation_event": torch.zeros((1,), dtype=torch.bool),
    }


def sample(bottom, loaded):
    bottom = torch.tensor([bottom], dtype=torch.float32)
    forces = torch.zeros((1, 2, 3), dtype=torch.float32)
    forces[0, :, 2] = torch.tensor([50. if value else 0. for value in loaded])
    return bottom, forces


def update(state, bottom, loaded, first_b1=False, first_b1_side=-1):
    wheel_bottom, forces = sample(bottom, loaded)
    result = transition.front_swing_order_update(
        state, wheel_bottom, forces, torch.tensor([True]), .02,
        torch.tensor([first_b1]), torch.tensor([first_b1_side]),
    )
    return bool(result["swing_order_violation_event"].item())


class FrontSwingOrderTests(unittest.TestCase):
    def test_first_b1_then_opposite_leg_and_free_tread_choice(self):
        state = make_state()
        update(state, [.10, .10], [True, True])
        self.assertFalse(update(state, [.14, .10], [False, True]))
        self.assertFalse(update(state, [.10, .10], [True, True], first_b1=True, first_b1_side=0))

        # The opposite leg may choose any landing height. The order ledger
        # observes takeoff only and does not consume a riser index.
        update(state, [.10, .10], [True, True])
        self.assertFalse(update(state, [.10, .24], [True, False]))
        self.assertEqual(state["next_swing_side"].item(), 0)

    def test_same_side_repeat_is_a_violation(self):
        state = make_state()
        update(state, [.10, .10], [True, True])
        update(state, [.14, .10], [False, True])
        update(state, [.10, .10], [True, True], first_b1=True, first_b1_side=0)
        update(state, [.10, .10], [True, True])
        self.assertTrue(update(state, [.14, .10], [False, True]))

    def test_opposite_leg_waits_for_first_b1_support(self):
        state = make_state()
        update(state, [.10, .10], [True, True])
        update(state, [.14, .10], [False, True])
        update(state, [.10, .10], [True, True])
        self.assertTrue(update(state, [.10, .14], [True, False]))

    def test_b1_by_other_leg_reports_violation_then_resynchronizes(self):
        state = make_state()
        update(state, [.10, .10], [True, True])
        update(state, [.14, .10], [False, True])
        self.assertTrue(update(state, [.10, .10], [True, True], first_b1=True, first_b1_side=1))
        self.assertEqual(state["next_swing_side"].item(), 0)


if __name__ == "__main__":
    unittest.main()
