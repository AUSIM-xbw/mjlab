#!/usr/bin/env python3
"""Lock the planner/controller NavPolyTraj migration contract."""

import unittest

from morphi_msgs.msg import NavPolyTraj


class NavPolyTrajContractTest(unittest.TestCase):
    def test_hotel_extension_fields_and_types_are_stable(self) -> None:
        fields = NavPolyTraj.get_fields_and_field_types()
        expected_tail = {
            "use_piecewise_minco": "boolean",
            "piece_durations": "sequence<double>",
            "piece_coefficients": "sequence<double>",
            "has_terminal_rotation": "boolean",
            "terminal_rotation_start_time": "double",
            "has_start_rotation": "boolean",
            "start_rotation_end_time": "double",
        }
        self.assertEqual(
            list(fields.items())[-len(expected_tail) :], list(expected_tail.items())
        )

    def test_extension_defaults_preserve_legacy_messages(self) -> None:
        message = NavPolyTraj()
        self.assertFalse(message.use_piecewise_minco)
        self.assertEqual(list(message.piece_durations), [])
        self.assertEqual(list(message.piece_coefficients), [])
        self.assertFalse(message.has_terminal_rotation)
        self.assertEqual(message.terminal_rotation_start_time, 0.0)
        self.assertFalse(message.has_start_rotation)
        self.assertEqual(message.start_rotation_end_time, 0.0)


if __name__ == "__main__":
    unittest.main()
