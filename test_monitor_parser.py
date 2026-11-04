import unittest
from monitor_parser import parse_monitor_readings


class TestMonitorParser(unittest.TestCase):

    def test_valid_readings(self):
        result = parse_monitor_readings(
            "HR 78, BP 120/80, SpO2 98%, TEMP 36.8 C, RR 16"
        )
        self.assertTrue(result.accepted)
        self.assertEqual(result.readings["HR"]["value"], 78)
        self.assertEqual(result.readings["BP_SYS"]["value"], 120)
        self.assertEqual(result.readings["BP_DIA"]["value"], 80)
        self.assertEqual(result.readings["SPO2"]["value"], 98)
        self.assertEqual(result.readings["TEMP"]["value"], 36.8)
        self.assertEqual(result.readings["RR"]["value"], 16)
        self.assertEqual(result.errors, [])
        self.assertEqual(result.missing, [])

    def test_out_of_range_values(self):
        result = parse_monitor_readings(
            "HR 450, BP 120/80, SpO2 150%, TEMP 36.8 C, RR 16"
        )
        self.assertFalse(result.accepted)
        self.assertTrue(result.errors)

    def test_reversed_blood_pressure(self):
        result = parse_monitor_readings(
            "HR 78, BP 80/120, SpO2 98%, TEMP 36.8 C, RR 16"
        )
        self.assertFalse(result.accepted)
        self.assertTrue(any("systolic" in e for e in result.errors))

    def test_missing_measurement(self):
        result = parse_monitor_readings("HR 78, SpO2 98%")
        self.assertIn("TEMP", result.missing)
        self.assertIn("RR", result.missing)
        self.assertTrue(result.warnings)

    def test_conflicting_heart_rates(self):
        result = parse_monitor_readings("HR 78, HR 120")
        self.assertFalse(result.accepted)
        self.assertTrue(any("conflicting" in e for e in result.errors))

    def test_fahrenheit_conversion(self):
        result = parse_monitor_readings(
            "HR 78, BP 120/80, SpO2 98%, TEMP 98.6 F, RR 16"
        )
        self.assertAlmostEqual(
            result.readings["TEMP"]["value"], 37.0, places=1
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
