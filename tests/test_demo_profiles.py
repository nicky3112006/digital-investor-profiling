import unittest

from demo_profiles import PRESET_PROFILES, calculate_demo_investable_capital


class DemoProfileTests(unittest.TestCase):
    def test_profiles_include_required_fictional_financial_details(self):
        self.assertEqual(set(PRESET_PROFILES), {"student", "employee", "retiree"})
        expected = {
            "student": ("陳小宇", 22, 30000, 78000, 30000),
            "employee": ("林志豪", 35, 400000, 252000, 400000),
            "retiree": ("王美玲", 58, 1200000, 744000, 1200000),
        }
        for profile_id, (name, age, planned, reserve, investable) in expected.items():
            with self.subTest(profile=profile_id):
                profile = PRESET_PROFILES[profile_id]
                self.assertEqual(profile["full_name"], name)
                self.assertEqual(profile["age"], age)
                self.assertEqual(
                    profile["monthly_expenses"] * profile["reserve_months"],
                    reserve,
                )
                self.assertEqual(
                    calculate_demo_investable_capital(profile),
                    investable,
                )

    def test_investable_amount_is_limited_by_cash_after_reserve(self):
        profile = dict(PRESET_PROFILES["student"])
        profile["planned_investment"] = 100000
        self.assertEqual(calculate_demo_investable_capital(profile), 42000)

    def test_no_investable_amount_when_reserve_exceeds_savings(self):
        profile = dict(PRESET_PROFILES["student"])
        profile["cash_savings"] = 1000
        self.assertEqual(calculate_demo_investable_capital(profile), 0)


if __name__ == "__main__":
    unittest.main()
