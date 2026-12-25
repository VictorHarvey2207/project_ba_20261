"""UI behaviour that does not need a running API."""
import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest

HOME = str(Path(__file__).resolve().parents[1] / "app/Home.py")


class TestHome(unittest.TestCase):
    def test_area_values_survive_unit_changes(self):
        app = AppTest.from_file(HOME, default_timeout=30).run()
        app.number_input(key="living").set_value(200.0).run()
        app.radio(key="unit").set_value("sqft").run()
        self.assertAlmostEqual(app.number_input(key="living").value, 2152.78, places=2)
        app.radio(key="unit").set_value("m2").run()
        self.assertAlmostEqual(app.number_input(key="living").value, 200.0, places=2)
        self.assertFalse(app.exception)


if __name__ == "__main__":
    unittest.main()
