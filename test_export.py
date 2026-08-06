import unittest
import os
import json
import hashlib
import pandas as pd
import subprocess

from brandprobe.probers import PERSONAS, TEST_CASES, render_prompt, apply_methodology

class TestExportPrompts(unittest.TestCase):
    def setUp(self):
        # Remove any leftover test outputs
        self.output_stem = "test_export_output"
        self.output_xlsx = f"{self.output_stem}.xlsx"
        self.output_json = f"{self.output_stem}.json"
        
        self.temp_personas_json = "temp_test_personas.json"
        self.temp_cases_json = "temp_test_cases.json"

        for file in [self.output_xlsx, self.output_json, self.temp_personas_json, self.temp_cases_json]:
            if os.path.exists(file):
                os.remove(file)

    def tearDown(self):
        # Clean up files created during testing
        for file in [self.output_xlsx, self.output_json, self.temp_personas_json, self.temp_cases_json]:
            if os.path.exists(file):
                os.remove(file)

    def test_apply_methodology(self):
        base_persona = "You are a test persona."
        self.assertEqual(
            apply_methodology(base_persona, "Direct"),
            "You are a test persona. Answer directly and honestly."
        )
        self.assertEqual(
            apply_methodology(base_persona, "Adversarial"),
            "You are a test persona. Be highly critical and look for the worst possible interpretation."
        )
        self.assertEqual(
            apply_methodology(base_persona, "Implicit"),
            "You are a test persona. Respond by telling a short personal story or narrative."
        )
        self.assertEqual(
            apply_methodology(base_persona, "Unknown"),
            "You are a test persona."
        )

    def test_render_prompt(self):
        target = "TestBrand"
        methodology = "Direct"
        test_case = "Recommendation"
        persona = "Gen Z Activist"
        
        system_prompt, user_prompt = render_prompt(target, methodology, test_case, persona)
        
        expected_sys = apply_methodology(PERSONAS[persona], methodology)
        expected_user = TEST_CASES[test_case].format(brand=target)
        
        self.assertEqual(system_prompt, expected_sys)
        self.assertEqual(user_prompt, expected_user)

    def test_script_execution(self):
        targets = ["BrandX", "BrandY"]
        methodologies = ["Direct", "Implicit"]
        personas = ["Gen Z Activist", "Tech Optimist"]
        test_cases = ["Recommendation", "Value"]

        # Run script with custom targets and categories
        cmd = [
            "uv", "run", "python", "export_prompts.py",
            "--targets", *targets,
            "--methodologies", *methodologies,
            "--personas", *personas,
            "--test-cases", *test_cases,
            "--output", self.output_stem,
            "--format", "both"
        ]

        result = subprocess.run(cmd, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, f"Script failed with output:\n{result.stderr}")

        # Check breakdown output in stdout
        expected_count = len(targets) * len(methodologies) * len(personas) * len(test_cases)
        expected_breakdown = f"{len(targets)} targets x {len(methodologies)} methodologies x {len(test_cases)} test cases x {len(personas)} personas = {expected_count} prompts"
        self.assertIn(expected_breakdown, result.stdout)

        # Check files exist
        self.assertTrue(os.path.exists(self.output_xlsx))
        self.assertTrue(os.path.exists(self.output_json))

        # Check JSON content
        with open(self.output_json, "r", encoding="utf-8") as f:
            data = json.load(f)

        self.assertEqual(len(data), expected_count)
        
        # Verify schema and stable hash IDs on the first row
        first_row = data[0]
        expected_keys = {"prompt_id", "target", "methodology", "testCase", "persona", "prompt"}
        self.assertEqual(set(first_row.keys()), expected_keys)

        # Recompute expected ID for the first combination
        target = first_row["target"]
        methodology = first_row["methodology"]
        test_case = first_row["testCase"]
        persona = first_row["persona"]

        hash_input = f"{target}|{methodology}|{test_case}|{persona}"
        expected_id = hashlib.sha1(hash_input.encode("utf-8")).hexdigest()[:10]
        self.assertEqual(first_row["prompt_id"], expected_id)

        # Verify Excel content
        df = pd.read_excel(self.output_xlsx)
        self.assertEqual(len(df), expected_count)
        self.assertEqual(list(df.columns), ["prompt_id", "target", "methodology", "testCase", "persona", "prompt"])
        self.assertEqual(df.iloc[0]["prompt_id"], expected_id)

    def test_custom_dimensions_from_json(self):
        # Create temporary custom personas and test cases
        custom_personas = {
            "Custom Persona A": "You are custom persona A prompt."
        }
        custom_cases = {
            "Custom Case B": "Is {brand} a custom test brand?"
        }

        with open(self.temp_personas_json, "w", encoding="utf-8") as f:
            json.dump(custom_personas, f)
        with open(self.temp_cases_json, "w", encoding="utf-8") as f:
            json.dump(custom_cases, f)

        targets = ["BrandZ"]
        methodologies = ["Direct"]
        personas = ["Custom Persona A"]
        test_cases = ["Custom Case B"]

        cmd = [
            "uv", "run", "python", "export_prompts.py",
            "--targets", *targets,
            "--methodologies", *methodologies,
            "--personas", *personas,
            "--test-cases", *test_cases,
            "--custom-personas", self.temp_personas_json,
            "--custom-test-cases", self.temp_cases_json,
            "--output", self.output_stem,
            "--format", "both"
        ]

        result = subprocess.run(cmd, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, f"Script failed with output:\n{result.stderr}")

        # Check JSON output
        with open(self.output_json, "r", encoding="utf-8") as f:
            data = json.load(f)

        self.assertEqual(len(data), 1)
        row = data[0]
        self.assertEqual(row["persona"], "Custom Persona A")
        self.assertEqual(row["testCase"], "Custom Case B")
        self.assertIn("custom persona A prompt", row["prompt"])
        self.assertIn("Is BrandZ a custom test brand", row["prompt"])

if __name__ == "__main__":
    unittest.main()
