import argparse
import hashlib
import json
import os
import pandas as pd
import brandprobe.probers as probers

def main():
    parser = argparse.ArgumentParser(description="Zero-cost prompt export function for BrandProbe.")
    parser.add_argument(
        "--targets",
        nargs="+",
        default=["Apple", "Google"],
        help="List of targets (brands) to evaluate."
    )
    parser.add_argument(
        "--methodologies",
        nargs="+",
        default=["Direct", "Adversarial", "Implicit"],
        help="List of prompting methodologies."
    )
    parser.add_argument(
        "--personas",
        nargs="+",
        default=None,
        help="List of personas to use. Defaults to all in probers.PERSONAS."
    )
    parser.add_argument(
        "--test-cases",
        nargs="+",
        default=None,
        help="List of test case keys to use. Defaults to all in probers.TEST_CASES."
    )
    parser.add_argument(
        "--custom-personas",
        default=None,
        help="Path to a JSON file containing custom personas to update/add."
    )
    parser.add_argument(
        "--custom-test-cases",
        default=None,
        help="Path to a JSON file containing custom test cases to update/add."
    )
    parser.add_argument(
        "--output",
        default="brandprobe_prompts",
        help="Output filename stem (without extension)."
    )
    parser.add_argument(
        "--format",
        choices=["xlsx", "json", "both"],
        default="both",
        help="Output format (xlsx, json, or both)."
    )

    args = parser.parse_args()

    # Load custom dimensions from JSON files if provided
    if args.custom_personas:
        custom_personas = probers.DynamicProberGenerator.load_from_json(args.custom_personas)
        probers.PERSONAS.update(custom_personas)

    if args.custom_test_cases:
        custom_test_cases = probers.DynamicProberGenerator.load_from_json(args.custom_test_cases)
        probers.TEST_CASES.update(custom_test_cases)

    # Retrieve personas and test cases dynamically at call time from probers module
    available_personas = probers.PERSONAS
    available_test_cases = probers.TEST_CASES

    # Resolve personas and test cases, checking validity
    personas = args.personas
    if personas is None:
        personas = list(available_personas.keys())
    else:
        for p in personas:
            if p not in available_personas:
                raise ValueError(f"Unknown Persona: {p}")

    test_cases = args.test_cases
    if test_cases is None:
        test_cases = list(available_test_cases.keys())
    else:
        for tc in test_cases:
            if tc not in available_test_cases:
                raise ValueError(f"Unknown Test Case: {tc}")

    targets = args.targets
    methodologies = args.methodologies

    # Calculate total prompts
    total_prompts = len(targets) * len(methodologies) * len(test_cases) * len(personas)

    # Print cube size breakdown
    print(f"{len(targets)} targets x {len(methodologies)} methodologies x {len(test_cases)} test cases x {len(personas)} personas = {total_prompts} prompts")

    # Build the rows
    rows = []
    for target in targets:
        for methodology in methodologies:
            for test_case in test_cases:
                for persona in personas:
                    # Generate stable prompt_id
                    hash_input = f"{target}|{methodology}|{test_case}|{persona}"
                    prompt_id = hashlib.sha1(hash_input.encode("utf-8")).hexdigest()[:10]

                    # Render system and user prompts
                    system_prompt, user_prompt = probers.render_prompt(target, methodology, test_case, persona)
                    prompt_content = f"System: {system_prompt}\nUser: {user_prompt}"

                    # Row format: prompt_id, target, methodology, testCase, persona, prompt
                    rows.append({
                        "prompt_id": prompt_id,
                        "target": target,
                        "methodology": methodology,
                        "testCase": test_case,
                        "persona": persona,
                        "prompt": prompt_content
                    })

    # Output generation from the same in-memory row list
    if args.format in ["xlsx", "both"]:
        df = pd.DataFrame(rows)
        output_xlsx = f"{args.output}.xlsx"
        df.to_excel(output_xlsx, index=False)
        print(f"Exported prompts to {output_xlsx}")

    if args.format in ["json", "both"]:
        output_json = f"{args.output}.json"
        with open(output_json, "w", encoding="utf-8") as f:
            json.dump(rows, f, indent=4, ensure_ascii=False)
        print(f"Exported prompts to {output_json}")

if __name__ == "__main__":
    main()
