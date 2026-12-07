"""
Assignment 1: Detecting Scientific Conflicts with Prompting

Run:
    pip install -r requirements.txt
    python run_experiments.py

The script asks for a Gemini API key securely at runtime, runs two prompting
strategies on three paper pairs, and saves experiment_results.json.
"""

import json
import re
import time
from getpass import getpass
from pathlib import Path

from google import genai

BASE_DIR = Path(__file__).resolve().parent
MODEL_NAME = "gemini-3.5-flash-lite"

PAPERS = {
    "AI_01": {
        "paper_a": """
Kaplan et al. (2020) studied scaling laws for neural language models.
They found that model performance follows power-law relationships
with model size, dataset size and compute. Their compute-optimal
analysis favoured training very large models on relatively modest
amounts of data and stopping before convergence.
""",
        "paper_b": """
Hoffmann et al. (2022) studied compute-optimal language model
training. After training over 400 models, they found that model
size and training tokens should be scaled equally. Their Chinchilla
model used 70 billion parameters and substantially more training
data than Gopher, achieving better performance.
"""
    },
    "PSY_01": {
        "paper_a": """
Strack, Martin and Stepper (1988) investigated the facial feedback
hypothesis. Participants held a pen with their teeth or lips while
rating cartoons. The researchers found stronger humour responses
under the facilitating (teeth) condition. Their second study also
suggested that facial feedback affected the affective component
rather than the cognitive component of humour responses.
""",
        "paper_b": """
Wagenmakers et al. (2016) conducted 17 independent direct
replications of Study 1 from Strack et al. (1988). Their combined
analysis included 1,894 participants. The original study reported
a difference of 0.82 points in humour ratings, whereas the
replication found a difference of only 0.03 points, with a
95% confidence interval from -0.11 to 0.16.
"""
    },
    "ENV_01": {
        "paper_a": """
Webster et al. (2005) examined tropical cyclone numbers, cyclone
days and intensity over 35 years in a period of increasing sea
surface temperatures. They reported a large increase in the number
and proportion of Category 4 and 5 cyclones, while cyclone numbers
and cyclone days decreased in most basins during the last decade.
""",
        "paper_b": """
Klotzbach (2006) examined global tropical cyclone activity over
1986 to 2005. The study found no significant change in global
net tropical cyclone activity. It reported a small increase in
Category 4 and 5 hurricanes, which the author suggested was
largely associated with improvements in observational technology.
"""
    }
}

CONFLICT_TYPES = [
    "contradictory_results",
    "methodological_disagreement",
    "replication_failure",
    "definition_scope_mismatch",
    "effect_size_disagreement",
    "outdated_information",
]


def direct_prompt(paper_a, paper_b):
    return f"""
You are a research assistant.
Read the following two scientific papers.

PAPER A:
{paper_a}

PAPER B:
{paper_b}

Identify whether the papers reach conflicting conclusions.
Return your answer as JSON with these fields:
- conflicting_claim
- conflict_type
- explanation

Use one of these conflict types:
{", ".join(CONFLICT_TYPES)}.
Do not invent evidence.
"""


def evidence_based_prompt(paper_a, paper_b):
    return f"""
You are a scientific research assistant.
Compare the following two scientific papers carefully.

PAPER A:
{paper_a}

PAPER B:
{paper_b}

Follow these steps:
1. Identify the main research question of each paper.
2. Identify the main conclusion of each paper.
3. Compare the methods and evidence supporting their conclusions.
4. Decide whether their conclusions genuinely conflict.
5. Classify the type of conflict.

Return your answer as JSON with these fields:
- conflicting_claim
- conflict_type
- explanation

Use one of these conflict types:
{", ".join(CONFLICT_TYPES)}.
Base your answer only on the supplied paper texts.
If evidence is insufficient, say so.
"""


def parse_json_response(text):
    cleaned = re.sub(r"```(?:json)?|```", "", text).strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        # Keep the model's response rather than silently discarding it.
        return {"raw_output": text}


def main():
    pair_files = [
        "ai_pair.json",
        "psychology_pair.json",
        "environmental_science_pair.json",
    ]

    for filename in pair_files:
        if not (BASE_DIR / filename).exists():
            raise FileNotFoundError(
                f"Missing {filename}. Place all three gold-label JSON files "
                "in the same folder as this script."
            )

    print("Gold-label files found.")
    api_key = getpass("Enter your Gemini API key (input hidden): ").strip()
    if not api_key:
        raise ValueError("No API key was entered.")

    client = genai.Client(api_key=api_key)
    results = []

    for pair_id, pair in PAPERS.items():
        strategies = [
            ("direct", direct_prompt),
            ("evidence_based", evidence_based_prompt),
        ]

        for strategy_name, prompt_function in strategies:
            print(f"Running: {pair_id} - {strategy_name}")
            prompt = prompt_function(pair["paper_a"], pair["paper_b"])

            for attempt in range(3):
                try:
                    response = client.models.generate_content(
                        model=MODEL_NAME,
                        contents=prompt,
                    )
                    result = parse_json_response(response.text or "")
                    results.append({
                        "pair_id": pair_id,
                        "strategy": strategy_name,
                        "model": MODEL_NAME,
                        "output": result,
                    })

                    output_path = BASE_DIR / "experiment_results_reproduced.json"
                    output_path.write_text(
                        json.dumps(results, indent=4, ensure_ascii=False),
                        encoding="utf-8",
                    )
                    print("Completed and saved.")
                    break

                except Exception as error:
                    print(f"Attempt {attempt + 1} failed: {error}")
                    if attempt == 2:
                        print("Stopping. Completed results remain saved.")
                        return
                    time.sleep(5 * (attempt + 1))

    print(f"\nFinished: {len(results)} of 6 experiments.")
    print("Reproduced results saved to experiment_results_reproduced.json")


if __name__ == "__main__":
    main()
