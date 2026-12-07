# Detecting Scientific Conflicts with Prompting

## Project overview

This project tests whether a language model can identify and classify disagreements between scientific papers. It uses three paper pairs from Artificial Intelligence, Psychology, and Environmental Science.

For each pair, the model is prompted using two strategies:

1. **Direct prompting** — asks the model to identify and classify the conflict.
2. **Evidence-based prompting** — asks the model to compare research questions, conclusions, methods, and evidence before classifying the conflict.

The project contains six prepared experiment conditions (three pairs × two strategies), gold-label JSON files, the saved experiment outputs, and a Python script for reproducing the model runs.

## Project files

- `ai_pair.json` — gold label for the Artificial Intelligence pair.
- `psychology_pair.json` — gold label for the Psychology pair.
- `environmental_science_pair.json` — gold label for the Environmental Science pair.
- `experiment_tasks.json` — saved prompt tasks from the original notebook workflow.
- `experiment_results.json` — saved outputs from the six completed original experiments.
- `run_experiments.py` — script to rerun all six model experiments.
- `requirements.txt` — Python dependency list.

The paper inputs in the script are concise paraphrased summaries of the papers, not complete full-text papers.

## Requirements

- Python 3.9 or later
- A Google Gemini API key
- Internet connection

## Installation

Open a terminal in this project folder and run:

```bash
pip install -r requirements.txt
```

## Run the experiments

Run:

```bash
python run_experiments.py
```

When prompted, enter your Gemini API key. The key input is hidden and is not written into the source code.

The script runs both prompting strategies for all three paper pairs. It retries temporary request failures up to three times and saves progress after each successful experiment.

The newly generated results are saved as:

`experiment_results_reproduced.json`

The original `experiment_results.json` is preserved and is not overwritten.

## API-key security

Do not put your API key in this repository, in the Python source code, or in a public file. Enter it only when the script prompts for it. If a key has been exposed, revoke it and create a replacement in Google AI Studio.

## Experiment output format

Each saved result records:
- `pair_id`
- `strategy`
- `model`
- `output` containing the model's JSON response (or raw response if it could not be parsed as JSON)

## Tools used

- Google Colab and Python for experiment development and execution.
- Google Gemini API for the six model experiments.
- ChatGPT for assistance with understanding the assignment, structuring code, and documentation.
