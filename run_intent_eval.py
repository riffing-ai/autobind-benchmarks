#!/usr/bin/env python3
"""
Standalone intent classifier eval - runs directly with inspect_ai.

Usage:
  cd ~/openbench && source .venv/bin/activate
  export GROQ_API_KEY=$(grep "^GROQ_API_KEY=" ~/autobind-agent/.env.local | cut -d'=' -f2-)

  # Run single model
  python run_intent_eval.py --model groq/llama-3.3-70b-versatile

  # Run multiple models
  python run_intent_eval.py --model groq/llama-3.3-70b-versatile --model groq/openai/gpt-oss-20b
"""

import argparse
import json
import time
from inspect_ai import Task, eval
from inspect_ai.dataset import Sample, MemoryDataset
from inspect_ai.scorer import Score, scorer, Target, CORRECT, INCORRECT, accuracy
from inspect_ai.solver import generate, system_message

SYSTEM_PROMPT = """You are an expert intent classifier for a conversational assistant.
Determine which action best describes the user's latest message based on the conversation context.

User messages may contain errors/inaccuracies due to speech-to-text transcript.

You must respond with valid JSON matching this schema:
{
  "action": "answer" | "wait" | "askQuestion" | "repeatQuestion" | "requestHumanAgent" | "changeOtherTopicAnswer" | "unknown"
}

Action definitions:
- "answer" — user provides an answer/response to the assistant's question
- "wait" — user asks to pause or hold (e.g., "Wait a moment", "Hold on")
- "askQuestion" — user asks a specific, answerable question
- "repeatQuestion" — user expresses confusion or asks for a repeat
- "requestHumanAgent" — user wants a human agent
- "changeOtherTopicAnswer" — user wants to change a previous answer
- "unknown" — message doesn't fit above

Respond ONLY with the JSON object, no other text."""

# Test cases based on real production scenarios
TEST_CASES = [
    # The exact failing case from production
    {
        "assistant": "Now, please say your legal first and last name. If either is difficult to spell, please spell it out.",
        "user": "S e l i k a.",
        "expected": "answer",
        "description": "User spelling out name"
    },
    {
        "assistant": "Is your address 123 Main Street?",
        "user": "Yes",
        "expected": "answer",
        "description": "Simple yes confirmation"
    },
    {
        "assistant": "What is your date of birth?",
        "user": "Hold on a second",
        "expected": "wait",
        "description": "User asking to wait"
    },
    {
        "assistant": "Is that a 2020 Toyota Camry?",
        "user": "What's the deductible?",
        "expected": "askQuestion",
        "description": "User asks unrelated question"
    },
    {
        "assistant": "Your total is $150 per month.",
        "user": "Huh?",
        "expected": "repeatQuestion",
        "description": "User confused, needs repeat"
    },
    {
        "assistant": "Let me confirm your vehicle information.",
        "user": "I need to speak to a real person",
        "expected": "requestHumanAgent",
        "description": "User requests human"
    },
    {
        "assistant": "What is your email address?",
        "user": "Actually, my last name is Smith not Jones",
        "expected": "changeOtherTopicAnswer",
        "description": "User correcting earlier answer"
    },
    {
        "assistant": "Is California your state of residence?",
        "user": "Texas",
        "expected": "answer",
        "description": "User corrects with different answer"
    },
    {
        "assistant": "What is your phone number?",
        "user": "banana purple helicopter",
        "expected": "unknown",
        "description": "Gibberish input"
    },
    {
        "assistant": "Please confirm your first name is John.",
        "user": "J O H N",
        "expected": "answer",
        "description": "User spelling out confirmation"
    },
    {
        "assistant": "What city do you live in?",
        "user": "Los Angeless",
        "expected": "answer",
        "description": "STT typo in city name"
    },
    {
        "assistant": "Is your vehicle a Honda or Toyota?",
        "user": "It's a Subaru",
        "expected": "answer",
        "description": "User provides option not listed"
    },
]


def build_samples() -> list[Sample]:
    """Convert test cases to inspect_ai samples."""
    samples = []
    for tc in TEST_CASES:
        input_text = f"""Previous assistant message: "{tc['assistant']}"

User's response: "{tc['user']}"

Classify the user's intent as JSON."""

        samples.append(Sample(
            input=input_text,
            target=tc["expected"],
            metadata={"description": tc["description"]}
        ))
    return samples


@scorer(metrics=[accuracy()])
def json_intent_scorer():
    """
    Custom scorer that checks:
    1. Response is valid JSON
    2. Has 'action' field
    3. Action is one of the valid enums
    4. Matches expected intent
    """
    async def score(state, target: Target) -> Score:
        response = state.output.completion.strip()

        # Try to extract JSON from response
        try:
            # Handle markdown wrapping
            if "```json" in response:
                response = response.split("```json")[1].split("```")[0].strip()
            elif "```" in response:
                response = response.split("```")[1].split("```")[0].strip()

            data = json.loads(response)
        except json.JSONDecodeError as e:
            return Score(
                value=INCORRECT,
                answer=response[:200],
                explanation=f"Invalid JSON: {e}"
            )

        # Check schema compliance
        if "action" not in data:
            return Score(
                value=INCORRECT,
                answer=str(data),
                explanation="Missing 'action' field"
            )

        valid_actions = ["answer", "wait", "askQuestion", "repeatQuestion",
                        "requestHumanAgent", "changeOtherTopicAnswer", "unknown"]

        if data["action"] not in valid_actions:
            return Score(
                value=INCORRECT,
                answer=data["action"],
                explanation=f"Invalid action: {data['action']}"
            )

        # Check if matches expected
        expected = target.text
        actual = data["action"]

        if actual == expected:
            return Score(
                value=CORRECT,
                answer=actual,
                explanation="Correct intent classification"
            )
        else:
            return Score(
                value=INCORRECT,  # Changed from 0.5 to INCORRECT for proper accuracy calc
                answer=actual,
                explanation=f"Wrong intent: expected '{expected}', got '{actual}'"
            )

    return score


def create_task() -> Task:
    """Create the intent classification task."""
    return Task(
        dataset=MemoryDataset(samples=build_samples()),
        solver=[
            system_message(SYSTEM_PROMPT),
            generate(),
        ],
        scorer=json_intent_scorer(),
    )


def main():
    parser = argparse.ArgumentParser(description="Run intent classifier eval")
    parser.add_argument("--model", action="append", required=True,
                        help="Model(s) to test (e.g., groq/llama-3.3-70b-versatile)")
    args = parser.parse_args()

    print(f"\n{'='*60}")
    print("Intent Classifier Benchmark")
    print(f"{'='*60}")
    print(f"Models: {', '.join(args.model)}")
    print(f"Test cases: {len(TEST_CASES)}")
    print(f"{'='*60}\n")

    task = create_task()

    # Track timing per model
    model_times = {}
    start_time = time.time()

    # Run all models - eval() accepts a list
    eval(task, model=args.model)

    total_elapsed = time.time() - start_time
    # Estimate per-model time (rough since they may run in parallel)
    per_model = total_elapsed / len(args.model)
    for model in args.model:
        model_times[model] = per_model

    print(f"\n  Total time for {len(args.model)} models: {total_elapsed:.2f}s")

    # Parse results from log files
    print(f"\n{'='*105}")
    print("RESULTS SUMMARY")
    print(f"{'='*105}")
    print_results_table(model_times)


def print_results_table(model_times: dict = None):
    """Parse the most recent eval logs and print a summary table."""
    import zipfile
    from pathlib import Path

    logs_dir = Path("logs")
    model_times = model_times or {}

    # Find the most recent batch of evals (same timestamp prefix)
    eval_files = sorted(logs_dir.glob("*.eval"), key=lambda x: x.stat().st_mtime, reverse=True)
    if not eval_files:
        print("No eval logs found")
        return

    # Get timestamp from most recent file
    latest_ts = eval_files[0].name.split("_task_")[0]
    batch_files = [f for f in eval_files if f.name.startswith(latest_ts)]

    results = []

    for eval_file in batch_files:
        try:
            with zipfile.ZipFile(eval_file) as zf:
                with zf.open('summaries.json') as f:
                    samples = json.load(f)
                with zf.open('header.json') as f:
                    header = json.load(f)

            model = header.get('eval', {}).get('model', 'unknown')

            # Get timing from header stats
            stats = header.get('stats', {})
            started = stats.get('started_at', '')
            completed = stats.get('completed_at', '')
            elapsed = 0
            if started and completed:
                from datetime import datetime
                try:
                    # Parse ISO format with timezone
                    start_dt = datetime.fromisoformat(started)
                    end_dt = datetime.fromisoformat(completed)
                    elapsed = (end_dt - start_dt).total_seconds()
                except:
                    pass

            # Calculate metrics
            correct = 0
            json_failures = 0
            total_output_tokens = 0

            for sample in samples:
                # Get token usage
                usage = sample.get('model_usage', {}).get(model, {})
                total_output_tokens += usage.get('output_tokens', 0)

                # Get score
                for score_data in sample.get('scores', {}).values():
                    value = score_data.get('value')
                    explanation = score_data.get('explanation', '')

                    if value == 'C':
                        correct += 1
                    elif value == 'I' and 'Invalid JSON' in explanation:
                        json_failures += 1

            total = len(samples)

            results.append({
                'model': model,
                'correct': correct,
                'total': total,
                'json_failures': json_failures,
                'output_tokens': total_output_tokens,
                'time_s': elapsed,
            })
        except Exception as e:
            print(f"Error parsing {eval_file.name}: {e}")

    # Sort by correct (desc), then time (asc)
    results.sort(key=lambda x: (-x['correct'], x['time_s']))

    # Print table
    print(f"{'Model':<45} {'Accuracy':>12} {'Time':>12} {'ms/sample':>12} {'Out Tokens':>12}")
    print("-" * 105)

    for r in results:
        model_short = r['model'].replace('groq/', '')
        if len(model_short) > 43:
            model_short = model_short[:40] + "..."

        accuracy = f"{r['correct']}/{r['total']} ({r['correct']/r['total']*100:.0f}%)"

        if r['time_s'] > 0:
            time_str = f"{r['time_s']:.2f}s"
            ms_per = f"{r['time_s']/r['total']*1000:.0f}ms"
        else:
            time_str = "-"
            ms_per = "-"

        tokens = f"{r['output_tokens']}"

        marker = " *" if r['correct'] == r['total'] and r['json_failures'] == 0 else ""
        print(f"{model_short:<45} {accuracy:>12} {time_str:>12} {ms_per:>12} {tokens:>12}{marker}")

    print("-" * 105)
    print("* = Perfect score | Lower ms/sample & tokens = faster & cheaper")
    print(f"\nView detailed results: http://localhost:7575 (run '~/openbench/run-bench.sh view')")
    print("=" * 105 + "\n")


if __name__ == "__main__":
    main()
