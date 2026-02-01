# Autobind Intent Classifier Benchmarks

Benchmark Groq LLM models for intent classification accuracy, speed, and token efficiency.

## Quick Start

```bash
# Clone the repo
git clone https://github.com/riffing-ai/autobind-benchmarks.git
cd autobind-benchmarks

# Run setup (creates venv, installs dependencies)
./setup.sh

# Add your Groq API key
mkdir -p ~/autobind-agent
echo 'GROQ_API_KEY=gsk_your_key_here' > ~/autobind-agent/.env.local

# Run benchmark
./run-bench.sh intent --model groq/llama-3.3-70b-versatile

# Generate HTML report
./run-bench.sh report
```

## Commands

| Command | Description |
|---------|-------------|
| `./run-bench.sh list-models` | List all available Groq models |
| `./run-bench.sh intent --model <model>` | Run intent classifier benchmark |
| `./run-bench.sh report` | Generate HTML report (opens in browser) |
| `./run-bench.sh view` | Start inspect_ai web UI (port 7575) |

## Compare Multiple Models

```bash
./run-bench.sh intent \
  --model groq/llama-3.3-70b-versatile \
  --model groq/openai/gpt-oss-20b \
  --model groq/meta-llama/llama-4-maverick-17b-128e-instruct
```

## Sample Results

```
Model                                             Accuracy     ms/sample   Out Tokens
----------------------------------------------------------------------------------
llama-3.3-70b-versatile                       12/12 (100%)        594ms           91 *
meta-llama/llama-4-maverick-17b-128e-instruct 12/12 (100%)        983ms           91 *
openai/gpt-oss-20b                            10/12 (83%)         833ms         1281
----------------------------------------------------------------------------------
* = Perfect score | Lower ms/sample & tokens = faster & cheaper
```

## HTML Report

The `report` command generates a comprehensive HTML report with:
- Accuracy percentages and pass/fail counts
- Response time (ms/sample)
- Output token counts (cost indicator)
- Expandable per-sample results
- Color coding: green=100%, blue=90%+, red=<90%
- Winner highlighting

### WSL Users

If the report doesn't auto-open:
```bash
cp report.html /mnt/c/Users/YourName/Downloads/
explorer.exe "C:\Users\YourName\Downloads\report.html"
```

## Test Cases

The benchmark includes 12 real-world intent classification scenarios:

| Test Case | Expected Intent |
|-----------|-----------------|
| User spelling name: "S e l i k a" | `answer` |
| Simple confirmation: "Yes" | `answer` |
| Wait request: "Hold on a second" | `wait` |
| Off-topic question: "What's the deductible?" | `askQuestion` |
| Confusion: "Huh?" | `repeatQuestion` |
| Human request: "I need a real person" | `requestHumanAgent` |
| Correction: "Actually my last name is Smith" | `changeOtherTopicAnswer` |
| Gibberish: "banana purple helicopter" | `unknown` |

## Adding Test Cases

Edit `run_intent_eval.py` and add to the `TEST_CASES` list:

```python
{
    "assistant": "What is your phone number?",
    "user": "Can you repeat that?",
    "expected": "repeatQuestion",
    "description": "User asks for repeat"
},
```

## File Structure

```
├── run-bench.sh          # Entry point (handles API key securely)
├── run_intent_eval.py    # Intent classifier benchmark
├── generate_report.py    # HTML report generator
├── list_groq_models.py   # Groq model discovery
├── setup.sh              # First-time setup script
└── README.md             # This file
```

## API Key Security

Your `GROQ_API_KEY` stays in `~/autobind-agent/.env.local`. The scripts:
- Read the key at runtime via `grep`
- Export it only for the current process
- Never copy it to any file in this repo

## Requirements

- Python 3.8+
- Groq API key ([get one here](https://console.groq.com))
