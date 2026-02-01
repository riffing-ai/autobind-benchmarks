#!/bin/bash
# Safely sources GROQ_API_KEY from autobind-agent/.env.local
# Usage:
#   ./run-bench.sh eval mmlu --model groq/llama-3.3-70b-versatile --limit 10
#   ./run-bench.sh list-models    # List available Groq models
#   ./run-bench.sh intent         # Run intent classifier eval

set -e

# Source the API key from .env.local (never copied elsewhere)
ENV_FILE="$HOME/autobind-agent/.env.local"

if [ ! -f "$ENV_FILE" ]; then
    echo "Error: $ENV_FILE not found"
    exit 1
fi

# Export only GROQ_API_KEY from .env.local
export GROQ_API_KEY=$(grep "^GROQ_API_KEY=" "$ENV_FILE" | cut -d'=' -f2-)

if [ -z "$GROQ_API_KEY" ]; then
    echo "Error: GROQ_API_KEY not found in $ENV_FILE"
    exit 1
fi

# Activate venv
cd "$(dirname "$0")"
source .venv/bin/activate

# Handle custom commands
case "$1" in
    list-models)
        python list_groq_models.py
        ;;
    intent)
        shift
        python run_intent_eval.py "$@"
        ;;
    view)
        echo "Starting Inspect View at http://localhost:7575"
        inspect view --port 7575
        ;;
    report)
        python generate_report.py
        ;;
    *)
        bench "$@"
        ;;
esac
