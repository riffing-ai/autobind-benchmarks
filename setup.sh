#!/bin/bash
# Setup script for autobind-benchmarks
# Usage: ./setup.sh

set -e

echo "Setting up autobind-benchmarks..."

# Check for Python 3
if ! command -v python3 &> /dev/null; then
    echo "Error: python3 is required but not installed"
    exit 1
fi

# Create virtual environment
if [ ! -d ".venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv .venv
fi

# Activate and install dependencies
echo "Installing dependencies..."
source .venv/bin/activate
pip install --upgrade pip
pip install inspect_ai litellm requests

# Check for GROQ_API_KEY
if [ -f "$HOME/autobind-agent/.env.local" ]; then
    if grep -q "^GROQ_API_KEY=" "$HOME/autobind-agent/.env.local"; then
        echo "Found GROQ_API_KEY in ~/autobind-agent/.env.local"
    else
        echo "Warning: GROQ_API_KEY not found in ~/autobind-agent/.env.local"
        echo "Add it with: echo 'GROQ_API_KEY=gsk_xxx' >> ~/autobind-agent/.env.local"
    fi
else
    echo ""
    echo "Warning: ~/autobind-agent/.env.local not found"
    echo "Create it with your Groq API key:"
    echo "  mkdir -p ~/autobind-agent"
    echo "  echo 'GROQ_API_KEY=gsk_xxx' > ~/autobind-agent/.env.local"
fi

# Create logs directory
mkdir -p logs

echo ""
echo "Setup complete!"
echo ""
echo "Usage:"
echo "  ./run-bench.sh list-models                    # List available Groq models"
echo "  ./run-bench.sh intent --model groq/llama-3.3-70b-versatile"
echo "  ./run-bench.sh report                         # Generate HTML report"
echo ""
