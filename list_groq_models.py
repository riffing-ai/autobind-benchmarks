#!/usr/bin/env python3
"""
List available Groq models.

Usage:
  cd ~/openbench && source .venv/bin/activate
  export GROQ_API_KEY=$(grep "^GROQ_API_KEY=" ~/autobind-agent/.env.local | cut -d'=' -f2-)
  python list_groq_models.py

  # Or use the helper script:
  ~/openbench/run-bench.sh list-models
"""

import os
import requests
import json
from datetime import datetime

def get_groq_models():
    """Fetch available models from Groq API."""
    api_key = os.environ.get('GROQ_API_KEY')
    if not api_key:
        raise ValueError("GROQ_API_KEY environment variable not set")

    url = 'https://api.groq.com/openai/v1/models'
    headers = {
        'Authorization': f'Bearer {api_key}',
        'Content-Type': 'application/json'
    }

    response = requests.get(url, headers=headers)
    response.raise_for_status()
    return response.json()

def main():
    print(f"\nGroq Available Models - {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print("=" * 70)

    data = get_groq_models()
    models = sorted(data.get('data', []), key=lambda x: x['id'])

    # Categorize models
    chat_models = []
    whisper_models = []
    guard_models = []
    other_models = []

    for m in models:
        model_id = m['id']
        if 'whisper' in model_id.lower():
            whisper_models.append(m)
        elif 'guard' in model_id.lower() or 'safeguard' in model_id.lower():
            guard_models.append(m)
        elif any(x in model_id.lower() for x in ['llama', 'gpt', 'qwen', 'kimi', 'mistral', 'gemma', 'allam', 'orpheus', 'compound']):
            chat_models.append(m)
        else:
            other_models.append(m)

    print("\n📝 CHAT/COMPLETION MODELS (for intent classification):")
    print("-" * 70)
    for m in chat_models:
        owned_by = m.get('owned_by', 'unknown')
        print(f"  {m['id']:<50} ({owned_by})")

    print(f"\n🛡️  SAFETY/GUARD MODELS:")
    print("-" * 70)
    for m in guard_models:
        print(f"  {m['id']}")

    print(f"\n🎤 WHISPER (STT) MODELS:")
    print("-" * 70)
    for m in whisper_models:
        print(f"  {m['id']}")

    if other_models:
        print(f"\n📦 OTHER MODELS:")
        print("-" * 70)
        for m in other_models:
            print(f"  {m['id']}")

    print(f"\nTotal: {len(models)} models available")
    print("=" * 70)

    # Save to JSON for reference
    output_file = 'groq_models.json'
    with open(output_file, 'w') as f:
        json.dump({
            'fetched_at': datetime.now().isoformat(),
            'models': [m['id'] for m in models],
            'raw': data
        }, f, indent=2)
    print(f"Saved to {output_file}\n")

if __name__ == "__main__":
    main()
