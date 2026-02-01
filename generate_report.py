#!/usr/bin/env python3
"""
Generate HTML report from intent classifier benchmark results.

Usage:
  cd ~/openbench && source .venv/bin/activate
  python generate_report.py
  # Opens report in browser automatically
"""

import json
import zipfile
import webbrowser
from pathlib import Path
from datetime import datetime


def parse_eval_files():
    """Parse all eval files and return results."""
    logs_dir = Path("logs")
    eval_files = sorted(logs_dir.glob("*.eval"), key=lambda x: x.stat().st_mtime, reverse=True)

    results = []

    for eval_file in eval_files:
        try:
            with zipfile.ZipFile(eval_file) as zf:
                with zf.open('summaries.json') as f:
                    samples = json.load(f)
                with zf.open('header.json') as f:
                    header = json.load(f)

            model = header.get('eval', {}).get('model', 'unknown')
            eval_info = header.get('eval', {})
            stats = header.get('stats', {})
            results_info = header.get('results', {})

            # Get timing from per-sample total_time (more accurate than header timestamps)
            started = stats.get('started_at', '')
            elapsed = sum(s.get('total_time', 0) or 0 for s in samples)

            # Get token usage
            model_usage = stats.get('model_usage', {}).get(model, {})
            input_tokens = model_usage.get('input_tokens', 0)
            output_tokens = model_usage.get('output_tokens', 0)

            # Get accuracy from results
            scores_info = results_info.get('scores', [])
            accuracy = 0
            for score in scores_info:
                metrics = score.get('metrics', {})
                acc_metric = metrics.get('accuracy', {})
                accuracy = acc_metric.get('value', 0)

            # Parse individual samples
            sample_results = []
            correct = 0
            for sample in samples:
                scores = sample.get('scores', {})
                for scorer_name, score_data in scores.items():
                    value = score_data.get('value')
                    answer = score_data.get('answer', '')
                    explanation = score_data.get('explanation', '')
                    target = sample.get('target', '')
                    metadata = sample.get('metadata', {})

                    is_correct = value == 'C'
                    if is_correct:
                        correct += 1

                    sample_results.append({
                        'id': sample.get('id', 0),
                        'description': metadata.get('description', ''),
                        'target': target,
                        'answer': answer,
                        'correct': is_correct,
                        'explanation': explanation,
                    })

            results.append({
                'file': eval_file.name,
                'model': model,
                'timestamp': started,
                'elapsed': elapsed,
                'input_tokens': input_tokens,
                'output_tokens': output_tokens,
                'total_tokens': input_tokens + output_tokens,
                'accuracy': accuracy,
                'correct': correct,
                'total': len(samples),
                'samples': sorted(sample_results, key=lambda x: x['id']),
            })

        except Exception as e:
            print(f"Error parsing {eval_file.name}: {e}")

    return results


def generate_html(results):
    """Generate HTML report."""

    # Group by timestamp (batch runs)
    batches = {}
    for r in results:
        ts = r['timestamp'][:16] if r['timestamp'] else 'unknown'  # Group by minute
        if ts not in batches:
            batches[ts] = []
        batches[ts].append(r)

    html = """<!DOCTYPE html>
<html>
<head>
    <title>Intent Classifier Benchmark Report</title>
    <style>
        * { box-sizing: border-box; }
        body {
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            margin: 0; padding: 20px;
            background: #f5f5f5;
            color: #333;
        }
        h1 { color: #1a1a1a; margin-bottom: 5px; }
        .subtitle { color: #666; margin-bottom: 30px; }
        .batch { background: white; border-radius: 8px; padding: 20px; margin-bottom: 20px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); }
        .batch-header { font-size: 14px; color: #666; margin-bottom: 15px; border-bottom: 1px solid #eee; padding-bottom: 10px; }
        table { width: 100%; border-collapse: collapse; margin-bottom: 20px; }
        th { background: #f8f9fa; text-align: left; padding: 12px; font-weight: 600; border-bottom: 2px solid #dee2e6; }
        td { padding: 12px; border-bottom: 1px solid #eee; }
        tr:hover { background: #f8f9fa; }
        .model-name { font-weight: 500; max-width: 300px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
        .accuracy { font-weight: 600; }
        .accuracy.perfect { color: #28a745; }
        .accuracy.good { color: #17a2b8; }
        .accuracy.poor { color: #dc3545; }
        .metric { text-align: right; font-variant-numeric: tabular-nums; }
        .tokens { color: #6c757d; }
        .expand-btn {
            background: #007bff; color: white; border: none; padding: 5px 10px;
            border-radius: 4px; cursor: pointer; font-size: 12px;
        }
        .expand-btn:hover { background: #0056b3; }
        .samples { display: none; margin-top: 15px; }
        .samples.visible { display: block; }
        .samples table { font-size: 13px; }
        .samples th { background: #e9ecef; }
        .correct { color: #28a745; }
        .incorrect { color: #dc3545; }
        .tag {
            display: inline-block; padding: 2px 8px; border-radius: 12px;
            font-size: 11px; font-weight: 500;
        }
        .tag.pass { background: #d4edda; color: #155724; }
        .tag.fail { background: #f8d7da; color: #721c24; }
        .summary-bar {
            display: flex; gap: 30px; margin-bottom: 20px; padding: 15px;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            border-radius: 8px; color: white;
        }
        .summary-item { text-align: center; }
        .summary-value { font-size: 28px; font-weight: 700; }
        .summary-label { font-size: 12px; opacity: 0.9; }
        .winner { background: #fff3cd; }
    </style>
</head>
<body>
    <h1>Intent Classifier Benchmark</h1>
    <p class="subtitle">Groq Model Performance Comparison for Autobind</p>
"""

    # Summary of best performers
    if results:
        best = max(results, key=lambda x: (x['accuracy'], -x['output_tokens']))
        fastest = min([r for r in results if r['elapsed'] > 0], key=lambda x: x['elapsed'], default=None)
        most_efficient = min([r for r in results if r['accuracy'] >= 0.9], key=lambda x: x['output_tokens'], default=None)

        html += f"""
    <div class="summary-bar">
        <div class="summary-item">
            <div class="summary-value">{len(results)}</div>
            <div class="summary-label">Total Evals</div>
        </div>
        <div class="summary-item">
            <div class="summary-value">{best['model'].split('/')[-1][:20]}</div>
            <div class="summary-label">Best Accuracy ({best['accuracy']*100:.0f}%)</div>
        </div>
"""
        if most_efficient:
            html += f"""
        <div class="summary-item">
            <div class="summary-value">{most_efficient['output_tokens']}</div>
            <div class="summary-label">Lowest Tokens (90%+ acc)</div>
        </div>
"""
        html += """
    </div>
"""

    # Results by batch
    for ts, batch in sorted(batches.items(), reverse=True):
        batch_sorted = sorted(batch, key=lambda x: (-x['accuracy'], x['output_tokens']))
        best_acc = max(r['accuracy'] for r in batch)

        html += f"""
    <div class="batch">
        <div class="batch-header">Run: {ts.replace('T', ' ')}</div>
        <table>
            <thead>
                <tr>
                    <th>Model</th>
                    <th class="metric">Accuracy</th>
                    <th class="metric">ms/sample</th>
                    <th class="metric">Output Tokens</th>
                    <th>Details</th>
                </tr>
            </thead>
            <tbody>
"""

        for r in batch_sorted:
            model_short = r['model'].replace('groq/', '')
            acc_pct = r['accuracy'] * 100
            acc_class = 'perfect' if acc_pct == 100 else 'good' if acc_pct >= 90 else 'poor'
            ms_per = f"{r['elapsed']/r['total']*1000:.0f}ms" if r['elapsed'] > 0 and r['total'] > 0 else "-"
            row_class = 'winner' if r['accuracy'] == best_acc and best_acc > 0 else ''

            html += f"""
                <tr class="{row_class}">
                    <td class="model-name" title="{r['model']}">{model_short}</td>
                    <td class="metric accuracy {acc_class}">{r['correct']}/{r['total']} ({acc_pct:.0f}%)</td>
                    <td class="metric">{ms_per}</td>
                    <td class="metric tokens">{r['output_tokens']}</td>
                    <td><button class="expand-btn" onclick="toggleSamples('{r['file']}')">Show Samples</button></td>
                </tr>
                <tr>
                    <td colspan="5" style="padding: 0;">
                        <div id="samples-{r['file']}" class="samples">
                            <table>
                                <thead>
                                    <tr>
                                        <th>#</th>
                                        <th>Test Case</th>
                                        <th>Expected</th>
                                        <th>Got</th>
                                        <th>Result</th>
                                    </tr>
                                </thead>
                                <tbody>
"""

            for s in r['samples']:
                result_class = 'correct' if s['correct'] else 'incorrect'
                tag_class = 'pass' if s['correct'] else 'fail'
                tag_text = 'PASS' if s['correct'] else 'FAIL'

                html += f"""
                                    <tr>
                                        <td>{s['id']}</td>
                                        <td>{s['description']}</td>
                                        <td><code>{s['target']}</code></td>
                                        <td class="{result_class}"><code>{s['answer']}</code></td>
                                        <td><span class="tag {tag_class}">{tag_text}</span></td>
                                    </tr>
"""

            html += """
                                </tbody>
                            </table>
                        </div>
                    </td>
                </tr>
"""

        html += """
            </tbody>
        </table>
    </div>
"""

    html += """
    <script>
        function toggleSamples(fileId) {
            const el = document.getElementById('samples-' + fileId);
            el.classList.toggle('visible');
        }
    </script>
</body>
</html>
"""

    return html


def main():
    print("Parsing eval files...")
    results = parse_eval_files()
    print(f"Found {len(results)} eval results")

    print("Generating HTML report...")
    html = generate_html(results)

    report_path = Path("report.html")
    report_path.write_text(html)
    print(f"Report saved to {report_path.absolute()}")

    # Open in browser - use Windows browser on WSL
    import subprocess
    import platform

    try:
        if "microsoft" in platform.uname().release.lower():
            # WSL - use Windows browser
            # Convert Linux path to Windows path
            win_path = subprocess.run(
                ["wslpath", "-w", str(report_path.absolute())],
                capture_output=True, text=True
            ).stdout.strip()
            subprocess.run(["explorer.exe", win_path])
            print(f"Opened in Windows browser: {win_path}")
        else:
            webbrowser.open(f"file://{report_path.absolute()}")
            print("Opened in browser")
    except Exception as e:
        print(f"Could not auto-open browser: {e}")
        print(f"Open manually: {report_path.absolute()}")


if __name__ == "__main__":
    main()
