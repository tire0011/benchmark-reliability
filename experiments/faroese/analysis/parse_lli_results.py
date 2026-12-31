"""
Parse raw JSONL files from openeurollm/lli-results into parsed_records.json.

Usage:
    1. Download raw files from https://huggingface.co/datasets/openeurollm/lli-results
    2. Place them in a directory (e.g., ./lli-data/)
    3. Run: python parse_lli_results.py --input-dir ./lli-data --output parsed_records.json

The output format matches what the Phase 1 analysis scripts expect.
"""

import argparse
import json
import os
import re
from pathlib import Path


def parse_model_name(name: str) -> tuple[str, str]:
    """Extract model and checkpoint from name like 'openeurollm/lli-0.4b-xxx@iter_0002000'."""
    # Remove org prefix
    if '/' in name:
        name = name.split('/', 1)[1]
    # Split on @ for checkpoint
    if '@' in name:
        model, checkpoint = name.rsplit('@', 1)
    else:
        model, checkpoint = name, 'main'
    return model, checkpoint


def parse_raw_results(raw_str: str) -> list | None:
    """Parse the raw_results JSON string from additional_details."""
    if not raw_str:
        return None
    try:
        return json.loads(raw_str)
    except (json.JSONDecodeError, TypeError):
        return None


def parse_file(filepath: Path) -> list[dict]:
    """Parse a single JSONL file into records."""
    records = []
    with open(filepath, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
            except json.JSONDecodeError:
                continue

            # Extract model info
            model_info = data.get('model_info', {})
            full_name = model_info.get('name', '')
            model, checkpoint = parse_model_name(full_name)

            # Extract eval library details
            eval_lib = data.get('eval_library', {})
            lib_version = eval_lib.get('version', 'unknown')
            details = eval_lib.get('additional_details', {})

            dataset = details.get('dataset', 'unknown')
            task = details.get('task', 'unknown')
            few_shot = details.get('few_shot', 'unknown')
            raw_results = parse_raw_results(details.get('raw_results', ''))

            eval_timestamp = data.get('evaluation_timestamp', '')

            # Extract metrics from evaluation_results
            eval_results = data.get('evaluation_results', [])
            if not isinstance(eval_results, list):
                continue

            for result in eval_results:
                metric_name = result.get('evaluation_name', 'unknown')
                score_details = result.get('score_details', {})
                score = score_details.get('score')

                ci_lower = None
                ci_upper = None
                uncertainty = score_details.get('uncertainty', {})
                ci = uncertainty.get('confidence_interval', {})
                if ci:
                    ci_lower = ci.get('lower')
                    ci_upper = ci.get('upper')

                records.append({
                    'model': model,
                    'checkpoint': checkpoint,
                    'dataset': dataset,
                    'task': task,
                    'few_shot': few_shot,
                    'metric': metric_name,
                    'score': score,
                    'ci_lower': ci_lower,
                    'ci_upper': ci_upper,
                    'ci_mean': None,
                    'ci_std': None,
                    'raw_results': raw_results,
                    'eval_timestamp': eval_timestamp,
                    'eval_library_version': lib_version,
                })

    return records


def main():
    parser = argparse.ArgumentParser(description='Parse lli-results JSONL files')
    parser.add_argument('--input-dir', type=str, required=True,
                        help='Directory containing raw JSONL files')
    parser.add_argument('--output', type=str, default='parsed_records.json',
                        help='Output JSON file path')
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    if not input_dir.exists():
        print(f'Error: Input directory not found: {input_dir}')
        print('Download files from: https://huggingface.co/datasets/openeurollm/lli-results')
        return 1

    all_records = []
    jsonl_files = sorted(input_dir.glob('*.jsonl'))
    print(f'Found {len(jsonl_files)} JSONL files in {input_dir}')

    for filepath in jsonl_files:
        records = parse_file(filepath)
        all_records.extend(records)
        print(f'  {filepath.name}: {len(records)} records')

    print(f'\nTotal: {len(all_records)} records')

    with open(args.output, 'w', encoding='utf-8') as f:
        json.dump(all_records, f, indent=2, ensure_ascii=False)
    print(f'Written to {args.output}')
    return 0


if __name__ == '__main__':
    exit(main())
