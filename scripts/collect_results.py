#!/usr/bin/env python3
"""Collect Conflict Resolution accuracy from saved MemoryAgentBench runs."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean


ROOT = Path(__file__).resolve().parents[1]
LENGTHS = (6, 32, 64, 262)
HOPS = ('sh', 'mh')
METRIC = 'substring_exact_match'
EXPECTED_QUESTIONS = 100
RUNS = {
    'mem0g': ('Mem0g', ROOT / 'results/experiment_3'),
    'remem': ('REMem', ROOT / 'results/remem-6k'),
    'no_example': ('REMem no-example', ROOT / 'results/remem-no-example-all'),
    'ordered': ('REMem ordered', ROOT / 'results/remem-ordered-all'),
}


def get_variant(config):
    if config.get('agent_name') == 'Structure_rag_mem0g':
        return 'mem0g'
    if config.get('agent_name') == 'Structure_rag_remem':
        if config.get('ordered_facts'):
            return 'ordered'
        if config.get('remove_query_example'):
            return 'no_example'
        return 'remem'
    return None


def load_run(folder, variant):
    directory = folder / 'Conflict_Resolution'
    if not directory.is_dir():
        raise ValueError(f'Results directory not found: {directory}')

    results = {}
    for path in sorted(directory.glob('*_results.json')):
        with path.open(encoding='utf-8') as file:
            data = json.load(file)
        if get_variant(data['agent_config']) != variant:
            continue

        dataset = data['dataset_config']['sub_dataset'].lower()
        if dataset not in {f'factconsolidation_{hop}_{length}k'
                           for length in LENGTHS for hop in HOPS}:
            continue
        if dataset in results:
            raise ValueError(f'Multiple results for {dataset} in {directory}. '
                             'Choose a directory with one run per configuration.')

        count = len(data['data'])
        accuracy = data['averaged_metrics'].get(METRIC)
        if count and accuracy is None:
            raise ValueError(f'Missing {METRIC} in {path}')
        if count > EXPECTED_QUESTIONS:
            raise ValueError(f'Unexpected number of questions ({count}) in {path}')
        results[dataset] = {'accuracy': accuracy, 'questions': count}

    return results


def format_accuracy(result):
    if result is None or not result['questions']:
        return '-'
    score = f"{result['accuracy']:.2f}"
    if result['questions'] < EXPECTED_QUESTIONS:
        return f"{score} ({result['questions']}/{EXPECTED_QUESTIONS})"
    return score


def print_summary(results):
    headers = ['Context', 'Task', *(label for label, _ in RUNS.values())]
    rows = []
    for length in LENGTHS:
        for hop in HOPS:
            dataset = f'factconsolidation_{hop}_{length}k'
            rows.append([f'{length}K', hop.upper(),
                         *(format_accuracy(run.get(dataset)) for run in results.values())])

    for hop in HOPS:
        averages = []
        for run in results.values():
            scores = [run.get(f'factconsolidation_{hop}_{length}k') for length in LENGTHS]
            if all(score is not None and score['questions'] == EXPECTED_QUESTIONS for score in scores):
                averages.append(f"{mean(score['accuracy'] for score in scores):.2f}")
            else:
                averages.append('-')
        rows.append(['Mean (all)', hop.upper(), *averages])

    widths = [max(len(cell) for cell in column) for column in zip(headers, *rows)]
    print(f'Accuracy (%) - {METRIC}')
    print('  '.join(cell.ljust(width) for cell, width in zip(headers, widths)))
    print('  '.join('-' * width for width in widths))
    for row in rows:
        print('  '.join(cell.ljust(width) for cell, width in zip(row, widths)))
    print('\n- = missing or insufficient data for the mean; (n/100) = partial run.')


def save_csv(path, results):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['method', 'context', 'task', 'accuracy_percent', 'questions', 'status'])
        for variant, run in results.items():
            for length in LENGTHS:
                for hop in HOPS:
                    result = run.get(f'factconsolidation_{hop}_{length}k', {})
                    count = result.get('questions', 0)
                    status = 'complete' if count == EXPECTED_QUESTIONS else 'partial' if count else 'missing'
                    accuracy = f"{result['accuracy']:.2f}" if count else ''
                    writer.writerow([variant, f'{length}K', hop.upper(), accuracy, count, status])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for variant, (label, folder) in RUNS.items():
        parser.add_argument(f"--{variant.replace('_', '-')}", type=Path, default=folder,
                            help=f'{label} results folder (default: {folder.relative_to(ROOT)})')
    parser.add_argument('--csv', type=Path, help='Also export per-configuration results to a CSV file')
    args = parser.parse_args()

    try:
        results = {variant: load_run(getattr(args, variant), variant) for variant in RUNS}
        print_summary(results)
        if args.csv:
            save_csv(args.csv, results)
            print(f'CSV saved to {args.csv}')
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f'Error: {error}\n')


if __name__ == '__main__':
    main()
