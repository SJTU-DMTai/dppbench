"""Aggregate transfer statistics across seeds within each task and metric."""
import argparse
import csv
import json
from pathlib import Path
import statistics

from evaluate_model_transfer import transfer_statistics, write_csv


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input_dir', required=True)
    parser.add_argument('--seeds', default='42,43,44')
    args = parser.parse_args(argv)
    root = Path(args.input_dir)
    seeds = args.seeds.split(',')
    groups = {}
    for seed in seeds:
        directory = root / f'seed{seed}'
        plan = json.loads((directory / 'plan.json').read_text(encoding='utf-8'))
        expected = {}
        for job in plan:
            expected.setdefault(job['task'], [])
            if job['model'] not in expected[job['task']]:
                expected[job['task']].append(job['model'])
        with (directory / 'results.csv').open(encoding='utf-8', newline='') as stream:
            rows = list(csv.DictReader(stream))
        gains, summaries = transfer_statistics(rows, expected)
        write_csv(directory / 'gains.csv', gains)
        write_csv(directory / 'transfer_summary.csv', summaries)
        for row in summaries:
            key = (row['task'], row['baseline'], row['source_model'], row['metric'])
            groups.setdefault(key, []).append(row)
    output = []
    for (task, baseline, source, metric), rows in groups.items():
        complete = [row for row in rows if row['complete']]
        result = dict(task=task, baseline=baseline, source_model=source, metric=metric,
                      expected_seeds=len(seeds), complete_seeds=len(complete))
        for name in ('tsr', 'atg', 'wtg', 'transfer_std'):
            values = [row[name] for row in complete]
            result[name + '_mean'] = statistics.mean(values) if len(complete) == len(seeds) else None
            result[name + '_seed_std'] = statistics.stdev(values) if len(values) > 1 and len(values) == len(seeds) else None
        output.append(result)
    write_csv(root / 'transfer_across_seeds.csv', output)
    print(root / 'transfer_across_seeds.csv')


if __name__ == '__main__':
    main()
