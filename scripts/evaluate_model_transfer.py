"""Evaluate fixed searched pipelines across downstream models; never search.

Each source is resolved once using source_model, independently of target model.
Run --dry_run first to inspect the full matrix and validate source artifacts.
"""
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import math
import statistics
from pathlib import Path
import subprocess
import sys

import yaml

ROOT = Path(__file__).resolve().parents[1]
TRANSFER_MODELS = {
    'DIN': ('FNN', 'DeepFM', 'DIEN'),
    'GraphSAGE': ('GCN', 'GAT', 'GIN'),
    'LightGBM': ('MLP', 'TabNet', 'FTTransformer'),
}
MODEL_ATTRIBUTES = {
    'LightGBM': (2017, 'gradient boosted trees', 'tree splits'),
    'MLP': (1986, 'feedforward feature interaction', 'none'),
    'TabNet': (2021, 'sequential attentive feature selection', 'sparse attentive masks'),
    'FTTransformer': (2021, 'feature token self attention', 'attention weights'),
    'FNN': (2016, 'feedforward embeddings with pooled histories', 'none'),
    'DeepFM': (2017, 'factorization machine and deep interactions', 'none'),
    'DIN': (2018, 'target conditioned interest attention', 'history attention'),
    'DIEN': (2019, 'sequential interest evolution', 'history attention'),
    'GCN': (2017, 'normalized neighborhood aggregation', 'none'),
    'GraphSAGE': (2017, 'full batch mean neighborhood aggregation', 'none'),
    'GAT': (2018, 'single head neighbor attention', 'neighbor attention'),
    'GIN': (2019, 'sum aggregation and MLP', 'none'),
}


def transfer_models(config, source_model):
    default_model = config['model']
    family = default_model
    candidates = (default_model, *TRANSFER_MODELS.get(family, ()))
    replacements = [model for model in candidates if model != source_model]
    return [source_model, *replacements[:3]]


def split_names(text):
    return list(dict.fromkeys(x.strip() for x in text.split(',') if x.strip()))


def model_catalog():
    return {
        path.parent.name: yaml.safe_load(path.read_text(encoding='utf-8'))
        for path in sorted((ROOT / 'dppbench/tasks').glob('*/model.yaml'))
    }


def build_plan(args):
    catalog = model_catalog()
    tasks = split_names(args.data_names) if args.data_names else list(catalog)
    plan = []
    for task in tasks:
        if task not in catalog:
            raise ValueError(f'Unknown task: {task}')
        config = catalog[task]
        available = list(config.get('model_options') or {config['model']: {}})
        source_model = args.source_model or config['model']
        if args.models == 'recommended':
            models = transfer_models(config, source_model)
        else:
            models = available if args.models == 'all' else split_names(args.models)
        if not models or set(models) - set(available):
            raise ValueError(f'{task}: requested {models}; configured models: {available}')
        for baseline in split_names(args.baselines):
            source = Path(args.pipeline_template.format(
                source_root=str(Path(args.source_root).resolve()), task=task,
                baseline=baseline, seed=args.seed, source_model=source_model,
            )).resolve()
            raw = source.read_bytes()  # Missing sources fail before any training.
            payload = yaml.safe_load(raw)
            if not isinstance(payload, dict) or not any(k in payload for k in ('dag', 'pipeline', 'format')):
                raise ValueError(f'Not a saved pipeline: {source}')
            for model in models:
                output = Path(args.output_dir).resolve() / f'seed{args.seed}' / baseline / f'{task}_{model}'
                if source.parent == output:
                    raise ValueError('Output would overwrite the source run; use a separate output_dir')
                plan.append(dict(task=task, baseline=baseline, model=model,
                                 pipeline_kind='searched',
                                 source_model=source_model, seed=args.seed, final_hpo=args.final_hpo,
                                 pipeline_source=str(source),
                                 source_sha256=hashlib.sha256(raw).hexdigest(),
                                 run_output=str(output)))
        base = Path(args.base_pipeline_template.format(
            task=task, seed=args.seed, source_model=source_model,
        )).resolve()
        raw = base.read_bytes()
        if not isinstance(yaml.safe_load(raw), dict):
            raise ValueError(f'Invalid base pipeline: {base}')
        for model in models:
            output = Path(args.output_dir).resolve() / f'seed{args.seed}' / '_base' / 'Random' / f'{task}_{model}'
            plan.append(dict(task=task, baseline='Random', model=model,
                             pipeline_kind='base', source_model=source_model,
                             seed=args.seed, final_hpo=args.final_hpo,
                             pipeline_source=str(base),
                             source_sha256=hashlib.sha256(raw).hexdigest(),
                             run_output=str(output)))
    if not plan:
        raise ValueError('Empty evaluation matrix')
    return plan


def command_for(job, args):
    command = [sys.executable, str(ROOT / 'scripts/evaluate_baseline.py'),
               '--baseline', job['baseline'], '--data_names', job['task'],
               '--model', job['model'], '--seed', str(job['seed']),
               '--resume_pipeline', job['pipeline_source'], '--skip_build',
               '--output_dir', str(Path(job['run_output']).parents[1]),
               '--output_csv', str(Path(job['run_output']) / 'result.csv'),
               '--gpu_id', str(args.gpu_id)]
    if job['final_hpo']:
        command.append('--final_hpo')
    if args.data_dir:
        command += ['--data_dir', args.data_dir]
    return command


def write_csv(path, rows):
    if not rows:
        path.write_text('', encoding='utf-8')
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def job_key(row):
    return tuple(str(row[key]) for key in
                 ('task', 'baseline', 'model', 'pipeline_kind', 'source_model', 'seed'))


def successful_row(row, final_hpo):
    if row.get('error') or row.get('std_test_error'):
        return False
    try:
        metric = float(row['std_test_metric'])
        trials = int(row.get('final_hpo_trials') or 0)
    except (KeyError, TypeError, ValueError):
        return False
    return math.isfinite(metric) and bool(row.get('std_test_metric_name')) and (
        not final_hpo or trials == 9
    )


def resume_rows(root, plan):
    """Reuse matching successful rows after validating the complete saved plan."""
    manifest = root / 'plan.json'
    if not manifest.exists():
        return {}
    old_plan = json.loads(manifest.read_text(encoding='utf-8'))
    old_jobs = {job_key(job): job for job in old_plan}
    current = {job_key(job): job for job in plan}
    if old_jobs.keys() != current.keys():
        raise ValueError('Resume matrix differs from plan.json; use the original tasks/models/baselines')
    for key, job in current.items():
        previous = old_jobs[key]
        if previous['source_sha256'] != job['source_sha256'] or previous['final_hpo'] != job['final_hpo']:
            raise ValueError(f'Resume pipeline or HPO protocol changed for {key}')
    path = root / 'results.csv'
    if not path.exists():
        return {}
    with path.open(encoding='utf-8', newline='') as stream:
        rows = list(csv.DictReader(stream))
    completed = {}
    for row in rows:
        key = job_key(row)
        job = current.get(key)
        if job and successful_row(row, job['final_hpo']):
            completed[key] = {**row, **job}
    return completed


def comparison_rows(rows):
    """Within-task pairwise ordering agreement against the source model.

    Only matched successful baselines count; failures are never zero scores.
    No averaging AUC and RMSE across tasks, or comparisons across seed/sources.
    """
    groups = {}
    for row in rows:
        if row.get('error') or row.get('pipeline_kind') == 'base':
            continue
        try:
            value = float(row['std_test_metric'])
        except (KeyError, ValueError, TypeError):
            continue
        if not math.isfinite(value):
            continue
        key = (row['task'], row['seed'], row['source_model'], row['std_test_metric_name'])
        groups.setdefault(key, {}).setdefault(row['model'], {})[row['baseline']] = value
    result = []
    for (task, seed, reference, metric), models in groups.items():
        ref = models.get(reference, {})
        for model, scores in models.items():
            if model == reference:
                continue
            common = sorted(ref.keys() & scores.keys())
            agree = total = ties = 0
            for i, a in enumerate(common):
                for b in common[i + 1:]:
                    left, right = ref[a] - ref[b], scores[a] - scores[b]
                    if left == 0 or right == 0:
                        ties += 1
                        continue
                    total += 1
                    agree += (left > 0) == (right > 0)
            lower = metric in {'rmse', 'mse', 'mae', 'logloss'}
            ordering = sorted(scores, key=lambda b: scores[b], reverse=not lower)
            result.append(dict(task=task, seed=seed, reference_model=reference,
                               model=model, metric=metric, matched_baselines=len(common),
                               compared_pairs=total, tied_pairs=ties,
                               ordering_agreement=agree / total if total else None,
                               baseline_order=' > '.join(ordering)))
    return result


def transfer_statistics(rows, expected_models):
    """Compare matched models against the task's basic preparation pipeline."""
    controls = {}
    gains = []
    groups = {}
    for row in rows:
        if row.get('error'):
            continue
        value = row.get('std_test_metric')
        try:
            value = float(value)
        except (ValueError, TypeError):
            continue
        if not math.isfinite(value):
            continue
        key = (row['task'], str(row['seed']), row['source_model'],
               row['model'], row['std_test_metric_name'], str(row['final_hpo']))
        if row['pipeline_kind'] == 'base':
            controls[key] = value
    for row in rows:
        if row['pipeline_kind'] != 'searched':
            continue
        result = dict(row)
        result.update(base_metric=None, gain=None)
        try:
            ops = ast.literal_eval(row['ops']) if isinstance(row.get('ops'), str) else row.get('ops', [])
            result['operator_types'] = len(set(ops))
        except (ValueError, SyntaxError, TypeError):
            result['operator_types'] = None
        key = (row['task'], str(row['seed']), row['source_model'],
               row['model'], row.get('std_test_metric_name'), str(row['final_hpo']))
        try:
            value = float(row.get('std_test_metric'))
        except (ValueError, TypeError):
            value = math.nan
        if not row.get('error') and math.isfinite(value) and key in controls:
            base = controls[key]
            lower = row['std_test_metric_name'] in {'rmse', 'mse', 'mae', 'logloss'}
            result.update(base_metric=base, gain=base - value if lower else value - base)
        gains.append(result)
        group_key = (row['task'], str(row['seed']), row['baseline'], row['source_model'])
        groups.setdefault(group_key, {})[row['model']] = result
    summaries = []
    for (task, seed, baseline, source_model), models in groups.items():
        replacements = [model for model in expected_models[task] if model != source_model]
        values = [models[model]['gain'] for model in replacements
                  if model in models and models[model]['gain'] is not None]
        complete = len(values) == len(replacements) == 3
        summaries.append(dict(
            task=task, seed=seed, baseline=baseline, source_model=source_model,
            replacement_models=','.join(replacements), expected_models=len(replacements),
            successful_models=len(values), complete=complete,
            metric=next((row.get('std_test_metric_name') for row in models.values()
                         if row.get('std_test_metric_name')), None),
            tsr=sum(value > 0 for value in values) / 3 if complete else None,
            atg=statistics.mean(values) if complete else None,
            wtg=min(values) if complete else None,
            transfer_std=statistics.pstdev(values) if complete else None,
        ))
    return gains, summaries


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--list_models', action='store_true')
    parser.add_argument('--source_root')
    parser.add_argument('--pipeline_template', default='{source_root}/{baseline}/{task}_{source_model}/best_pipeline.yaml',
                        help='Supports source_root, baseline, task, source_model, seed; never target model.')
    parser.add_argument('--source_model', help='Search model; default: each task model.yaml default')
    parser.add_argument('--base_pipeline_template',
                        default=str(ROOT / 'dppbench/tasks/{task}/prepare.yaml'),
                        help='Task basic preparation control, or a custom template using task/seed/source_model')
    parser.add_argument('--baselines', help='Comma-separated canonical baseline names')
    parser.add_argument('--data_names', help='Comma-separated tasks; default: all configured tasks')
    parser.add_argument('--models', default='recommended',
                        help='recommended reference and three replacements, all, or comma-separated names')
    tuning = parser.add_mutually_exclusive_group()
    tuning.add_argument('--final_hpo', action='store_true', default=True,
                        help='Tune each downstream model using validation only (default)')
    tuning.add_argument('--no_final_hpo', dest='final_hpo', action='store_false',
                        help='Evaluate using the configured downstream parameters')
    parser.add_argument('--seed', type=int, default=42, help='Original search seed, also used for downstream training')
    parser.add_argument('--data_dir')
    parser.add_argument('--output_dir', default=str(ROOT / 'outputs/model_transfer'))
    parser.add_argument('--gpu_id', type=int, default=-1)
    parser.add_argument('--dry_run', action='store_true')
    parser.add_argument('--resume', action='store_true',
                        help='Skip matching successful results and retry failed or missing jobs')
    parser.add_argument('--skip_source_model', action='store_true',
                        help='Skip the source model for searched pipelines and basic controls')
    args = parser.parse_args(argv)
    if args.list_models:
        for task, config in model_catalog().items():
            recommended = ', '.join(transfer_models(config, config['model']))
            print(f"{task}: recommended={recommended}; all={', '.join(config.get('model_options', {}))}")
        return 0
    if not args.source_root or not args.baselines:
        parser.error('--source_root and --baselines are required')
    plan = build_plan(args)
    root = Path(args.output_dir).resolve() / f'seed{args.seed}'
    manifest = root / 'plan.json'
    if manifest.exists() and not args.resume:
        raise FileExistsError(f'Existing experiment: {manifest}; choose a new output_dir')
    completed_rows = resume_rows(root, plan) if args.resume else {}
    excluded = {job_key(job) for job in plan
                if args.skip_source_model and job['model'] == job['source_model']}
    print(f'Planned {len(plan)} jobs; completed {len(completed_rows)}; '
          f'source-model exclusions {len(excluded)}; '
          f'pending {len(plan) - len(set(completed_rows) | excluded)}', flush=True)
    if args.dry_run:
        for job in plan:
            status = ('SKIP_SOURCE' if job_key(job) in excluded else
                      'SKIP' if job_key(job) in completed_rows else 'RUN')
            print(f"{status} {job['task']} / {job['pipeline_kind']} / {job['baseline']} / {job['model']}")
        return 0
    root.mkdir(parents=True, exist_ok=True)
    if args.resume and (root / 'results.csv').exists():
        import shutil
        backup = root / 'results.before_resume.csv'
        if not backup.exists():
            shutil.copy2(root / 'results.csv', backup)
    manifest.write_text(json.dumps(plan, indent=2), encoding='utf-8')
    attributes = {
        job['model']: dict(zip(('representative_year', 'mechanism', 'selection_mechanism'),
                              MODEL_ATTRIBUTES.get(job['model'], (None, None, None))))
        for job in plan
    }
    (root / 'model_attributes.json').write_text(json.dumps(attributes, indent=2), encoding='utf-8')
    rows_by_key = dict(completed_rows)
    expected_models = {}
    for job in plan:
        expected_models.setdefault(job['task'], [])
        if job['model'] not in expected_models[job['task']]:
            expected_models[job['task']].append(job['model'])
    for job in plan:
        if job_key(job) in excluded:
            print(f"Skipping source model {job['task']} / {job['pipeline_kind']} / {job['baseline']} / {job['model']}", flush=True)
            continue
        if job_key(job) in completed_rows:
            print(f"Skipping completed {job['task']} / {job['pipeline_kind']} / {job['baseline']} / {job['model']}", flush=True)
            continue
        output = Path(job['run_output'])
        output.mkdir(parents=True, exist_ok=True)
        row = dict(job)
        try:
            if hashlib.sha256(Path(job['pipeline_source']).read_bytes()).hexdigest() != job['source_sha256']:
                raise ValueError('Source pipeline changed after planning')
            print(f"Evaluating {job['task']} / {job['baseline']} / {job['model']}", flush=True)
            with (output / 'stdout.log').open('w', encoding='utf-8') as log:
                completed = subprocess.run(command_for(job, args), stdout=log, stderr=subprocess.STDOUT)
            if completed.returncode:
                raise RuntimeError(f'Evaluation exited {completed.returncode}; see {output / "stdout.log"}')
            with (output / 'result.csv').open(encoding='utf-8', newline='') as stream:
                child_rows = list(csv.DictReader(stream))
            if len(child_rows) != 1:
                raise ValueError('Expected one evaluation row')
            row.update(child_rows[0])
            if hashlib.sha256(Path(job['pipeline_source']).read_bytes()).hexdigest() != job['source_sha256']:
                raise ValueError('Source pipeline changed during evaluation')
        except Exception as exc:
            row['error'] = f'{type(exc).__name__}: {exc}'
        rows_by_key[job_key(job)] = row
        rows = [rows_by_key[job_key(item)] for item in plan if job_key(item) in rows_by_key]
        write_csv(root / 'results.csv', rows)
        write_csv(root / 'comparisons.csv', comparison_rows(rows))
        gains, summaries = transfer_statistics(rows, expected_models)
        write_csv(root / 'gains.csv', gains)
        write_csv(root / 'transfer_summary.csv', summaries)
    print(f'Results: {root / "results.csv"}')
    rows = [rows_by_key[job_key(job)] for job in plan if job_key(job) in rows_by_key]
    # Also refresh summaries when every job was already complete.
    write_csv(root / 'results.csv', rows)
    write_csv(root / 'comparisons.csv', comparison_rows(rows))
    gains, summaries = transfer_statistics(rows, expected_models)
    write_csv(root / 'gains.csv', gains)
    write_csv(root / 'transfer_summary.csv', summaries)
    return int(any(not successful_row(rows_by_key.get(job_key(job), {}), args.final_hpo)
                   for job in plan if job_key(job) not in excluded))


if __name__ == '__main__':
    raise SystemExit(main())
