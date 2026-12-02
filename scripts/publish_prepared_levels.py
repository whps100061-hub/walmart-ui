"""Validate and publish generated results only to walmart-ui."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd
from forecasting.data_io import validate_predictions
from forecasting.intervals import PUBLIC_ALPHAS, comparison_signature, frame_alpha

ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = 'https://github.com/whps100061-hub/walmart-ui.git'


def git(repo, *args):
    return subprocess.run(['git', *args], cwd=repo, check=True, capture_output=True,
                          text=True, encoding='utf-8').stdout.strip()


def validate_package(source):
    manifest = json.loads((source / 'manifest.json').read_text(encoding='utf-8'))
    signature, seen = None, set()
    for item in manifest['levels']:
        alpha = item['alpha']
        if alpha not in PUBLIC_ALPHAS or alpha in seen or item['file'] != f'alpha-{alpha:g}.parquet':
            raise ValueError('Invalid or duplicate alpha/file')
        current = comparison_signature({'audit': item['audit']})
        if current is None or (signature is not None and signature != current):
            raise ValueError('Missing or incompatible data/parameter signature')
        frame = validate_predictions(pd.read_parquet(source / item['file']))
        if frame_alpha(frame) != alpha or len(frame) != item['rows']:
            raise ValueError('Prediction data does not match manifest')
        seen.add(alpha)
        signature = current
    if not seen or not (source / 'history.parquet').is_file():
        raise ValueError('Empty package or missing history')
    return manifest


def publish(source, repo, dry_run=False, push=False):
    source, repo = Path(source).resolve(), Path(repo).resolve()
    if git(repo, 'remote', 'get-url', 'origin') != REPOSITORY:
        raise ValueError('Publication is restricted to whps100061-hub/walmart-ui')
    if git(repo, 'branch', '--show-current') != 'main':
        raise ValueError('Switch to main before publishing results')
    manifest = validate_package(source)
    levels = sorted(item['alpha'] for item in manifest['levels'])
    if dry_run:
        return {'validated_alphas': levels, 'committed': False, 'pushed': False}
    if git(repo, 'diff', '--cached', '--name-only'):
        raise ValueError('Commit or unstage existing staged changes before publishing data')
    target = repo / 'public_app/data'
    files = ['manifest.json', 'history.parquet'] + [item['file'] for item in manifest['levels']]
    if source != target:
        target.mkdir(parents=True, exist_ok=True)
        for name in files:
            shutil.copy2(source / name, target / name)
    git(repo, 'add', '--', *['public_app/data/' + name for name in files])
    changed = bool(git(repo, 'diff', '--cached', '--name-only'))
    if changed:
        git(repo, 'commit', '-m', 'Publish validated alpha levels: ' + ', '.join(map(str, levels)))
    if push:
        git(repo, 'push', 'origin', 'main')
    return {'validated_alphas': levels, 'committed': changed, 'pushed': push}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--repo', type=Path, default=ROOT)
    parser.add_argument('--source', type=Path, default=ROOT / 'public_app/data')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--push', action='store_true')
    args = parser.parse_args()
    print(json.dumps(publish(args.source, args.repo, args.dry_run, args.push)))


if __name__ == '__main__':
    main()
