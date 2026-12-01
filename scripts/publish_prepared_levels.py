"""Publish only validated, generated result files to the existing public demo repository."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from forecasting.intervals import PUBLIC_ALPHAS,comparison_signature


def git(repo,*args):
    return subprocess.run(['git',*args],cwd=repo,check=True,capture_output=True,text=True).stdout.strip()


def publish(source,repo,dry_run=False):
    if git(repo,'remote','get-url','origin')!='https://github.com/whps100061-hub/walmart-ui-demo.git':
        raise ValueError('Unexpected public repository remote')
    target=repo/'public_app/data'
    manifest=json.loads((source/'manifest.json').read_text(encoding='utf8'))
    previous=json.loads((target/'manifest.json').read_text(encoding='utf8'))
    merged={item['alpha']:item for item in previous['levels']}
    reference=comparison_signature({'audit':previous['levels'][0]['audit']})
    changed=[]
    for item in manifest['levels']:
        alpha=item['alpha']
        if alpha not in PUBLIC_ALPHAS or item['file']!=f'alpha-{alpha:g}.parquet':raise ValueError('Unexpected alpha/file')
        if comparison_signature({'audit':item['audit']})!=reference:raise ValueError('Incompatible trained result')
        if merged.get(alpha)==item:continue
        if not (source/item['file']).is_file():raise ValueError('Missing result data')
        changed.append(alpha);merged[alpha]=item
        if not dry_run:shutil.copy2(source/item['file'],target/item['file'])
    if changed and not dry_run:
        previous['levels']=[merged[alpha] for alpha in sorted(merged)]
        (target/'manifest.json').write_text(json.dumps(previous,ensure_ascii=False,indent=2),encoding='utf8')
        git(repo,'add','public_app/data')
        git(repo,'-c','user.name=whps100061-hub','-c','user.email=345129366+whps100061-hub@users.noreply.github.com',
            'commit','-m','Publish trained alpha levels: '+', '.join(map(str,changed)))
        git(repo,'push','origin','main')
    return sorted(merged),changed


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--repo',type=Path,required=True)
    parser.add_argument('--dry-run',action='store_true');args=parser.parse_args()
    source=Path('public_app/data');status=Path('.runs/public-levels/publish-status.json')
    deadline=time.monotonic()+7200
    while True:
        try:
            levels,changed=publish(source,args.repo,args.dry_run)
            state={'state':'complete' if set(levels)==set(PUBLIC_ALPHAS) else 'waiting',
                   'published_alphas':levels,'last_changed':changed}
            status.write_text(json.dumps(state),encoding='utf8')
            if changed or args.dry_run:print(json.dumps(state),flush=True)
            if args.dry_run or state['state']=='complete':return
            if time.monotonic()>=deadline:raise TimeoutError('Timed out waiting for prepared levels')
        except json.JSONDecodeError:
            # A training process may be replacing the manifest at this instant.
            if time.monotonic()>=deadline:raise
        except Exception as error:
            status.write_text(json.dumps({'state':'error','error':str(error)}),encoding='utf8')
            raise
        time.sleep(30)


if __name__=='__main__':main()
