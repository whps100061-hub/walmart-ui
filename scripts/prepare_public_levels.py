"""Prepare missing official levels on the local GPU; never publish quick-run results."""
import json
from dataclasses import replace
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from forecasting.config import normalize_config
from forecasting.data_io import read_table,to_table
from forecasting.service import run
from forecasting.intervals import PUBLIC_ALPHAS,comparison_signature
from export_public import export


def main():
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--data-dir',type=Path,required=True)
    parser.add_argument('--reference',type=Path,required=True)
    args=parser.parse_args()
    reference=json.loads(args.reference.read_text(encoding='utf8'))
    config=normalize_config(reference['audit']['config'])
    tables=[to_table(read_table((args.data_dir/name).read_bytes(),name),name)
            for name in ['train.csv','stores.csv','features.csv']]
    root=Path('.runs/public-levels');root.mkdir(parents=True,exist_ok=True)
    paths=[]
    for alpha in PUBLIC_ALPHAS:
        status={'state':'running','alpha':alpha,'completed':[float(p.parent.name.split('-')[-1]) for p in paths if p!=args.reference]}
        (root/'status.json').write_text(json.dumps(status),encoding='utf8')
        path=args.reference if alpha==reference['audit']['config']['alpha'] else root/f'alpha-{alpha:g}'/'result.json'
        if path.exists():bundle=json.loads(path.read_text(encoding='utf8'))
        else:bundle=run(tables,replace(config,alpha=alpha),path.parent,progress=lambda s:print(f'alpha={alpha:g} {s}',flush=True))
        if comparison_signature(bundle)!=comparison_signature(reference):
            raise ValueError('資料或參數與正式參考結果不一致，停止公開匯出。')
        paths.append(path)
        export(paths,Path('public_app/data'))
    (root/'status.json').write_text(json.dumps({'state':'complete','alphas':list(PUBLIC_ALPHAS)}),encoding='utf8')


if __name__=='__main__':main()
