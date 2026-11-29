"""Run the same pipeline as Streamlit on real input files."""
import argparse
from pathlib import Path
from forecasting.config import TrainingConfig
from forecasting.data_io import read_table,to_table
from forecasting.service import run


def main():
    parser=argparse.ArgumentParser(description='以最終 Notebook 預設參數執行三模型完整回測')
    parser.add_argument('--train',required=True,type=Path)
    parser.add_argument('--stores',required=True,type=Path)
    parser.add_argument('--features',required=True,type=Path)
    parser.add_argument('--test',type=Path)
    parser.add_argument('--output',type=Path,default=Path('.runs/final-full'))
    parser.add_argument('--cutoff',default='2011-11-01')
    parser.add_argument('--alpha',type=float,default=.2,help='雙尾總機率；0.1 對應 90%% 名目預測區間')
    args=parser.parse_args()
    tables=[to_table(read_table(path.read_bytes(),path.name),path.name)
            for path in [args.train,args.stores,args.features,args.test] if path is not None]
    result=run(tables,TrainingConfig(cutoff=args.cutoff,alpha=args.alpha),args.output,progress=lambda s:print(s,flush=True))
    print(f"完成：{len(result['predictions'])} 筆共同預測；輸出 {args.output.resolve()}")


if __name__=='__main__':main()
