"""Start either Streamlit interface using this Python environment."""
import argparse
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description='Walmart Python / Streamlit UI')
    parser.add_argument('--mode', choices=['train', 'public'], default='train')
    parser.add_argument('--port', type=int, default=8501)
    parser.add_argument('--address', default='127.0.0.1')
    parser.add_argument('--gpu', action='store_true', help='Require CUDA for training mode')
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error('port must be between 1 and 65535')
    if args.gpu:
        if args.mode != 'train': parser.error('--gpu requires training mode')
        import torch
        if not torch.cuda.is_available(): parser.error('CUDA unavailable in this Python environment')
        print(f'GPU: {torch.cuda.get_device_name(0)}', flush=True)
    root = Path(__file__).resolve().parent
    entry = root / ('streamlit_app.py' if args.mode == 'train' else 'public_app/streamlit_app.py')
    return subprocess.call([sys.executable, '-m', 'streamlit', 'run', str(entry),
        f'--server.address={args.address}', f'--server.port={args.port}', '--server.headless=true'], cwd=root)


if __name__ == '__main__':
    raise SystemExit(main())
