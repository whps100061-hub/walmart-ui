"""Build a published alpha=0.2 presentation package from the two supplied ZIPs."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from forecasting.archive_results import import_archives


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('primary', type=Path, help='UI_results ZIP containing CSV and PNG')
    parser.add_argument('secondary', type=Path, help='Colab_UI_results ZIP containing matching CSV')
    args = parser.parse_args()
    result = import_archives(args.primary, args.secondary)
    print(json.dumps({'rows': result['prediction_rows'], 'crossings': result['crossed_endpoints'],
                      'source_archives': result['source_archives']}, ensure_ascii=False))


if __name__ == '__main__':
    main()
