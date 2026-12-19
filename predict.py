from pathlib import Path
import argparse

import pandas as pd
import torch

from model import load_data, load_model


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', type=Path, default=root / 'data')
    parser.add_argument('--model-dir', type=Path, default=root / 'final')
    parser.add_argument('--output', type=Path, default=root / 'outputs' / 'predict_all.csv')
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    parser.add_argument('--batch-size', type=int, default=256)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error('--batch-size must be positive')
    device = ('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device
    data = load_data(args.data_dir)
    result = {'name': data['ids']}
    n = len(data['ids'])
    for i in range(1, 11):
        checkpoint = args.model_dir / f'model{i}.pkl'
        model = load_model(checkpoint, device=device)
        values = []
        with torch.inference_mode():
            for start in range(0, n, args.batch_size):
                batch = slice(start, start + args.batch_size)
                x = [data[key][batch].to(device) for key in ('structure', 'properties', 'dos')]
                prediction = model(*x)[-1].flatten().cpu()
                if not torch.isfinite(prediction).all():
                    raise ValueError('Nonfinite model predictions')
                values.extend(prediction.tolist())
        result[str(i)] = values
        print(f"Loaded {checkpoint.name}", flush=True)
        del model
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(result).to_csv(args.output, index=False)
    print(f'Saved {n} records to {args.output}')


if __name__ == '__main__':
    main()
