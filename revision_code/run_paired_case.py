"""Run one full paired-protocol experiment; smoke mode saves no outputs."""
import argparse
from pathlib import Path
from review45_train import train, save

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', choices=('smooth', 'sun'), required=True)
    parser.add_argument('--method', choices=('ORDM', 'RDM', 'RAR-G', 'RAR-D',
                                              'HCPRDM', 'OHCRDM', 'DataNN'), required=True)
    parser.add_argument('--seed', type=int, default=1201)
    parser.add_argument('--sensors', type=int, choices=(50, 100, 200), default=200)
    parser.add_argument('--budget', type=int, choices=(200, 800), default=200)
    parser.add_argument('--out', type=Path, default=Path('runs'))
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    if args.case == 'sun' and args.method == 'DataNN':
        parser.error('DataNN is part of the continuous-interface comparison.')
    method = 'RAD' if args.method == 'RAR-D' else args.method
    path = None if args.smoke else (
        args.out / f'{args.case}_b{args.budget}_n{args.sensors}' / str(args.seed) / args.method
    )
    if path is not None:
        path.mkdir(parents=True, exist_ok=False)
    result = train(path, args.case, args.budget, args.sensors, args.seed, method, smoke=args.smoke)
    if path is not None:
        save(path / 'result.json', result)
    print(result)

if __name__ == '__main__':
    main()
