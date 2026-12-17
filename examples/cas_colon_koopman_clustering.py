"""CAS-Colon segmentation with a bnomad-conditioned affine Koopman autoencoder.

python examples/cas_colon_koopman_clustering.py --records 1 --koopman-rounds 1
Add --koopman-rounds 0 for the frozen projection control.
"""
from hdpgpc.experiments.cas_colon import build_parser, run_cas_colon

DATASET = 'cas_colon'
REPRESENTATION = 'koopman'
DEFAULTS = {}


def main():
    parser = build_parser(__doc__, DEFAULTS, representation=REPRESENTATION)
    reports = run_cas_colon(parser.parse_args(), parser)
    if any(report['status'] == 'error' for report in reports):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
