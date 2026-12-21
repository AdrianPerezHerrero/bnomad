"""CAS-Colon segmentation with a shared affine Koopman emission learned inside inference."""

from hdpgpc.experiments.cas_colon import build_parser, run_cas_colon


def main():
    parser = build_parser(__doc__, representation='koopman')
    args = parser.parse_args()
    reports = run_cas_colon(args, parser)
    if any(report['status'] == 'error' for report in reports):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
