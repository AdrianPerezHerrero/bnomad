"""CAS-Colon fixed affine image experiments with native HDP-GPC trajectories."""
import hashlib
import json
from pathlib import Path

from ..datasets.cas_colon import cas_colon_annotations, load_cas_colon_frames
from ._image_sequences import _validate, build_image_parser, make_config, run_image_sequence
from ._runs import ExperimentRun, experiment_settings, append_summary


def build_parser(description=None, defaults=None, *, representation='pca'):
    parser = build_image_parser('cas_colon', description, defaults, representation=representation)
    parser.set_defaults(data_dir=(defaults or {}).get(
        'data_dir', Path.cwd() / 'agents/data/cas_colon/CAS-ColonDB'))
    parser.add_argument('--annotations', type=Path, help='Override Label/frame/Frame_Label.csv.')
    parser.add_argument('--frame-step', type=int, default=1,
                        help='Select one frame every N filename seconds.')
    parser.add_argument('--gap-policy', choices=('split', 'error'), default='split')
    return parser


def run_sequence(sequence, args, run, *, segment):
    return run_image_sequence(sequence, args, run, title=f'CAS-Colon video {sequence.video}',
        segment=segment, reference_title='Reference anatomical regions (evaluation only)',
        sequence_metadata={
            'time_units': 'seconds encoded in official frame filenames (one-second bins)',
            'ambiguous_seconds': sequence.seconds[~sequence.evaluation_mask],
        },
        row_metadata={
            'second': sequence.seconds, 'filename': sequence.filenames,
            'annotation_options': ['|'.join(options) for options in sequence.annotation_options],
            'source_variants': ['|'.join(names) for names in sequence.source_variants],
            'evaluation_included': sequence.evaluation_mask,
        }, equal_duration_baseline=True)


def run_cas_colon(args, parser=None):
    import torch
    torch.set_num_threads(1)
    _validate(args)
    annotation_path, index = cas_colon_annotations(args.data_dir, args.annotations)
    videos = sorted(index, key=int) if args.records == ['all'] else [str(int(video)) for video in args.records]
    settings = experiment_settings(args)
    reports = []
    for video in dict.fromkeys(videos):
        sequences = load_cas_colon_frames(args.data_dir, video, frame_records=index,
            image_size=tuple(args.image_size), crop=args.crop, frame_step=args.frame_step,
            max_frames=args.max_series, gap_policy=args.gap_policy)
        for segment, sequence in enumerate(sequences):
            if len(sequence.images) < 2:
                if args.verbose != 'silent':
                    print(f'CAS-Colon video {video}: skipped isolated frame at {sequence.seconds[0]}s')
                continue
            digest = hashlib.sha256(annotation_path.read_bytes())
            digest.update(sequence.images.tobytes())
            digest.update(sequence.seconds.tobytes())
            digest.update('\n'.join(sequence.filenames).encode())
            run = ExperimentRun(args.output_dir, f'video_{video}_segment_{segment:02d}',
                                f'cas_colon_{args.representation}', settings, digest.hexdigest())
            if args.resume and run.complete():
                report = json.loads((run.path / 'results.json').read_text(encoding='utf-8'))
            else:
                try:
                    with run:
                        report = run_sequence(sequence, args, run, segment=segment)
                except Exception:
                    report = json.loads((run.path / 'results.json').read_text(encoding='utf-8'))
            append_summary(args.output_dir, report)
            reports.append(report)
            print(f'{run.dataset}: {report["status"]}; {run.path}')
    if not reports:
        raise ValueError('No contiguous sequence has at least two selected frames')
    return reports
