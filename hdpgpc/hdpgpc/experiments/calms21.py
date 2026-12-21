"""Unsupervised CalMS21 Task 1 video segmentation with affine observations."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from ..datasets.calms21 import calms21_annotations, calms21_videos, load_calms21_frames
from ._calms21_metrics import boundary_matches as _boundary_matches, native_scores, segment_labels, window_scores
from ._image_sequences import _validate, build_image_parser, run_image_sequence
from ._runs import ExperimentRun, append_summary, experiment_settings


REPRESENTATIONS = ('autoencoder', 'mfa', 'pca', 'koopman')


def build_parser(description=None, *, representation='autoencoder'):
    from .._defaults import D0_SIGMA_PRIOR
    # Pose trajectories change fast, like MoCap: the general d0 multiplier, not the image-sequence one.
    defaults = dict(data_dir=Path.cwd() / 'agents/data/calms21', records=None,
                    transition_topology='ergodic', dynamic=True, hmm_switch=True, d0_sigma_prior=D0_SIGMA_PRIOR)
    if representation == 'autoencoder':
        defaults['components'] = 32
    parser = build_image_parser('calms21', description, defaults, representation=representation)
    parser.allow_abbrev = False
    parser.add_argument('--representation', choices=REPRESENTATIONS, default=representation,
                        help='Affine observation model (default: autoencoder).')
    parser.add_argument('--split', choices=('train', 'test'), default='train')
    parser.add_argument('--list-records', action='store_true', help='List extracted videos in the selected split.')
    parser.add_argument('--annotations', type=Path, help='Task 1 reference ZIP or JSON for the selected split.')
    parser.add_argument('--frame-step', type=int, default=1,
                        help='Select every Nth source frame (default: 1, retaining the native frame rate).')
    return parser


def _partition_metrics(sequence, labels):
    native = sequence.native_annotations
    labels = np.asarray(labels)
    reference = np.flatnonzero(native[1:] != native[:-1]) + 1
    predicted = sequence.frame_indices[1:][labels[1:] != labels[:-1]]
    metrics = {
        'reference_boundaries': len(reference),
        'inferred_boundaries': len(predicted),
        'inferred_segments': len(predicted) + 1,
        'inferred_boundaries_within_other': int(np.count_nonzero(
            (native[predicted - 1] == 'other') & (native[predicted] == 'other'))),
    }
    for seconds in (.25, .5):
        matched = _boundary_matches(reference, predicted, seconds * sequence.fps)
        metrics[f'boundary_matches_at_{seconds:g}s'] = matched
        metrics[f'boundary_f1_at_{seconds:g}s'] = (2 * matched / (len(reference) + len(predicted))
                                                   if len(reference) + len(predicted) else None)
    mapped = segment_labels(labels, sequence.annotations)
    metrics['mice_segment_majority'] = native_scores(native, mapped, sequence.fps,
                                                     frame_indices=sequence.frame_indices)
    metrics['mice_8_frame_pooling'] = (window_scores(native, labels, 8, sequence.fps)
        if np.array_equal(sequence.frame_indices, np.arange(len(native))) else None)
    return metrics


def _print_metrics(video, report, args):
    metrics = report.get('metrics', {})
    if not metrics or args.verbose == 'silent':
        return

    def score(value):
        return 'n/a' if value is None else f'{value:.3f}'

    print(f'{video}: {metrics["inferred_segments"]} segments, '
          f'boundary F1 ±0.25 s={score(metrics["boundary_f1_at_0.25s"])}, '
          f'±0.5 s={score(metrics["boundary_f1_at_0.5s"])}')
    majority = metrics['mice_segment_majority']
    boundaries = majority['boundaries']
    print(f'MICE-style segment majority: ARI={majority["ari"]:.3f}, NMI={majority["nmi"]:.3f}, '
          f'boundary F1 ±0.25 s={score(boundaries["0.25s"]["one_to_one_f1"])}, '
          f'±0.5 s={score(boundaries["0.5s"]["one_to_one_f1"])}')
    pooled = metrics['mice_8_frame_pooling']
    if pooled is None:
        print('MICE-style 8-frame pooling: requires native-frame assignments (--frame-step 1).')
        return
    mapped, boundaries = pooled['after_mapping'], pooled['after_mapping_boundaries']
    print(f'MICE-style 8-frame pooling (±2 windows, ±{pooled["tolerance_seconds"]:.3f} s): '
          f'ARI={mapped["ari"]:.3f}, NMI={mapped["nmi"]:.3f}, '
          f'boundary F1 proximity={score(boundaries["proximity_f1"])}, '
          f'one-to-one={score(boundaries["one_to_one_f1"])}')


def run_calms21(args):
    videos = calms21_videos(args.data_dir, args.split)
    if args.list_records:
        for video in videos:
            print(video)
        return []

    import torch

    torch.set_num_threads(1)
    _validate(args)
    if args.records == ['all']:
        selected = list(videos)
    else:
        selected = []
        for record in args.records or [next(iter(videos))]:
            number = record.removeprefix('mouse')
            video = f'mouse{int(number):03d}_task1_annotator1' if number.isdecimal() else record
            if video not in videos:
                raise ValueError(f'Record {record!r} is absent from the CalMS21 {args.split} split; '
                                 'use --list-records')
            if video not in selected:
                selected.append(video)
    annotations = calms21_annotations(args.data_dir, args.split, selected, args.annotations)
    settings = experiment_settings(args)
    reports = []
    for video in selected:
        path = videos[video]
        sequence = load_calms21_frames(path, annotations[video], image_size=tuple(args.image_size),
            crop=args.crop, frame_step=args.frame_step, max_frames=args.max_series)
        digest = hashlib.sha256(sequence.images.tobytes())
        digest.update(sequence.seconds.tobytes())
        digest.update(sequence.native_annotations.tobytes())
        run = ExperimentRun(args.output_dir, video, f'calms21_{args.representation}', settings, digest.hexdigest())
        if args.resume and run.complete():
            report = json.loads((run.path / 'results.json').read_text(encoding='utf-8'))
            _print_metrics(video, report, args)
        else:
            try:
                with run:
                    report = run_image_sequence(sequence, args, run, title=f'CalMS21 {video}', segment=0,
                        reference_title='Reference behaviors (evaluation only)',
                        sequence_metadata={
                            'split': args.split, 'source_video': path,
                            'source_fps': sequence.fps, 'sampled_fps': sequence.fps / args.frame_step,
                            'time_units': 'seconds from video start',
                            'boundary_reference': 'native frame annotation changes through the last sampled frame',
                        },
                        row_metadata={'second': sequence.seconds, 'source_frame': sequence.frame_indices},
                        partition_metrics=_partition_metrics)
                    _print_metrics(video, report, args)
            except Exception:
                report = json.loads((run.path / 'results.json').read_text(encoding='utf-8'))
        append_summary(args.output_dir, report)
        reports.append(report)
        print(f'{run.dataset}: {report["status"]}; {run.path}')
    return reports


def main(argv=None):
    description = 'Segment CalMS21 Task 1 videos with autoencoder, MFA or PCA affine observations.'
    selector = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    selector.add_argument('--representation', choices=REPRESENTATIONS, default='autoencoder')
    mode, _ = selector.parse_known_args(argv)
    parser = build_parser(description, representation=mode.representation)
    args = parser.parse_args(argv)
    try:
        reports = run_calms21(args)
    except (ValueError, OSError, ImportError) as error:
        parser.error(str(error))
    return int(any(report['status'] == 'error' for report in reports))
