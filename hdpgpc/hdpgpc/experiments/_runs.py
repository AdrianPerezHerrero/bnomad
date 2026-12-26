"""Run provenance, logging and common artifacts for all clustering experiments."""
from contextlib import contextmanager, ExitStack, redirect_stdout, redirect_stderr
from functools import lru_cache
import csv
import hashlib
import json
import os
import platform
from pathlib import Path
import sys
import time
import traceback

import numpy as np

from ..diagnostics import Tee

SUMMARY_FIELDS = ('dataset', 'run_id', 'experiment', 'status', 'fitted', 'classes', 'clusters',
                  'purity_in_sample', 'ari_all', 'nmi_all', 'seconds', 'output_directory', 'error')


def _json_default(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f'Cannot serialize {type(value).__name__}')


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, default=_json_default, indent=2,
                                     allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def source_digest(path):
    path = Path(path)
    digest = hashlib.sha256()
    if path.is_file():
        with path.open('rb') as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                digest.update(chunk)
        return digest.hexdigest()
    files = sorted(path.rglob('*.txt'))
    if not files:
        raise ValueError(f'No source data found: {path}')
    for file in files:
        digest.update(str(file.relative_to(path)).encode())
        with file.open('rb') as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                digest.update(chunk)
    return digest.hexdigest()


@lru_cache(maxsize=1)
def code_digest():
    root = Path(__file__).resolve().parents[1]
    digest = hashlib.sha256()
    for path in sorted(root.rglob('*.py')):
        digest.update(str(path.relative_to(root)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def experiment_settings(args):
    settings = {key: value for key, value in vars(args).items()
                if key not in ('output_dir', 'resume', 'download', 'datasets', 'records', 'clutches',
                               'list_records', 'single_dataset', 'archive_sha256',
                               'sigma_prior_explicit', 'gamma_prior_explicit', 'ordered_hdp_solver_explicit')
                and not key.startswith('_')
                and (not key.startswith('screen_') or getattr(args, 'screen_priors', False))}
    if settings.get('noise_base') == 'd0' and 'd0_sigma_prior' in settings:
        # Record the d0 multipliers actually used, not whether a flag was spelled out: a run then has one
        # identity per fit, and replaying these settings reproduces the multipliers.
        from ._arguments import noise_multipliers
        settings['d0_sigma_prior'], settings['d0_gamma_prior'] = noise_multipliers(args)
    if 'ordered_hdp_solver' in settings:
        # The solver actually used: it is inactive (quadrature) unless the topology is left_to_right.
        from ._arguments import ordered_solver
        settings['ordered_hdp_solver'] = ordered_solver(args)
    return settings


class ExperimentRun:
    """One dataset/settings execution with a stable content-derived directory."""
    def __init__(self, root, dataset, experiment, settings, fingerprint):
        if Path(dataset).name != dataset or dataset in ('', '.', '..'):
            raise ValueError('Dataset/run label must be a single path component')
        self.root, self.dataset, self.experiment = Path(root), dataset, experiment
        self.settings, self.fingerprint = settings, fingerprint
        identity = {'experiment': experiment, 'settings': settings,
                    'source_sha256': fingerprint, 'code_sha256': code_digest()}
        self.run_id = hashlib.sha256(json.dumps(identity, sort_keys=True,
                                               default=_json_default).encode()).hexdigest()[:16]
        self.path = self.root / dataset / self.run_id
        self.identity = identity

    def complete(self):
        report_path = self.path / 'results.json'
        if not report_path.is_file():
            return False
        try:
            report = json.loads(report_path.read_text(encoding='utf-8'))
            return (report.get('status') == 'ok' and report.get('run_id') == self.run_id
                    and all((self.path / item).is_file() for item in report['artifacts']))
        except (ValueError, KeyError, TypeError):
            return False

    def __enter__(self):
        self.path.mkdir(parents=True, exist_ok=True)
        self.started = time.perf_counter()
        self.stack = ExitStack()
        log = self.stack.enter_context((self.path / 'clustering.log').open('w', encoding='utf-8', buffering=1))
        self.stack.enter_context(redirect_stdout(Tee(sys.stdout, log)))
        self.stack.enter_context(redirect_stderr(Tee(sys.stderr, log)))
        write_json(self.path / 'settings.json', self.identity)
        write_json(self.path / 'results.json', {'status': 'running', 'run_id': self.run_id})
        return self

    def __exit__(self, typ, value, tb):
        if typ is not None:
            traceback.print_exception(typ, value, tb)
            write_json(self.path / 'results.json', {
                'status': 'error', 'run_id': self.run_id, 'dataset': self.dataset,
                'experiment': self.experiment, 'error': f'{typ.__name__}: {value}'})
        self.stack.close()
        return False


@contextmanager
def _summary_lock(root):
    """Serialize the read/modify/replace cycle across local experiment workers."""
    with (root / '.summary.lock').open('a+b') as lock:
        if os.name == 'nt':
            import msvcrt
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX)
        # Closing the descriptor releases the lock, including on exceptions.
        yield


def append_summary(root, report):
    """Upsert by dataset/run ID, avoiding duplicate rows on reruns or resume."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    with _summary_lock(root):
        _upsert_summary(root, report)


def _upsert_summary(root, report):
    path = root / 'results.csv'
    rows = []
    if path.is_file():
        with path.open(newline='', encoding='utf-8') as stream:
            if next(csv.reader(stream), None) != list(SUMMARY_FIELDS):
                path = root / 'results_standardized.csv'
    if path.is_file():
        with path.open(newline='', encoding='utf-8') as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames != list(SUMMARY_FIELDS):
                raise ValueError(f'Incompatible standardized results table: {path}')
            rows = list(reader)
    rows = [row for row in rows if (row['dataset'], row['run_id']) !=
            (str(report['dataset']), str(report['run_id']))]
    metrics = report.get('metrics', {})
    row = {key: report.get(key, '') for key in SUMMARY_FIELDS}
    row.update(purity_in_sample=metrics.get('purity', ''),
               ari_all=metrics.get('adjusted_rand_index', ''),
               nmi_all=metrics.get('normalized_mutual_information', ''))
    rows.append(row)
    temporary = path.with_suffix('.csv.tmp')
    with temporary.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=SUMMARY_FIELDS)
        writer.writeheader(); writer.writerows(rows)
    temporary.replace(path)


def runtime_manifest(model, config=None):
    """Record the actual fit environment and compact-schema defaults separately."""
    from importlib.metadata import version
    from dataclasses import fields
    import torch

    backend = model._backend
    if config is None:
        config = model.config
    device = torch.device(backend.device)
    inference = {field.name: getattr(config.inference, field.name)
                 for field in fields(config.inference)}
    inference['schedule'] = model._mode
    return {
        'schema_version': 1,
        'python': platform.python_version(),
        'libraries': {name: version(name) for name in
                      ('numpy', 'scipy', 'scikit-learn', 'torch', 'gpytorch')},
        'torch': {'device': str(device), 'threads': torch.get_num_threads(),
                  'dtype': str(torch.get_default_dtype()),
                  'deterministic': torch.are_deterministic_algorithms_enabled(),
                  'gpu': torch.cuda.get_device_name(device) if device.type == 'cuda' else None},
        'inference': inference,
        'dynamics': {'clock': backend.dynamics_clock, 'free_deg_MNIV': backend.free_deg_MNIV,
                     'constant_input': backend.constant_input,
                     'constant_input_strength': backend.constant_input_strength,
                     'lds_update': backend.lds_update, 'lds_scoring': backend.lds_scoring},
        'hdp': {name: float(getattr(backend, name))
                for name in ('gamma', 'transAlpha', 'startAlpha', 'kappa')},
        'seed': config.numerics.seed,
        'selected_outputs': model.selected_outputs_,
        # The resolved noise prior (base 'd0'): factors and estimator diagnostics; matrices go to noise_prior.npz.
        'noise_prior': (None if getattr(model, '_noise_prior', None) is None else
                        {k: v for k, v in model._noise_prior.items() if k not in ('Sigma', 'Gamma')}),
    }


def log_configuration(config, args, *, source='configured'):
    """One consistent initial summary, respecting silent verbosity."""
    if args.verbose == 'silent':
        return
    from ..config._models import resolved_lds_policies
    from ..diagnostics import format_lds_priors
    options = config.observation.deep_koopman
    if options is not None:
        source = 'Deep Koopman Gaussian codes'
        beta = 'beta_features' in options
        calibration = (f"beta_features={options['beta_features']}, beta_mass={options['beta_mass']}, "
                       f"slab_scale={options['slab_scale']}" if beta else f"epochs={options['epochs']}")
        print(f"Deep Koopman: {calibration}, steps={options['steps']}, "
              f"rounds={options['rounds']}, MC samples={options['samples']}")
        if any(key in options for key in ('initialization', 'init_seed', 'pretrain_seed')):
            pretrain = options.get('pretrain_seed', options['seed'])
            weights = ('PCA' if beta or options.get('initialization') == 'pca'
                       else f"random (seed={options.get('init_seed', pretrain)})")
            print(f"Deep Koopman weights={weights}, pretraining seed={pretrain}, update seed={options['seed']}")
    print(f'Schedule={args.schedule}; HMM={config.hdp.hmm_switch}; topology={config.hdp.transition_topology}; '
          f'alignment={config.alignment.policy}; fit_gp={config.emission.fit_gp}')
    if config.hdp.persistence_gate != 'none':
        print(f'Persistence gate={config.hdp.persistence_gate}; '
              f'weight scale={config.hdp.gate_weight_scale:g}')
    if config.hdp.transition_topology == 'left_to_right':
        print(f'Ordered HDP solver={config.inference.ordered_hdp_solver}')
    if args.schedule == 'offline':
        print(f'Offline strategy={config.inference.offline_strategy}; '
              f'candidate search={config.inference.offline_candidate_search}; '
              f'proposal refinement steps={config.inference.split_merge_refine_steps}; '
              f'representer selection={config.inference.offline_representer_selection}')
        if config.inference.offline_candidate_search == 'combined':
            print('Candidate family weights (score_guided, noise_aware, dynamics)='
                  f'{tuple(config.inference.proposal_family_weights)}')
        if config.inference.offline_strategy == 'split_merge':
            print(f'Split/merge stopping: score rtol={config.inference.split_merge_score_rtol:g}; '
                  f'stable iterations={config.inference.split_merge_stability_patience}')
    print(f'Dynamics clock={config.dynamics.clock}')
    if config.dynamics.constant_input:
        print('Latent transition: z_next = A z + b + noise; '
              f'constant-input prior precision={config.dynamics.constant_input_strength:g}')
    print(f'LDS update={config.dynamics.lds_update}; scoring={config.dynamics.lds_scoring}; '
          f'hard assignments={config.inference.hard_assignments}; seed={args.seed}')
    print(format_lds_priors(dimension=len(config.x_basis), model_type=config.dynamics.model_type,
          observation_noise=config.emission.ini_sigma, process_noise=config.dynamics.ini_gamma,
          degrees_of_freedom=args.lds_degrees, source=source,
          policies=resolved_lds_policies(config)))


def save_mfa_posteriors(model, directory):
    """Export local MFA marginals and the pooled posterior when present.

    These are diagnostic NPZs, not training checkpoints. Keep exports identical
    across image and expression experiments.
    """
    directory = Path(directory)
    def array(value):
        return value.detach().cpu().numpy() if hasattr(value, 'detach') else np.asarray(value)
    np.savez_compressed(directory / 'mfa_posteriors.npz', **{
        f'cluster_{cluster}_{name}': array(value)
        for cluster, gp in enumerate(model._backend.gpmodels[0])
        for name, value in dict(offset=gp.fixed_observation_model.offset,
            joint_mean=gp.observation_params.m_mean,
            column_precision=gp.observation_params.m_r_cov,
            noise_scale=gp.observation_params.scale, degrees=gp.observation_params.n0).items()})
    if model.config.observation.C_policy.mode == 'shared':
        owner = model._backend.observation_policies[0]
        posterior = owner.posterior
        np.savez_compressed(directory / 'mfa_shared_posterior.npz',
            joint_mean=array(posterior.m_mean), column_precision=array(posterior.m_r_cov),
            noise_scale=array(posterior.scale), degrees=posterior.n0,
            intercept_count=owner.intercepts)


def save_switching_posteriors(model, directory):
    """Export the retained gate and shared state posteriors when enabled."""
    gates = getattr(model, 'persistence_gates_', None)
    if gates is not None:
        np.savez_compressed(directory / 'persistence_gates.npz', **gates)
    path = getattr(model, 'shared_path_', None)
    if path is not None:
        np.savez_compressed(directory / 'shared_path.npz', **path)


def save_results(run, model, values, labels, grid, args, *, ordered,
                 metadata=None, codes=None, projection_name='Latent',
                 row_metadata=None, annotation_colors=None, extra_figures=None,
                 positive_label=None, summary_plotter=None, evaluation_mask=None,
                 equal_duration_baseline=False, latent_trajectories=None, additional_metrics=None):
    """Common report/plot schema; optional diagnostics never refit the model."""
    import matplotlib.pyplot as plt
    from ..diagnostics import (cluster_label_statistics, format_confusion_matrix,
        plot_clustering_summary, plot_embedding_summary, plot_embedding_dynamics, model_lds_arrays,
        model_lds_dynamics, model_warp_arrays, plot_lds_diagnostics,
        plot_lds_dynamics, plot_warp_diagnostics, plot_birth_warp_diagnostic)
    from ..diagnostics._plot_selection import cluster_plot_ids, empty_cluster_figure, uses_physical_clock
    values = np.asarray(values)
    has_labels = labels is not None
    labels = np.asarray(labels) if has_labels else None
    if not has_labels and (evaluation_mask is not None or positive_label is not None or equal_duration_baseline):
        raise ValueError('Label evaluation and reference baselines require reference labels')
    min_cluster_samples = getattr(args, 'min_cluster_samples', 1)
    plotted_ids = set(int(cluster) for cluster in cluster_plot_ids(model.labels_, min_cluster_samples))
    if any(int(cluster) >= len(output) for output in model._backend.gpmodels
           for cluster in model.cluster_ids_):
        raise RuntimeError('Inference retained assignments for missing cluster components; '
                           'a consistent final report cannot be generated')
    evaluated = (np.ones(len(values), dtype=bool) if evaluation_mask is None
                 else np.asarray(evaluation_mask, dtype=bool))
    if evaluated.shape != (len(values),) or not evaluated.any():
        raise ValueError('Evaluation mask must select at least one aligned observation')
    if not has_labels:
        scores, classes, confusion = {}, [], np.zeros((0, 0), dtype=int)
        mapping = {int(cluster): None for cluster in model.cluster_ids_}
        assigned = np.full(len(values), None, dtype=object)
    else:
        if labels.shape != (len(values),):
            raise ValueError('Reference labels must align with observations')
        scores, classes, confusion, mapping = cluster_label_statistics(
            np.asarray(model.labels_)[evaluated], labels[evaluated])
        if evaluation_mask is None:
            assigned = np.array([mapping[int(cluster)] for cluster in model.labels_])
        else:
            # A component containing only ambiguous frames has no reference class.
            for cluster in model.cluster_ids_:
                mapping.setdefault(int(cluster), None)
            assigned = np.array([mapping[int(cluster)] for cluster in model.labels_], dtype=object)
            scores.update(evaluation_frames=int(evaluated.sum()),
                          excluded_evaluation_frames=int((~evaluated).sum()))
    if positive_label is not None:
        actual, predicted = labels[evaluated] == positive_label, assigned[evaluated] == positive_label
        tp = int((actual & predicted).sum()); fp = int((~actual & predicted).sum())
        fn = int((actual & ~predicted).sum())
        scores.update(positive_label_precision_in_sample=tp / (tp + fp) if tp + fp else 0.,
                      positive_label_recall_in_sample=tp / (tp + fn) if tp + fn else None,
                      positive_label_f1_in_sample=2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None)
    if additional_metrics is not None:
        scores.update(additional_metrics)
    if has_labels:
        print(f'{run.dataset}: clusters={model.n_clusters_}, purity={scores["purity"]:.3f}, '
              f'ARI={scores["adjusted_rand_index"]:.3f}, NMI={scores["normalized_mutual_information"]:.3f}')
        print(format_confusion_matrix(classes, confusion))
        print('Cluster-majority mapping and label scores are evaluated in-sample.')
    else:
        print(f'{run.dataset}: clusters={model.n_clusters_}; no sample-level reference labels; '
              'classification metrics unavailable.')
    if evaluation_mask is not None:
        print(f'Label metrics: {evaluated.sum()}/{len(labels)} frames; '
              f'{(~evaluated).sum()} ambiguous/unlabeled frames excluded.')
    baseline = None
    if equal_duration_baseline:
        from ._baselines import equal_duration_baseline as make_baseline
        baseline = make_baseline(labels, model.n_clusters_, evaluation_mask=evaluated)
        write_json(run.path / 'equal_duration_baseline.json', baseline)
        baseline_scores = baseline['metrics']
        print(f'Equal-duration baseline: clusters={baseline["clusters"]}, '
              f'purity={baseline_scores["purity"]:.3f}, '
              f'ARI={baseline_scores["adjusted_rand_index"]:.3f}, '
              f'NMI={baseline_scores["normalized_mutual_information"]:.3f}')
    from ..config import HDPGPCConfig
    config = model.config
    (run.path / 'config.yaml').write_text(config.to_yaml(), encoding='utf-8')
    # Plot-only adapters can supply a partial recipe without a fitted engine.
    if isinstance(config, HDPGPCConfig):
        write_json(run.path / 'runtime.json', runtime_manifest(model, config))
    columns = {} if row_metadata is None else dict(row_metadata)
    if baseline is not None:
        columns.update(baseline_cluster=baseline['assignments'],
                       baseline_majority_label=baseline['majority_labels'])
        with (run.path / 'equal_duration_assignments.csv').open('w', newline='', encoding='utf-8') as stream:
            writer = csv.writer(stream)
            writer.writerow(['fit_row', 'true_label', 'baseline_cluster',
                             'baseline_majority_label', 'evaluation_included', 'second'])
            seconds = columns.get('second', ['']*len(labels))
            for index, cluster in enumerate(baseline['assignments']):
                writer.writerow([index, labels[index], int(cluster), baseline['majority_labels'][index],
                                 bool(evaluated[index]), seconds[index]])
    if any(len(value) != len(values) for value in columns.values()):
        raise ValueError('Assignment metadata must have one row per observation')
    with (run.path / 'assignments.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['fit_row', 'true_label', 'cluster', 'cluster_majority_label', *columns])
        for index, cluster in enumerate(model.labels_):
            writer.writerow([index, labels[index] if has_labels else '', int(cluster), assigned[index],
                             *(column[index] for column in columns.values())])
    matrices = [model_lds_arrays(model, output=output) for output in range(values.shape[2])]
    np.savez_compressed(run.path / 'lds_parameters.npz', **{
        f'output_{output}_cluster_{cluster}_{name}': matrix
        for output, group in enumerate(matrices) for cluster, parameters in group.items()
        for name, matrix in parameters.items() if name in ('A', 'C', 'Gamma', 'Sigma', 'b')})
    save_switching_posteriors(model, run.path)
    if getattr(model, '_noise_prior', None) is not None:
        np.savez_compressed(run.path / 'noise_prior.npz', Sigma=model._noise_prior['Sigma'],
                            Gamma=model._noise_prior['Gamma'])
    failures = {}
    def save(figure, name):
        try:
            if baseline is not None:
                from ._baselines import add_baseline_header
                add_baseline_header(figure, scores, baseline)
            figure.savefig(run.path / name, dpi=150)
        finally:
            plt.close(figure)
    if args.plots:
        if baseline is not None:
            from ._baselines import plot_equal_duration_baseline
            save(plot_equal_duration_baseline(baseline, labels,
                 times=columns.get('second'), title=run.dataset), 'equal_duration_baseline.png')
        summary_plotter = plot_clustering_summary if summary_plotter is None else summary_plotter
        for output, figure in enumerate(summary_plotter(
                model, values, labels, grid=grid, record=run.dataset, metrics=scores if has_labels else None,
                ordered=ordered, warped=model.config.inference.warp,
                show_latent=ordered or args.lds_plots or args.lds_dynamics_plots,
                annotation_colors=annotation_colors,
                **({'min_cluster_samples': min_cluster_samples} if min_cluster_samples > 1 else {}))):
            save(figure, f'clusters_output_{output}.png')
        if (summary_plotter is plot_clustering_summary
                and uses_physical_clock(model)):
            for output, figure in enumerate(plot_clustering_summary(
                    model, values, labels, grid=grid, record=run.dataset,
                    metrics=scores if has_labels else None, ordered=ordered,
                    warped=model.config.inference.warp,
                    show_latent=ordered or args.lds_plots or args.lds_dynamics_plots,
                    annotation_colors=annotation_colors,
                    min_cluster_samples=min_cluster_samples, early_stop=True)):
                save(figure, f'clusters_output_{output}_early_stop.png')
        if args.projection_plots and has_labels:
            projection = values.reshape(len(values), -1) if codes is None else codes
            save(plot_embedding_summary(projection, model.labels_, labels, scores,
                 title=run.dataset, projection_name=projection_name), 'projection.png')
        observation = getattr(model.config, 'observation', None)
        policy = getattr(observation, 'C_policy', None)
        fixed_grid = getattr(observation, 'fixed_grid', None)
        if fixed_grid is None:
            fixed_grid = getattr(observation, 'pca_grid', None)
        projection_3d = getattr(args, 'projection_3d', False)
        if ((args.projection_plots or projection_3d) and len(values)>=2 and values.shape[2]==1
                and fixed_grid is not None and getattr(policy,'mode',None)=='fixed'
                and getattr(observation,'family','linear')=='linear'):
            # A acts in native LDS coordinates. Display features supplied by a
            # workflow can instead be pre-projected observation coordinates.
            decoder = model._backend.gpmodels[0][int(model.cluster_ids_[0])].fixed_observation_model
            native_codes = (model._backend.deep_koopman.mean.numpy() if hasattr(model._backend, 'deep_koopman')
                            else (values[:,:,0]-decoder.offset) @ np.linalg.pinv(decoder.C).T)
            if args.projection_plots:
                save(plot_embedding_dynamics(native_codes,model,labels,
                     title=run.dataset,projection_name=projection_name), 'projection_dynamics.png')
            if projection_3d:
                from ..diagnostics import model_latent_trajectories, plot_embedding_dynamics_3d
                from ..diagnostics._embedding_dynamics import _embedding_dynamics
                paths = latent_trajectories
                if paths is None and args.schedule == 'offline':
                    try:
                        paths = model_latent_trajectories(model)
                    except ValueError as error:
                        failures['projection_dynamics_3d_trajectories'] = str(error)
                dynamics = _embedding_dynamics(native_codes, model.labels_, matrices[0], dimensions=3)
                sample_times = columns.get('second', columns.get('start_seconds', columns.get('source_row')))
                figure = plot_embedding_dynamics_3d(dynamics, trajectories=paths, times=sample_times,
                    labels=labels, title=run.dataset, clock=model.config.dynamics.clock)
                figure.write_html(run.path / 'projection_dynamics_3d.html', include_plotlyjs=True,
                                  config={'displaylogo': False, 'responsive': True})
        elif projection_3d:
            failures['projection_dynamics_3d'] = 'Requires a single-output fixed affine observation model'
        for output, group in enumerate(matrices):
            shown = {cluster: values for cluster, values in group.items() if cluster in plotted_ids}
            lds_title = (run.dataset if min_cluster_samples == 1 else
                         f'{run.dataset} | clusters with >= {min_cluster_samples} assigned samples')
            neural = getattr(model._backend, 'deep_koopman', None)
            if neural is not None:
                lds_title += ' | neural code coordinates'
            if args.lds_plots:
                if shown:
                    for page, figure in enumerate(plot_lds_diagnostics(shown, title=lds_title), 1):
                        save(figure, f'lds_parameters_output_{output}_{page:02d}.png')
                else:
                    save(empty_cluster_figure(lds_title, min_cluster_samples),
                         f'lds_parameters_output_{output}_01.png')
            if args.lds_dynamics_plots:
                if shown:
                    dynamics = {cluster: values for cluster, values in
                                model_lds_dynamics(model, grid=None if neural is not None else grid,
                                                   output=output).items()
                                if cluster in plotted_ids}
                    figure = plot_lds_dynamics(dynamics, title=lds_title)
                else:
                    figure = empty_cluster_figure(lds_title, min_cluster_samples)
                save(figure, f'lds_dynamics_output_{output}.png')
            if args.warp_plots and model.config.inference.warp:
                offsets, std = model_warp_arrays(model, grid, output=output)
                save(plot_warp_diagnostics(grid, offsets, labels=model.labels_,
                     posterior_std=std, title=run.dataset), f'warps_output_{output}.png')
        if args.birth_plots:
            for index, record in enumerate(model.birth_diagnostics_, 1):
                if not record.get('rows'):
                    failures[f'birth_{index}'] = record.get('diagnostic_error', 'no recorded curves')
                    continue
                save(plot_birth_warp_diagnostic(record, title=run.dataset), f'birth_warp_{index:02d}.png')
        for name, figure in (extra_figures() if extra_figures else {}).items():
            save(figure, name + '.png')
    report = {'schema_version': 1, 'dataset': run.dataset, 'run_id': run.run_id,
              'experiment': run.experiment, 'status': 'ok', 'fitted': len(values),
              'classes': len(classes), 'clusters': model.n_clusters_, 'metrics': scores,
              'reference_labels_available': has_labels,
              'confusion_classes': classes, 'confusion': confusion,
              'cluster_majority_labels': mapping,
              'cluster_cap_reached': args.max_clusters is not None and model.n_clusters_ >= args.max_clusters,
              'ordered': ordered, 'warp': model.config.inference.warp,
              'plot_selection': {'min_cluster_samples': min_cluster_samples,
                                 'shown_cluster_ids': sorted(plotted_ids),
                                 'hidden_cluster_ids': sorted(int(cluster) for cluster in model.cluster_ids_
                                                              if int(cluster) not in plotted_ids)},
              'metadata': metadata or {}, 'diagnostic_omissions': failures,
              'split_merge_history': getattr(model, 'split_merge_history_', []),
              'split_merge_convergence': getattr(model, 'split_merge_convergence_', {}),
              'offline_candidate_search': getattr(model, 'offline_search_diagnostics_', {}),
              'seconds': round(time.perf_counter() - run.started, 3),
              'output_directory': str(run.path.resolve()),
              'artifacts': sorted(str(path.relative_to(run.path)) for path in run.path.rglob('*')
                                  if path.is_file() and path.name != 'results.json')}
    if baseline is not None:
        report['baselines'] = {'equal_duration': {
            key: value for key, value in baseline.items()
            if key not in ('assignments', 'majority_labels')}}
    hdp_diagnostics = getattr(model, 'ordered_hdp_diagnostics_', {})
    if hdp_diagnostics:
        report['ordered_hdp_solver'] = hdp_diagnostics
        if args.verbose != 'silent':
            print(f"Ordered HDP stick updates: {hdp_diagnostics['row_ratio_updates']} row-ratio, "
                  f"{hdp_diagnostics['fallback_updates']} quadrature fallback(s), "
                  f"{hdp_diagnostics['nonconverged_updates']} solver stop(s) without convergence.")
    write_json(run.path / 'results.json', report)
    return report
