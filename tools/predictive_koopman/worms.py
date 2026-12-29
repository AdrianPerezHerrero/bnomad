"""Audit previously saved Kato runs by matching the full configuration except gate."""
import argparse
import json
from pathlib import Path

from study import ROOT, np, pd, adjusted_rand_score, boundaries


def audit(archive, reference):
    rows = []
    for i in range(1,6):
        name = f'worm{i}'
        with np.load(reference / (name+'.npz')) as data:
            ref, sec = data['labels'], data['seconds']
        keep = ref != 'nostate'
        configs = {}
        for file in sorted(archive.glob(f'celegans_coupled*/{name}/*/config.yaml')):
            config = json.loads(file.read_text())
            if (config['hdp']['hdp_hyp'] != 'more' or
                    config['observation']['fixed_latent_covariance']['shape'] != [5,5]):
                continue
            result = json.loads(file.with_name('results.json').read_text())
            assert result['status']=='ok' and result['offline_candidate_search']['method']=='combined'
            gate = config['hdp'].pop('persistence_gate', 'none')
            if gate in configs:
                raise ValueError(f'Multiple candidate runs for {name} {gate}')
            configs[gate] = config
            with np.load(file.with_name('labels.npz')) as saved:
                z = saved['labels']
            score = boundaries(ref, z, sec)
            rows.append(dict(worm=name, gate=gate, run_id=file.parent.name, k=len(np.unique(z)),
                             ari=adjusted_rand_score(ref[keep],z[keep]), f1=score['f1_1s'],
                             switches=score['switches'], stop=result['split_merge_convergence']['reason']))
        if set(configs) != {'none','constant','recurrent'} or not all(
                config == configs['none'] for config in configs.values()):
            raise ValueError(f'Missing or mismatched runs for {name}')
    return pd.DataFrame(rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, default=ROOT/'agents/recurrent_study/runs')
    parser.add_argument('--reference', type=Path, default=ROOT/'.bnomad/celegans/data')
    parser.add_argument('--output', type=Path, default=ROOT/'benchmarks/predictive-koopman')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    table = audit(args.archive, args.reference)
    table.to_csv(args.output/'worms.csv',index=False)
    print(table.pivot(index='worm', columns='gate', values=['ari','f1']).round(3))
    print(table.groupby('gate').mean(numeric_only=True).round(3))
