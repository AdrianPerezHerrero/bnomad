import sys
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
sys.path.insert(0,'bnomad/examples/ode_discovery')
from ecosystem_kernel_benchmark import KERNELS, SOURCE
from ecosystem_benchmark import load_counts, affine_rts
from run_full_benchmark import RESULTS, configure_imports
configure_imports(RESULTS/'expanded_benchmark/vendor')
from run import Coordinates
from parallel_nonlinear import temporal_candidates
from gp_reconstruction import VectorFieldGP
from plot_ecosystem_equilibria import draw_panel, EQUILIBRIUM_STYLES, MOOSERATE, WOLFRATE, FIELD
from summarize_gap_length_study import load

study = RESULTS/'ecosystem_kernels'
archive = load(study/'cases/2003/seed_3.json')['conditions']['medium']
with np.load(RESULTS/'ecosystem_study/cases/log/2003/seed_3/masks.npz') as file:
    masks = file['masks']
mask = masks[2]
n = len(mask)
_, counts, _ = load_counts(SOURCE)
logged = np.log(counts[:n])
coords = Coordinates.fit(logged[masks.all(axis=0)])
with threadpool_limits(limits=1):
    _, track = affine_rts(coords.encode(logged), mask, np.full(2,.20))
    ticks = np.arange(n)
    labels = {w:(x,y) for w,x,y in temporal_candidates(ticks,track,np.full(2,.05),ticks,(1.,2.,4.,6.))}
    bounds = logged[mask].min(axis=0)-.15, logged[mask].max(axis=0)+.12
    fig, axes = plt.subplots(2,4,figsize=(16,8),sharex=True,sharey=True)
    found = set()
    names = ('RBF','Matern 3/2','Matern 5/2','Rational quadratic')
    for i, rule in enumerate(('validation','likelihood')):
        for j,(kernel,name) in enumerate(zip(KERNELS,names)):
            ax=axes[i,j]
            record=archive[f'{rule}_{kernel}']
            x,y=labels[record['temporal_length_years']]
            field=VectorFieldGP.fit(x,y,np.asarray(record['field_length']),record['relative_noise_variance'],kernel=kernel)
            spec = {"centres": field.centres, "weights": field.weights, "offset": field.offset,
                    "field_length": field.length, "kernel": kernel}
            draw_panel(ax,{'smoothed_state_z':track,'odes':{'gp':spec}},'gp',record,logged[mask],bounds,
                       (coords.mean,coords.scale),count_ticks=((600,1000,1600,2400),(12,20,30,50)))
            found.update(p['stability'] for p in record['equilibria'])
            ax.set_title(f"{name}  |  RMSE {record['forecast']['3']['rmse']:.2f}",fontsize=10,loc='left')
            if j==0: ax.set_ylabel(('Validation rollout' if i==0 else 'Marginal likelihood')+'\nWolves')
            if i==1: ax.set_xlabel('Moose')
    fig.subplots_adjust(left=.08,right=.98,top=.805,bottom=.14,hspace=.27,wspace=.15)
    fig.text(.08,.95,'Isle Royale vector fields by GP kernel',size=21,weight='bold')
    fig.text(.08,.91,'Same affine RTS fit and training mask for every panel  |  Seed 3, two gaps  |  Test 2003–2010',color=FIELD)
    legend=[Line2D([],[],color=MOOSERATE,label='Zero moose growth'),
            Line2D([],[],color=WOLFRATE,ls='--',label='Zero wolf growth'),
            Line2D([],[],color=FIELD,ls='none',marker='o',markerfacecolor='white',label='Retained census')]
    legend += [Line2D([],[],color=c,ls='none',marker=m,label=k.capitalize()) for k,(m,c) in EQUILIBRIUM_STYLES.items() if k in found]
    fig.legend(handles=legend,loc='upper left',bbox_to_anchor=(.075,.89),frameon=False,ncols=len(legend))
    fig.text(.08,.048,'Counts on log scales. Arrows show direction near the smoothed training trajectory. Panel RMSE is three years ahead.',color=FIELD)
    fig.savefig(study/'kernel_vector_fields.png',dpi=190)
    print([(rule,k,len(archive[f'{rule}_{k}']['equilibria'])) for rule in ('validation','likelihood') for k in KERNELS])
