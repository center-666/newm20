"""Saved-rollout B1 entry geometry audit; no training or physics stepping."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[2]
TRACE=ROOT/'artifacts/motion_quality_20261121_114105'
OUT=ROOT/'artifacts/b1_focus_20261121'


def main():
    OUT.mkdir(exist_ok=True)
    report=json.loads((TRACE/'report.json').read_text())
    fig,axes=plt.subplots(3,2,figsize=(11,10),sharex=True,sharey=True)
    rows=[]
    cases=[v for v in report['results'] if v['case'].startswith('stairs-up')]
    for ax,case in zip(axes.flat,cases):
        a=np.load(TRACE/(case['case']+'.npz'));s=case['station']
        x=a['wheels'][:,:2,0]-s['start'];z=a['wheels'][:,:2,2]-.09
        gap=z-s['height'];lo=.10;hi=s['depth']-.10
        inside=(x>=lo)&(x<=hi)
        close=inside&(gap>=0)&(gap<=.08)
        downward=np.vstack((np.zeros((1,2),bool),np.diff(z,axis=0)<-1e-4))
        loaded_B1=a['loaded'][:,:2]&(a['surface'][:,:2]==1)
        # Geometric distance uses known fixed test-course identity, not Isaac
        # locked-target state. Wheel-bottom proxy is not mesh clearance.
        row=dict(case=case['case'],safe_tread_width_m=hi-lo,
            in_B1_xy_wheel_samples=int(inside.sum()),
            lowest_bottom_gap_in_B1_cm=float(gap[inside].min()*100) if inside.any() else None,
            near_B1_surface_wheel_samples=int(close.sum()),
            descending_near_B1_wheel_samples=int((close&downward).sum()),
            B1_loaded_wheel_samples=int(loaded_B1.sum()),
            first_stable_landings=case['first_front_landings'])
        rows.append(row)
        ax.axvspan(lo,hi,alpha=.18,color='green',label='B1 safe x interval')
        ax.fill_between([lo,hi],s['height'],s['height']+.08,color='orange',alpha=.25)
        for j,name in enumerate(['FL','FR']):
            # Plot the first continuous traverse of the entry area.
            selected=(x[:,j]>=-.30)&(x[:,j]<=.65)
            ax.plot(x[selected,j],z[selected,j],'.-',ms=2,label=name)
        ax.step([-.3,0,.3,.6,.75],[0,s['height'],2*s['height'],3*s['height'],3*s['height']],where='post',color='black',lw=1)
        ax.set_title(case['case']);ax.grid(alpha=.2);ax.set_xlim(-.3,.65);ax.set_ylim(-.03,.85)
        ax.set_xlabel('Wheel x relative to physical B1 (m)');ax.set_ylabel('Wheel-bottom height (m)')
    axes[0,0].legend(fontsize=8)
    fig.suptitle('21200: front wheels pass above B1 landing region',fontsize=14)
    fig.tight_layout();fig.savefig(OUT/'b1_wheel_paths.png',dpi=160);plt.close(fig)
    (OUT/'entry_geometry.json').write_text(json.dumps(dict(source=str(TRACE),
        scope='6 fixed-seed MuJoCo rollouts; geometry audit, not live Isaac reward replay',cases=rows),indent=2))
    print(json.dumps(rows,indent=2))


if __name__=='__main__':main()
