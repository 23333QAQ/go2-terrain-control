"""Test a biased map height and an offline posture feasibility check."""
from experiment import ROOT, DT, model, plan, run, metrics, csv, np

def check(m,h,z):
    q=plan(h,True,z)[-2]
    lo,hi=m.jnt_range[1:].T
    gap=np.minimum(q-lo,hi-q)
    k,j=np.unravel_index(gap.argmin(),gap.shape)
    return dict(base_height_mm=round(z*1000),min_margin_rad=round(float(gap[k,j]),6),
                limiting_joint=m.joint(j+1).name,time_s=round(k*DT,3))

def study():
    rows=[]
    for actual in [6,8]:
        m=model(actual/100)
        for error in [-20,-10,-5,0,5,10]:
            h=(10*actual+error)/1000
            # First evaluate the nominal reference. If invalid, lower it by
            # 2 mm per iteration and re-evaluate all joints and time samples.
            for mm in range(286,265,-2):
                z=mm/1000
                info=check(m,h,z)
                row=dict(actual_cm=actual,map_error_mm=error,**info)
                if info["min_margin_rad"] < 0.020:
                    if mm==286:
                        rows.append(dict(row,status="out_of_range" if info["min_margin_rad"] < 0 else "low_margin"))
                    continue
                log=run(m,h,True,z)
                res=metrics(log,actual,True,'firm')
                rows.append(dict(row,status='nominal' if mm==286 else 'replanned',
                                 **{key:res[key] for key in ['passed','displacement_m','max_roll_deg','max_pitch_deg']}))
                break
            else:
                raise ValueError('No valid posture in the candidate set')
    dest=ROOT/'results'
    dest.mkdir(exist_ok=True)
    with (dest/'height_error.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

if __name__=='__main__':
    study()
