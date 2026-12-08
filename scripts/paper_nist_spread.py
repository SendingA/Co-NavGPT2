"""Draw the PMMA conditional transect and the NISSE experiment-only ignition inventory."""
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

try:
    from .paper_nist_style import OUT, ROOT, STYLES, configure, save
except ImportError:  # script entry point
    from paper_nist_style import OUT, ROOT, STYLES, configure, save


SOURCES = {
    "FDS": "fds_mma_proxy",
    "FireWorld": "wall_conditioned_fireworld",
}
GRID = ROOT / "outputs/validation/fireworld_physics_v4/spread"
EVENTS = ROOT / "outputs/validation/fireworld_three_physics_v1/spread_event/nist_tn2235_observations.csv"


def _read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def _write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def _front(out):
    points = _read(GRID / "point_arrivals.csv")
    x = np.array([float(r["nominal_z_m"]) for r in points])
    assert len(x) == 50 and np.all(np.diff(x) > 0)
    t0, t1 = 20., 145.  # all front motion, with a baseline and final plateau on both sides
    front = {}
    for label, name in SOURCES.items():
        arrivals = np.array([float(r[name + "_connected_onset_s"]) for r in points])
        # These are first times the entire prefix has been reached, not independent local hit times.
        assert np.all(np.diff(arrivals) >= 0) and t0 < arrivals[0] <= arrivals[-1] < t1
        front[label] = arrivals
    times = np.unique(np.concatenate(([t0, t1], *front.values())))
    fr = []
    for at in times:
        for label, arrivals in front.items():
            reached = np.flatnonzero(arrivals <= at)
            fr.append(dict(series=label, time_s=float(at), base_reached=bool(reached.size),
                           connected_length_m=float(x[reached[-1]]-x[0]) if reached.size else 0.,
                           material_event=SOURCES[label], method="prefix of all 50 ordered device centres"))
    sr = []
    for r in _read(GRID / "segment_speeds.csv"):
        if r["quantity"] != "continuous_cumulative_coverage" or r["series"] not in SOURCES.values():
            continue
        assert r["status"] == "measured"
        label = next(k for k,v in SOURCES.items() if v==r["series"])
        sr.append(dict(segment=r["segment"], series=label, start_z_m=r["from_z_m"], end_z_m=r["to_z_m"],
                       start_time_s=r["start_time_s"], end_time_s=r["stop_time_s"],
                       speed_mm_s=1000*float(r["speed_m_s"]), material_event=r["series"]))
    assert len(sr)==6
    _write(out/"source_data/fig3_spread_front.csv",fr)
    _write(out/"source_data/fig3_spread_speeds.csv",sr)

    fig,(ax,bx)=plt.subplots(1,2,figsize=(7.05,3.04), gridspec_kw={"width_ratios":(1.45,1)})
    fig.subplots_adjust(left=.087,right=.985,top=.87,bottom=.31,wspace=.46)
    ax.set_title("(a)  Cumulative front length",loc="left",fontsize=9,fontweight="bold",pad=6)
    bx.set_title("(b)  Segment transit speed",loc="left",fontsize=9,fontweight="bold",pad=6)
    ax.grid(axis="y",color="#dddddd",lw=.55,zorder=0)
    for label in SOURCES:
        rs=[r for r in fr if r["series"]==label]
        ax.step([r["time_s"] for r in rs], [r["connected_length_m"] for r in rs],
                where="post", color=STYLES[label]["color"], ls=STYLES[label]["linestyle"],lw=1.55,zorder=3)
    ax.set(xlim=(t0,t1),ylim=(-.07,2.52),xticks=[20,50,80,110,140],yticks=[0,.6,1.2,1.8,2.4],
           xlabel="Time since burner ignition (s)",ylabel="Connected length (m)")
    order={"full":2,"lower_half":1,"upper_half":0}
    for band in order.values():
        bx.axhline(band,color="#e4e4e4",lw=.55,zorder=0)
    for r in sr:
        label=r["series"]; st=STYLES[label]; y=order[r["segment"]] + (.135 if label=="FDS" else -.135)
        bx.plot(r["speed_mm_s"],y,marker=st["marker"],color=st["color"],ls="none",ms=5,zorder=2)
        bx.annotate(f'{r["speed_mm_s"]:.1f}', (r["speed_mm_s"],y), xytext=(4,0),
                    textcoords="offset points",va="center",ha="left",fontsize=7.5,color="#222222")
    bx.set(ylim=(-.48,2.48), xlim=(0,58), xticks=[0,10,20,30,40,50],
           yticks=[2,1,0],yticklabels=["Full","Lower","Upper"], xlabel="Speed (mm/s)")
    bx.tick_params(axis="y",length=0)
    for a in (ax,bx):
        a.spines["top"].set_visible(False);a.spines["right"].set_visible(False)
        a.tick_params(labelsize=7.5)
    fig.legend([Line2D([],[],color=STYLES[k]["color"],linestyle=STYLES[k]["linestyle"],
                      marker=STYLES[k]["marker"],lw=1.5,ms=4.5) for k in SOURCES],
               ["FDS (MMA flux)","FireWorld (FDS wall temperatures)"],
               loc="lower center",bbox_to_anchor=(.50,.045),ncol=2,frameon=False,fontsize=8.,
               handlelength=3,columnspacing=1.9)
    save(fig,out,"fig3_spread")
    plt.close(fig)


def _ignition(out):
    historical = _read(GRID/"reference_orloff_fig29.csv")
    assert len(historical)==3 and all(not r["fireworld_speed_mm_s"] for r in historical)
    _write(out/"source_data/supp_ignition_historical_spread.csv",historical)
    events = [r for r in _read(EVENTS) if r["endpoint"]=="target_eave_rafter_ignition"]
    assert len(events)==6 and sum(r["observed"]=="yes" for r in events)==3
    assert sum(bool(r["absolute_time_from_crib_ignition_s_approx"]) for r in events)==2
    assert sum(bool(r["delay_vs_original_s_approx"]) for r in events)==1
    _write(out/"source_data/supp_ignition_events.csv",events)
    fig=plt.figure(figsize=(7.05,5.25))
    ha=fig.add_axes([.095,.647,.457,.249])
    h=np.array([float(r["pyrolysis_height_m_approx"]) for r in historical])
    hx=np.array([float(r["read_halfwidth_height_m"]) for r in historical])
    fig.text(.036,.978,"(a)  Historical PMMA slab",va="top",ha="left",fontsize=9,fontweight="bold")
    artists=[]
    for key,kind,errcol in (("Experiment","orloff","read_halfwidth_orloff_mm_s"),
                            ("FDS","historical_fds","read_halfwidth_fds_mm_s")):
        st=STYLES[key]
        vals=np.array([float(r[kind+"_speed_mm_s_approx"]) for r in historical])
        errors=np.array([float(r[errcol]) for r in historical])
        artists.append(ha.errorbar(h,vals,xerr=hx,yerr=errors,fmt=st["marker"],ms=4.8,
            color=st["color"],ls="none",elinewidth=.95,capsize=2.4,capthick=.85))
    ha.set(xlim=(.32,.86),ylim=(0,22.2),xticks=[.4,.5,.6,.7,.8],yticks=[0,5,10,15,20],
           xlabel="Pyrolysis-front height (m)",ylabel="Front speed (mm/s)")
    ha.grid(axis="y",lw=.55,color="#dddddd")
    ha.tick_params(labelsize=7.5)
    fig.legend(artists,["Orloff experiment","Historical FDS 2.0"], frameon=False,loc="upper left",
               bbox_to_anchor=(.616,.915),fontsize=8.2,handlelength=2.1,labelspacing=.70)
    fig.text(.637,.778,"Bars show approximate\ngraph-reading uncertainty,\nnot experimental error.",fontsize=8,
             va="top",ha="left",linespacing=1.28)
    fig.text(.637,.650,"No matched FireWorld run.",fontsize=8,va="top",ha="left")
    fig.text(.036,.508,"(b)  Secondary ignition: experiments only",va="top",ha="left",
             fontsize=9,fontweight="bold")
    ax=fig.add_axes([.025,.020,.956,.435])
    ax.set(xlim=(0,1),ylim=(-.8,6.45));ax.axis("off")
    positions=(.014,.306,.552)
    for pos,lab in zip(positions,("NISSE test","Target eave rafters","Reported timing")):
        ax.text(pos,6.04,lab,ha="left",va="center",fontsize=8.5,fontweight="bold")
    ax.plot([.004,.996],[5.62,5.62],color="#777777",lw=.6)
    for i,r in enumerate(events):
        y=5.13-i*.81
        if i%2==1:
            ax.axhspan(y-.395,y+.395,color="#f4f4f4",lw=0,zorder=0)
        ax.text(positions[0],y,r["case_id"],ha="left",va="center",fontsize=8.4)
        yes=r["observed"]=="yes"
        ax.plot(positions[1]+.006,y,marker="o" if yes else "s",ms=5.1,ls="none",
                mfc=STYLES["Experiment"]["color"] if yes else "white",
                mec=STYLES["Experiment"]["color"],mew=.85)
        ax.text(positions[1]+.028,y,"Ignited" if yes else "No ignition observed",
                ha="left",va="center",fontsize=8.3)
        if r["absolute_time_from_crib_ignition_s_approx"]:
            s="≈"+r["absolute_time_from_crib_ignition_s_approx"]+" s after crib ignition"
        elif r["delay_vs_original_s_approx"]:
            s="≈"+r["delay_vs_original_s_approx"]+" s later than 1B-SVSh0-5"
        else:
            s="—"
        ax.text(positions[2],y,s,ha="left",va="center",fontsize=8.3)
    ax.plot([.004,.996],[.61,.61],color="#cccccc",lw=.6)
    ax.text(positions[0],.20,"A non-ignition refers only to that test’s observation period.",
            ha="left",va="center",fontsize=7.7)
    ax.text(positions[0],-.32,"No matching FDS or FireWorld rafter-ignition predictions are available.",
            ha="left",va="center",fontsize=7.7)
    save(fig,out,"supp_ignition")
    plt.close(fig)


def build(out=OUT):
    out=Path(out)
    configure()
    out.mkdir(parents=True,exist_ok=True)
    _front(out); _ignition(out)


if __name__=="__main__":
    build()
