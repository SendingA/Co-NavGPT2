"""Audit and assemble the retrospective three-physics comparison, after component scorers.

No refitting or re-running FDS. Read matched component results, reconstruct optical
MAE from aligned observations, and recompute strict heat aggregates from individual
receivers. Counts refer to probe-cases, not independent physical experiments.
"""
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1] / "outputs/validation/fireworld_three_physics_v1"
SMOKE = {"01","02","07","08","09","13","14","15","18"}
HEAT = {"02","03","14"}


def rows(name):
    with (ROOT / name).open(newline="") as f:
        return list(csv.DictReader(f))


def check(a, b):
    if not math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-9):
        raise ValueError(f"Inconsistent aggregation: {a} vs {b}")


def macro(subset, field):
    by_case = defaultdict(list)
    for r in subset:
        by_case[r["case"]].append(float(r[field]))
    assert set(by_case) == HEAT
    return mean(mean(values) for values in by_case.values())


def collect():
    table = []
    def add(axis, metric, unit, fw, fds, scope, reference):
        table.append(dict(axis=axis, metric=metric, unit=unit, FireWorld=fw,
                          archived_FDS=fds, matched_denominator=scope, reference=reference))

    spread = json.loads((ROOT/"spread/pmma_summary.json").read_text())["direct_comparison"]
    assert spread["n_triply_matched_front_cases"] == spread["n_triply_matched_secondary_ignition_cases"] == 0
    for metric, unit in [("Material-front arrival MAE","s"), ("Material-front position MAE","m"),
                         ("Target ignition hit/miss/false alarm","count"), ("Target ignition timing MAE","s")]:
        add("Flame spread",metric,unit,None,None,"0 triply matched cases",
            "No common, independently timed material event in audited sources; not zero error")

    cases = [x for x in rows("heat/case_scores.csv") if x["scope"]=="coordinate_matched" and x["window"]=="full"]
    h = [next(x for x in cases if x["model"]==m and x["case"]=="case_macro") for m in ("FireWorld","FDS")]
    p = [x for x in rows("heat/per_probe_scores.csv") if x["coordinate_match"]=="True" and x["window"]=="full"]
    keys = lambda x:(x["case"], x["tree"], x["level"])
    matched = set.intersection(*[{keys(r) for r in p if r["model"]==m and r["event_class"]=="hit"}
                                 for m in ("FireWorld","FDS")])
    count = int(h[0]["n_probes"])
    assert count == int(h[1]["n_probes"])
    hscope = f"{len(HEAT)} cases; {count} coordinate-matched valid probe-cases"
    for field, metric in [("mae_c","Temperature-rise MAE"),("bias_c","Temperature-rise signed bias"),
                           ("absolute_peak_error_c","Peak temperature-rise MAE")]:
        vals = [float(x[field]) for x in h]
        for x,v in zip(h,vals):
            source = [r for r in p if r["model"]==x["model"]]
            assert len(source)==count
            check(macro(source,field),v)
        add("Heat",metric,"degC",*vals,hscope,"Rise above each signal at t=0; physical thermocouple")
    add("Heat","Sustained +20 degC detections","count",*[int(x["hit"]) for x in h],hscope,
        f"{int(h[0]['hit'])+int(h[0]['miss'])} measured positives; 10 s cadence")
    add("Heat","Sustained +20 degC arrival MAE (own hits)","s",*[float(x["absolute_timing_error_s"]) for x in h],
        f"{h[0]['hit']} FireWorld / {h[1]['hit']} FDS hits; equal case weights","First of two consecutive samples")
    add("Heat","Sustained +20 degC arrival MAE (same hits)","s",*[
        macro([r for r in p if r["model"]==m and keys(r) in matched],"absolute_timing_error_s")
        for m in ("FireWorld","FDS")],f"{len(matched)} common hits; equal case weights",
        "Same physical receiver set for both; does not penalize misses")
    grad = rows("heat/vertical_gradient.csv")
    add("Heat","Vertical temperature-rise gradient MAE","degC/m",*[
        macro([r for r in grad if r["model"]==m],"vertical_gradient_mae_c_per_m")
        for m in ("FireWorld","FDS")],f"{len(grad)//2} tree-cases; same top/bottom positions",
        "Top minus bottom temperature rise / 3.15 m; not radiative heat flux")

    opt = json.loads((ROOT/"smoke/summary.json").read_text())["groups"]["NRC_primary_nine_heptane"]["full"]
    s = [opt[k] for k in ("FireWorld v3","Archived FDS")]
    series = [r for r in rows("smoke/aligned.csv") if r["campaign"]=="NRC" and r["case"] in SMOKE and r["common"]=="1"]
    assert len(series)==s[0]["n_common_readings"]==s[1]["n_common_readings"]
    sscope = f"{len(SMOKE)} fires, one near-ceiling path each; {len(series)} measurements"
    for m,col in zip(s,("fireworld_v3_pct_m","archived_fds_pct_m")):
        per_case = defaultdict(list)
        for r in series:
            per_case[r["case"]].append(float(r[col])-float(r["measured_pct_m"]))
        assert set(per_case)==SMOKE
        check(mean(mean(map(abs,z)) for z in per_case.values()),m["case_mean_mae_pp"])
        check(mean(mean(z) for z in per_case.values()),m["case_mean_bias_pp"])
    for key,metric,unit in [("case_mean_mae_pp","Light transmission MAE","percentage points"),
                            ("case_mean_bias_pp","Light transmission signed bias","percentage points"),
                            ("case_mean_timing_abs_error_s","Sustained obscuration arrival MAE","s")]:
        add("Smoke",metric,unit,*[m[key] for m in s],sscope,
            "Visible transmission per metre; event <=90%/m for consecutive 10 s samples")
    for key,dkey,metric in [("false_clear","measured_obscured","False-clear share of measured obscured time"),
                            ("false_obscured","measured_clear","False-obscured share of measured clear time")]:
        denom = s[0]["sum_beam_"+dkey+"_s"]
        for m in s:
            check(m["sum_beam_"+dkey+"_s"],denom)
            check(m["sum_beam_"+key+"_s"]/denom,m["pooled_"+key+"_rate"])
        add("Smoke",metric,"%",*[100*m["pooled_"+key+"_rate"] for m in s],
            f"{denom:g} measured beam-seconds; nine near-ceiling paths","Pooled elapsed time, not independent trials")
    return table


def pdf(table):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    omitted={"Material-front position MAE","Target ignition timing MAE","Temperature-rise signed bias",
             "Sustained +20 degC arrival MAE (own hits)","Light transmission signed bias"}
    fig,ax=plt.subplots(figsize=(11.7,8.3)); ax.axis("off"); fig.subplots_adjust(.05,.05,.95,.94)
    ax.text(0,.98,"FireWorld | Three-physics validation",size=21,weight="bold",va="top")
    ax.text(0,.91,"Physical measurements are the reference for both models. No test-specific refitting or time shift.",size=11)
    def fmt(val):
        return "N/A" if val is None else (str(val) if isinstance(val,int) else f"{val:.2f}")
    data=[[r["axis"],r["metric"],r["unit"],fmt(r["FireWorld"]),fmt(r["archived_FDS"])] for r in table if r["metric"] not in omitted]
    grid=ax.table(cellText=data,colLabels=["Dimension","Matched observable / metric","Unit","FireWorld","Archive FDS"],
                  colWidths=[.14,.43,.17,.13,.13],loc="center",bbox=[0,.32,1,.52],cellLoc="left",colLoc="left")
    grid.auto_set_font_size(False);grid.set_fontsize(9)
    for (i,j),cell in grid.get_celld().items():
        cell.set_edgecolor("white")
        cell.set_facecolor("#16465b" if i==0 else ("#edf3f4" if i%2 else "#f8fafa"))
        if i==0:cell.set_text_props(color="white",weight="bold")
    ax.text(0,.265,"Interpretation and limits",size=12,weight="bold")
    notes=[
        "Flame: the audited official archives do not support a three-way error on a measured material front or an igniting target.",
        "Heat: 3 NIST/NRC room fires. Native gas temperature is a proxy for a bead; same-hit timing excludes misses.",
        "Smoke: 9 retrospective heptane fires. The opt-in v3 model predicts one near-ceiling optical path, not camera RGB or tenability.",
        "An error difference is descriptive; neither repeated samples nor probes are independent fire replicates.",
        "Supplement: temperature-rise time histories for three fires, and individual-fire optical errors. See overview.csv for denominators.",
    ]
    for i,n in enumerate(notes):ax.text(0,.225-.039*i,n,size=9.5)
    with tempfile.TemporaryDirectory() as tmp:
        base=Path(tmp);fig.savefig(base/"cover.pdf");plt.close(fig)
        rafter=[r for r in rows("spread_event/nist_tn2235_observations.csv") if r["endpoint"]=="target_eave_rafter_ignition"]
        qa=json.loads((ROOT/"spread_event/qualification.json").read_text())
        assert qa["matched_secondary_event"]["valid_three_way_pairs"]==0
        assert len(rafter)==qa["gt_primary"]["independent_fires"]
        for status in ("yes","no"):assert sum(r["observed"]==status for r in rafter)==qa["gt_primary"][status]
        fig,ax=plt.subplots(figsize=(11.7,8.3));ax.axis("off");fig.subplots_adjust(.05,.03,.95,.95)
        ax.text(0,.98,"What the measurements say",size=21,weight="bold",va="top")
        ax.text(0,.88,"Matched quantities in physical units (these are levels, not errors)",size=13,weight="bold")
        raw=rows("physical_levels.csv")
        data=[[r["observable"],r["unit"],*[f"{float(r[k]):.2f}" for k in ("NIST_experiment","FireWorld","archived_FDS")]] for r in raw]
        ax.table(cellText=data,colLabels=["Quantity","Unit","Physical","FireWorld","Archive FDS"],
                 cellLoc="left",colLoc="left",colWidths=[.44,.12,.13,.14,.17],bbox=[0,.66,1,.18])
        ax.text(0,.59,"Secondary ignition | NIST TN 2235, Table 14 and Section 5.3",size=13,weight="bold")
        data=[[r["case_id"],r["observed"],r["absolute_time_from_crib_ignition_s_approx"] or "—",
               ("+"+r["delay_vs_original_s_approx"] if r["delay_vs_original_s_approx"] else "—"),r["printed_page"]] for r in rafter]
        ax.table(cellText=data,colLabels=["Physical test","Rafter ignited?","Approx. time (s)","vs. original (s)","Printed pages"],
                 cellLoc="left",colLoc="left",colWidths=[.26,.18,.20,.19,.17],bbox=[0,.27,1,.28])
        panel=rows("spread/nist_panel_receiver_events.csv")
        assert len(panel)==1 and panel[0]["case"]=="Test1_PMMA_R1"
        notes=[
            "Reference time is source-crib ignition. A relative delay is not an independently measured absolute ignition time.",
            "The public structure-separation FDS decks test heat exposure, not these combustible targets. No matched FireWorld case.",
            f"In a separate NIST experiment, the PMMA R1 right panel ignited about {panel[0]['approximate_time_s']} s after burner ignition (no matched receiver forecasts).",
            "Whole-fire HRR, a visible plume tip, and gas temperature are not local evidence of material ignition or a measured front.",
        ]
        for i,n in enumerate(notes):ax.text(0,.20-.045*i,n,size=10)
        fig.savefig(base/"physical.pdf");plt.close(fig)
        parts=[base/"cover.pdf",base/"physical.pdf",*(ROOT/f"heat/temperature_{c}.pdf" for c in sorted(HEAT)),ROOT/"smoke/optical_results.pdf"]
        subprocess.run(["pdfunite",*map(str,parts),str(base/"combined.pdf")],check=True)
        (ROOT/"comparison.pdf").write_bytes((base/"combined.pdf").read_bytes())


def physical_levels():
    """Means in original units, not errors. Show physical / FireWorld / archived FDS explicitly."""
    h = {r["model"]:r for r in rows("heat/case_scores.csv")
         if (r["scope"],r["window"],r["case"])==("coordinate_matched","full","case_macro")}
    g = {m:[r for r in rows("heat/vertical_gradient.csv") if r["model"]==m] for m in h}
    b = {m:sorted([r for r in rows("smoke/beam_metrics.csv") if r["model"]==m and
             r["campaign"]=="NRC" and r["case"] in SMOKE and r["window"]=="full"],key=lambda r:r["case"])
         for m in ("FireWorld v3","Archived FDS")}
    assert all(len(rr)==len(SMOKE) and all(r["onset_class"]=="hit" for r in rr) for rr in b.values())
    assert all(r1["observed_onset_s"]==r2["observed_onset_s"] for r1,r2 in zip(*b.values()))
    with (ROOT/"physical_levels.csv").open("w",newline="") as f:
        w=csv.writer(f); w.writerow(["observable","unit","NIST_experiment","FireWorld","archived_FDS","aggregation"])
        w.writerow(["Mean probe peak temperature rise","degC",h["FireWorld"]["measured_peak_rise_c"],
                  h["FireWorld"]["predicted_peak_rise_c"],h["FDS"]["predicted_peak_rise_c"],
                  "Per-probe maximum over full run; average probes in case then cases"])
        w.writerow(["Mean top-minus-bottom temperature rise","degC",macro(g["FireWorld"],"mean_measured_top_minus_bottom_c"),
                  *[macro(g[m],"mean_predicted_top_minus_bottom_c") for m in ("FireWorld","FDS")],
                  "Time mean for each tree; 18 tree-cases; average trees in case then cases"])
        w.writerow(["Mean time to sustained <=90%/m","s",mean(float(r["observed_onset_s"]) for r in b["FireWorld v3"]),
                  *[mean(float(r["predicted_onset_s"]) for r in b[m]) for m in b],"9 fires; one path each; all crossed"])


if __name__=="__main__":
    table=collect()
    with (ROOT/"overview.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=table[0]);w.writeheader();w.writerows(table)
    physical_levels()
    pdf(table)
    print(f"{len(table)} metrics; {ROOT/'overview.csv'}; {ROOT/'comparison.pdf'}")
