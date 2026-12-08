"""Assemble existing NIST case results without fitting or rerunning either simulator.

Run with numpy and openpyxl. The common table always orders values: experiment,
archived FDS, selected FireWorld. Empty values are unavailable, never zero error.
"""
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean
import sys
import unicodedata

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.nrc_multicase_inputs import get_case, REPORT

V = ROOT / "outputs/validation/fireworld_physics_v4"
OLD = ROOT / "outputs/validation/fireworld_three_physics_v1"
OUT = ROOT / "outputs/validation/fireworld_nist_scenarios_v1"
COMMON = "01 07 08 09 13 14 15".split()
NINE = sorted(COMMON + ["02", "18"])
GROUPS = {"共同七例":COMMON, "开门三例":["09","14","15"], "闭门四例":["01","07","08","13"],
          "排除重复工况四例":["01","13","14","15"], "烟主集九例":NINE}
SOURCES = {}


def read(path):
    SOURCES[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def num(r, key):
    return float(r[key])


def close(a,b):
    if not math.isclose(a,b,abs_tol=1e-8,rel_tol=1e-10):
        raise ValueError(f"inconsistent source metrics: {a} and {b}")


def case_info(c):
    x=get_case(c)
    where={"14":"近北墙","15":"近南墙","18":"东南侧偏置"}.get(c,"中央")
    return [f"NRC {c}", ("开门" if x.inputs.door_area_m2 else "闭门")+"、"+where,
            max(p for _,p in x.source_schedule),x.duration_s]


def tables():
    scores=read(V/"heat_joint/case_scores.csv")
    probes=read(V/"heat_joint/per_probe_scores.csv")
    optics=read(V/"smoke/beam_metrics.csv")
    aligned=read(V/"smoke/aligned.csv")
    cases=sorted(NINE+["03","17"])
    heats={}; smokes={}
    for c in cases:
        if c not in ("17","18"):
            models=["FDS","joint_03_02"]
            vals=[]; preds=[]; grouped=[]
            for m in models:
                r,=[x for x in scores if (x["case"],x["model"])==(c,m)]
                p=[x for x in probes if (x["case"],x["model"])==(c,m)]
                if len(p)!=int(r["n_probes"]) or int(r["hit"])!=len(p):raise ValueError("incomplete threshold coverage")
                for k in ("mae_c","measured_peak_rise_c","predicted_peak_rise_c","absolute_timing_error_s"):
                    close(mean(num(x,k) for x in p),num(r,k))
                grouped.append({(x["tree"],x["level"]):(x["measured_peak_rise_c"],x["measured_t20_s"]) for x in p})
                preds.append(r);vals.append(mean(num(x,"predicted_t20_s") for x in p))
            if grouped[0]!=grouped[1]:raise ValueError("unpaired receivers")
            f,w=preds
            heats[c]=dict(n=int(f["n_probes"]),peak=[num(f,"measured_peak_rise_c")]+[num(x,"predicted_peak_rise_c") for x in preds],
                mae=[num(x,"mae_c") for x in preds],t20=[mean(float(t) for _,t in grouped[0].values())]+vals,
                time_mae=[num(x,"absolute_timing_error_s") for x in preds],grad=[num(x,"gradient_mae_c_per_m") for x in preds])
        op=[x for x in optics if (x["campaign"],x["case"],x["channel"],x["window"])==("NRC",c,"Trans","full")]
        series=[x for x in aligned if (x["campaign"],x["case"],x["beam"],x["common"])==("NRC",c,"Trans","1")]
        f,w=([x for x in op if x["model"]==m][0] for m in ("fds","v3"))
        if not series or any(x["onset_class"]!="hit" or int(x["n"])!=len(series) for x in (w,f)):
            raise ValueError("missing observations not supported for these NRC rows")
        for r,k in ((f,"fds"),(w,"v3")):
            close(mean(abs(num(x,k)-num(x,"measured")) for x in series),num(r,"mae_pp"))
        for k in ("observed_onset_s","measured_obscured_s","measured_clear_s"):
            close(num(f,k),num(w,k))
        smokes[c]=dict(n=len(series),arr=[num(f,"observed_onset_s"),num(f,"predicted_onset_s"),num(w,"predicted_onset_s")],
            tr=[mean(num(x,k) for x in series) for k in ("measured","fds","v3")],
            mae=[num(r,"mae_pp") for r in (f,w)],time_mae=[num(r,"timing_abs_error_s") for r in (f,w)],
            false_clear=[num(r,"false_clear_s") for r in (f,w)],dark=num(f,"measured_obscured_s"))

    head=["试验","门与火源位置","输入峰值功率 MW","时窗 s"]
    hh=head+["用途","探头数","实测峰值温升 °C","FDS 峰值温升 °C","FW 峰值温升 °C","FDS 曲线 MAE °C","FW 曲线 MAE °C",
        "实测 T20 s","FDS T20 s","FW T20 s","FDS T20 MAE s","FW T20 MAE s","FDS 梯度 MAE °C/m","FW 梯度 MAE °C/m"]
    sh=head+["用途","时间点数","实测 T90 s","FDS T90 s","FW T90 s","实测平均透射率 %/m","FDS 平均透射率 %/m","FW 平均透射率 %/m",
        "FDS 曲线 MAE 百分点","FW 曲线 MAE 百分点","FDS 到达绝对误差 s","FW 到达绝对误差 s",
        "实测遮挡时长 s","FDS 误判清晰 s","FW 误判清晰 s"]
    paired=[["试验","门与火源位置","输入峰值功率 MW","探头数",*hh[6:11],*sh[6:9],*sh[12:14]]]
    ht=[hh];st=[sh]
    for c in cases:
        base=case_info(c);s=smokes[c]
        st.append(base+[("烟主集" if c in NINE else "设计样例" if c=="03" else "名义甲苯敏感性"),s["n"],
                        *s["arr"],*s["tr"],*s["mae"],*s["time_mae"],s["dark"],*s["false_clear"]])
        if c not in heats:continue
        h=heats[c]
        ht.append(base+[("非拟合" if c in COMMON else "拟合"),h["n"],*h["peak"],*h["mae"],*h["t20"],*h["time_mae"],*h["grad"]])
        if c in COMMON:paired.append(base[:3]+[h["n"],*h["peak"],*h["mae"],*s["arr"],*s["mae"]])

    sums=[["组别","维度","统计量","单位","试验数","有效探头记录或光路读数","物理实测","归档 FDS","FireWorld","聚合方式"]]
    for label,ids in GROUPS.items():
        for dim,allcases in (("热",heats),("烟",smokes)):
            if dim=="热" and label=="烟主集九例":continue
            sub=[allcases[c] for c in ids]; n=sum(x["n"] for x in sub)
            items=(("peak","平均探头峰值温升","°C"),("mae","全时序温升 MAE","°C"),
                   ("t20","平均持续 +20°C 到达时间","s"),("time_mae","T20 到达时间 MAE","s"),
                   ("grad","上下层温升梯度 MAE","°C/m")) if dim=="热" else (
                   ("arr","平均持续 ≤90%/m 到达时间","s"),("tr","平均透射率","%/m"),
                   ("mae","全时序透射率 MAE","百分点"),("time_mae","T90 到达时间 MAE","s"))
            for key,metric,unit in items:
                values=[mean(v) for v in zip(*(x[key] for x in sub))]
                sums.append([label,dim,metric,unit,len(sub),n]+([None] if len(values)==2 else [])+values+["先在每场内统计，再按试验等权"])
            if dim=="烟":
                dark=sum(x["dark"] for x in sub)
                sums.append([label,dim,"实测遮挡时仍判清晰","%",len(sub),n,None,
                             *[100*sum(x["false_clear"][j] for x in sub)/dark for j in (0,1)],
                             f"时长合并，分母 {dark:g} 光路秒"])

    fire=[["试验或测线（不跨行配对）","观测量","单位","物理实测","归档或历史 FDS","FireWorld","证据适用范围"]]
    for r in read(OLD/"spread/nist_panel_receiver_events.csv"):
        fire.append([r["case"],"右侧板引燃时间","约 s",num(r,"approximate_time_s"),None,None,"燃烧器点火为零时刻；非同案三方预测"])
    for r in read(OLD/"spread_event/nist_tn2235_observations.csv"):
        if r["endpoint"]!="target_eave_rafter_ignition":continue
        tag="引燃" if r["observed"]=="yes" else "未引燃"
        t=r["absolute_time_from_crib_ignition_s_approx"]; delay=r["delay_vs_original_s_approx"]
        fire.append([r["case_id"],"目标屋檐椽条是否引燃","事件",tag,None,None,
                     "约 "+t+" s（相对木垛点火）" if t else "相对原试验晚约 "+delay+" s；非独立绝对时间" if delay else "在该次试验观测期内未引燃"])
    seg=read(V/"spread/segment_speeds.csv")
    for k,z in (("full","全段"),("lower_half","下半段"),("upper_half","上半段")):
        speeds=[next(num(r,"speed_m_s") for r in seg if (r["quantity"],r["segment"],r["series"])==
            ("continuous_cumulative_coverage",k,m))*1000 for m in ("fds_mma_proxy","wall_conditioned_fireworld")]
        fire.append(["现代 PMMA 单测线："+z,"连续热解/材料活动前缘速度","mm/s",None,*speeds,"同一条线；FW 输入为 FDS 壁温，不是独立预测。"])
    for r in read(V/"spread/reference_orloff_fig29.csv"):
        fire.append(["历史 Orloff 单板：约 "+r["pyrolysis_height_m_approx"]+" m","热解前缘速度","约 mm/s",
                     num(r,"orloff_speed_mm_s_approx"),num(r,"historical_fds_speed_mm_s_approx"),None,
                     "外部 Orloff 实测，非 NRC；历史 FDS 2.0。读图半宽分别约 ±"+r["read_halfwidth_orloff_mm_s"]+"、±"+r["read_halfwidth_fds_mm_s"]+" mm/s。"])
    notes=[["项目","说明"],
        ["参考与版本","实测为参考；FDS 是官方归档的预测；FW 热为 joint_03_02，烟为推荐 v3，不使用回退候选 door-v4。"],
        ["试验设计","NIST/NRC 同一试验房间，不同功率、火源位置及门状态；非 7 个独立建筑。所有工况已回顾性查看。"],
        ["组别","热用 02/03 拟合，七个非拟合算例为 01/07/08/09/13/14/15。烟九例主集在这七例以外再加 02 和 18。03 烟设计样例、17 名义甲苯敏感性单列。"],
        ["重复","07 重复 01、08 重复 02、09 重复 03。避开拟合重复及组内重复的四个工况为 01/13/14/15。"],
        ["火源输入","MW 是按喷嘴指令与物性换算的化学功率峰值，不是实验测出的峰值 HRR。除 17 外均为庚烷；所有 NRC 表列算例都没有机械通风。"],
        ["热的定义","相对 t=0 的温升。每个有效坐标匹配的探头先取峰值，再取场均；不是房间最高温。FW 的气温是热电偶响应的代理。"],
        ["到达事件","T20：持续升温 ≥20°C；T90：每米可见光透射率 ≤90%。两者都要求连续两个 10 s 记录；非人员安全阈值。"],
        ["误差与聚合","MAE 先按探头/光路计算，逐试验等权。平均到达时间之差不是到达 MAE。实测参考列在误差行留空。"],
        ["范围","NRC 只有一条近顶棚光路。NISSE 的引燃与 PMMA 条件性测线不混算，无独立三方实测材料前缘或面积结果。空白为不可用，不表示零。"],
        ["NIST 实验报告",REPORT],
        ["NISSE 事件","https://nvlpubs.nist.gov/nistpubs/TechnicalNotes/NIST.TN.2235.pdf#page=126"],
        ["PMMA R1","https://www.nist.gov/el/fcd/vertical-upward-flamespread-parallel-panels/test1pmmar1"],
        ["历史速度来源（另列）","https://tsapps.nist.gov/publication/get_pdf.cfm?pub_id=916695#page=123"]]
    return {"共同七例":paired,"分组汇总":sums,"热传播逐场":ht,"烟输运逐场":st,"火焰与二次引燃":fire,"统计口径与来源":notes}


def write():
    from openpyxl import Workbook,load_workbook
    from openpyxl.styles import Alignment,Font,PatternFill
    from openpyxl.utils import get_column_letter
    sheets=tables();OUT.mkdir(parents=True,exist_ok=True)
    book=Workbook();book.remove(book.active)
    for title,data in sheets.items():
        assert all(len(r)==len(data[0]) for r in data)
        with (OUT/(title+".csv")).open("w",encoding="utf-8-sig",newline="") as f:csv.writer(f).writerows(data)
        sh=book.create_sheet(title)
        for row in data:sh.append(row)
        sh.freeze_panes="C2" if title!="统计口径与来源" else "B2"
        sh.auto_filter.ref=sh.dimensions
        for col in sh.columns:
            def length(x):
                if isinstance(x,float):return 9
                return sum(2 if unicodedata.east_asian_width(c) in "WFA" else 1 for c in str(x or ""))
            limit=105 if title=="统计口径与来源" else 82
            sh.column_dimensions[get_column_letter(col[0].column)].width=min(limit,max(12,2+max(length(cell.value) for cell in col)))
            for cell in col:
                cell.alignment=Alignment(vertical="center",wrap_text=isinstance(cell.value,str))
                if cell.row==1:
                    cell.font=Font(bold=True,color="FFFFFF");cell.fill=PatternFill("solid",fgColor="174768")
                elif isinstance(cell.value,float):
                    cell.number_format="0.00" if "MW" not in str(col[0].value) else "0.000"
                if isinstance(cell.value,str) and cell.value.startswith("https://"):cell.hyperlink=cell.value
        sh.row_dimensions[1].height=33
        for i in range(2,sh.max_row+1):sh.row_dimensions[i].height=43 if title in ("统计口径与来源","火焰与二次引燃") else 25
    filename=OUT/"NIST三方逐场景对照.xlsx";book.save(filename)
    verify=load_workbook(filename,read_only=True)
    for title,data in sheets.items():
        actual=list(verify[title].values)
        assert len(actual)==len(data)
        for row,exp in zip(actual,data):
            for value,expected in zip(row,exp):
                if isinstance(expected,float):close(value,expected)
                else:assert value==expected,(title,value,expected)
    verify.close()
    (OUT/"source_hashes.json").write_text(json.dumps(SOURCES,indent=2)+"\n")
    print(filename,{k:len(v)-1 for k,v in sheets.items()})


if __name__=="__main__":write()
