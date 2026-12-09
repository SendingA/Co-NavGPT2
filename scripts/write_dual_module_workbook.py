"""Chinese Excel view of verified fire-navigation statistics. No experiment I/O.

Numbers named *_pct are percentage points (e.g. 42.5 for 85/200), not fractions.
The module accepts ordinary dictionaries and does not round the underlying values.
"""
from __future__ import annotations

from importlib import import_module


def _excel():
    try:
        return import_module("openpyxl")
    except ModuleNotFoundError as exc:
        if exc.name != "openpyxl":
            raise
        raise ModuleNotFoundError("Install openpyxl in the active environment to export a workbook.") from exc


# (machine key, Excel heading, width, format); an unquoted percent sign would
# multiply the point-valued source by 100. Keep the unit in the header instead.
DS = ("dataset", "数据集", 15, None)
GP = ("global_planner", "全局规划器", 15, None)
LP = ("local_planner", "局部规划器", 15, None)
N = ("n", "回合数", 13, "0")
SCORES = [
    ("successes", "成功回合", 14, "0"),
    ("sr_pct", "成功率 SR (%) ↑", 19, "0.0"),
    ("dtg_m", "终点距目标 DTG (m) ↓", 24, "0.000"),
    ("spl", "路径效率 SPL ↑", 19, "0.0000"),
    ("ns", "平均联合步数 NS", 21, "0.00"),
    ("ahe_step_pct", "原始步加权 AHE (%) ↓", 25, "0.0000"),
    ("sher_10k", "原始 SHER / 万机器人步 ↓", 29, "0.0000"),
    ("ahe_step_pct_adjusted", "调整后步加权 AHE (%) ↓", 28, "0.0000"),
    ("sher_10k_adjusted", "调整后 SHER / 万机器人步 ↓", 32, "0.0000"),
]
CORE = [DS, GP, LP, N] + SCORES
LOCAL = [DS, LP, ("n_cells", "规划器组合数", 16, "0"), N] + SCORES
COVER = [DS, GP, LP, N, ("status", "状态", 26, None),
         ("gpt_valid_responses", "有效 GPT 响应次数", 23, "0"),
         ("gpt_fallback_count", "GPT 回退次数", 18, "0"),
         ("reason", "依据 / 排除原因", 100, None)]
OVER = [DS, ("n_cells", "比较的组合数", 18, "0"), ("per_cell", "每组回合数", 16, "0"),
        ("common", "全部组合的共同回合数", 27, "0"), ("union", "不同回合总数（并集）", 27, "0")]
SUPP = [("cohort", "实验批次类型", 30, None), DS, GP, LP,
        ("episodes_completed", "已记录回合", 15, "0"),
        ("episodes_requested", "目标回合", 15, "0"), ("num_agents", "机器人数", 13, "0"),
        ("seed", "种子", 10, "0"), ("risk_source", "风险来源", 16, None),
        ("risk_alpha", "风险权重 α", 14, "0.##"), ("risk_frontier_value_tolerance", "前沿容差", 13, "0.00"),
        ("risk_hard_constraints_enabled", "硬约束 (0/1)", 17, "0"),
        ("risk_flame_safety_distance_m", "安全膨胀半径 (m)", 23, "0.00"),
        ("depth_use_clean", "干净深度 (0/1)", 17, "0"), ("use_thermal_perception", "热像感知 (0/1)", 18, "0"),
        ("multimodal_flag_evidence", "感知开关证据", 30, None),
        ("completion", "完成情况", 16, None), ("validity", "数据有效性标记", 33, None),
        ("metric_contract", "指标版本", 23, None)] + SCORES[1:] + [
        ("ahe_episode_macro_pct", "原始回合宏平均 AHE (%)", 28, "0.0000"),
        ("ahe_episode_macro_pct_adjusted", "调整后回合宏平均 AHE (%)", 30, "0.0000"),
        ("sher_audit", "SHER 核对依据", 52, None),
        ("study", "原始实验", 90, None), ("manifest_path", "原始 manifest（仓库相对路径）", 100, None)]
NOTES = [("topic", "项目", 35, None), ("description", "范围、定义和解读", 107, None)]
DISPLAY = {
    "dataset": {"objectnav": "ObjectNav", "person": "PersonNav"},
    "global_planner": {"nearest": "Nearest", "co_ut": "Co-UT", "fill": "Fill", "random": "Random", "gpt": "GPT"},
    "local_planner": {"fmm": "FMM", "astar": "A*", "pointnav": "PointNav"},
}


def _value(row, name, fmt):
    v = row.get(name)
    if v is None or v == "":
        return None
    if fmt:
        if fmt == "0":
            n = float(v)
            if not n.is_integer():
                raise ValueError(f"{name} requires a count or integer flag: {v!r}")
            return int(n)
        return float(v)
    return DISPLAY.get(name, {}).get(str(v), str(v))


def write_workbook(dest, valid_rows, cover_rows, local_rows, other_rows, notes, overlap_rows, *, matched_rows=None):
    """Write a presentation workbook; `notes` contains (topic, explanation) pairs.

    All other tables use records keyed by the respective column specifications.
    Only the coverage sheet displays GPT status; it has no performance columns.
    Saving to a file-like object is also supported.
    """
    x = _excel()
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter

    wb = x.Workbook()
    wb.remove(wb.active)
    wb.properties.title = "FireNav｜火灾导航双模块组合结果"
    wb.properties.description = "多模态感知与 oracle 风险意识的 Global × Local 结果；历史辅助批次分表。"

    def add(name, subtitle, columns, rows, freeze="D5", tint="136F70"):
        ws = wb.create_sheet(name)
        ws.sheet_view.showGridLines = False
        ws.sheet_properties.pageSetUpPr.fitToPage = True
        ws.page_setup.orientation = "landscape"
        ws.page_setup.fitToWidth = 1
        ws.page_setup.fitToHeight = 0
        ws.sheet_properties.tabColor = tint
        last = get_column_letter(len(columns))
        for idx, msg in ((1, name), (2, subtitle)):
            ws.merge_cells(start_row=idx, start_column=1, end_row=idx, end_column=len(columns))
            cell = ws.cell(idx, 1, msg)
            cell.font = Font(name="Calibri", size=17 if idx==1 else 11,
                             bold=idx==1, color="FFFFFF" if idx==1 else "173649")
            cell.fill = PatternFill("solid", fgColor="173649" if idx==1 else "E8F2F4")
            cell.alignment = Alignment(vertical="center", indent=1, wrap_text=True)
        ws.row_dimensions[1].height = 35
        ws.row_dimensions[2].height = 35
        ws.row_dimensions[4].height = 30
        wide = name == "使用说明"
        for j, (_, title, width, _) in enumerate(columns, start=1):
            ws.column_dimensions[get_column_letter(j)].width = width
            cell = ws.cell(4,j,title)
            cell.font = Font(bold=True,color="FFFFFF")
            cell.fill = PatternFill("solid", fgColor=tint)
            cell.alignment = Alignment(vertical="center")
        for i, row in enumerate(rows, start=5):
            for j,(key,_,_,fmt) in enumerate(columns,start=1):
                value = _value(row, key, fmt)
                cell = ws.cell(i,j,value)
                if isinstance(value,str):
                    cell.data_type = "s"  # paths and notes are text, not formulas
                if fmt:
                    cell.number_format = fmt
                cell.fill = PatternFill("solid", fgColor="F0F5F7" if i%2==0 else "FFFFFF")
                cell.alignment = Alignment(vertical="center", wrap_text=wide or key=="reason")
            ws.row_dimensions[i].height = (max(35, 16*(len(str(row["description"]))//48 + 1))
                                           if wide else (35 if name=="组合覆盖" else 20))
        ws.freeze_panes = freeze
        ws.auto_filter.ref = f"A4:{last}{ws.max_row}"
        ws.print_title_rows = "1:4"
        ws.print_options.horizontalCentered = True

    add("使用说明", "选择下方工作表筛选数据；空值表示缺失、不适用或不可核验，不代表零。",
        NOTES, ({"topic": a, "description": b} for a,b in notes), "A5")
    add("主结果", "完整双模块、可归因的规划器组合；每组独立统计，各组可能包含重复任务。",
        CORE, valid_rows)
    add("组合覆盖", "包含未运行和 GPT 回退组合；回退次数是规划决策数，不是导航回合数。",
        COVER, cover_rows)
    add("局部规划器汇总", "按数据集与局部算法池化：仅纳入主结果的有效组；AHE 按联合动作步数、SHER 按机器人步数加权。",
        LOCAL, local_rows, "C5")
    add("回合重叠", "同一数据集内按场景、episode ID 和火灾计划对齐；并集不是累计评估次数。",
        OVER, overlap_rows, "B5")
    if matched_rows is not None:
        add("共同回合比较", "敏感性分析：每种组合仅保留本数据集内所有有效组合共同评测的回合。不是主表。",
            CORE, matched_rows)
    add("其他实验（勿合并）", "不同机器人数量、风险配置或旧评估口径；感知开关可能仅由历史默认值推断。空白的步加权 AHE 不能用宏平均填补。",
        SUPP, other_rows, "E5", "80623C")
    wb.save(dest)
