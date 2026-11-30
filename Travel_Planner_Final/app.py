# -*- coding: utf-8 -*-
import html
import io
import random
from pathlib import Path

import pandas as pd
import streamlit as st

from route_optimizer import weighted_select_destinations, run_genetic_algorithm

st.set_page_config(
    page_title="深圳旅游行程规划系统",
    page_icon="🧭",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"


def read_csv_file(filename):
    path = DATA_DIR / filename
    if not path.is_file():
        raise FileNotFoundError(f"数据库文件不存在：{path}")

    last_error = None
    for encoding in ("utf-8-sig", "utf-8", "gbk"):
        try:
            dtype = (
                {"from_uid": str, "to_uid": str}
                if filename == "edges.csv" else {"uid": str}
            )
            return pd.read_csv(path, encoding=encoding, dtype=dtype)
        except UnicodeDecodeError as exc:
            last_error = exc

    raise RuntimeError(f"无法读取 {filename}：{last_error}")


@st.cache_data
def load_databases():
    nodes = read_csv_file("nodes.csv")
    edges = read_csv_file("edges.csv")
    ratings = read_csv_file("ratings.csv")

    required_nodes = {"uid", "name", "activity_type"}
    required_edges = {
        "from_uid", "from_name", "to_uid", "to_name", "mode",
        "distance_m", "duration_s", "price_yuan", "price_type"
    }
    required_ratings = {"uid", "overall_rating", "comment_num"}

    for filename, df, required in [
        ("nodes.csv", nodes, required_nodes),
        ("edges.csv", edges, required_edges),
        ("ratings.csv", ratings, required_ratings),
    ]:
        missing = required - set(df.columns)
        if missing:
            raise ValueError(
                f"{filename} 缺少字段：{', '.join(sorted(missing))}"
            )

    nodes["uid"] = nodes["uid"].astype(str).str.strip()
    nodes["name"] = nodes["name"].fillna("").astype(str).str.strip()
    nodes["activity_type"] = nodes["activity_type"].fillna("").astype(str).str.strip()

    edges["from_uid"] = edges["from_uid"].astype(str).str.strip()
    edges["to_uid"] = edges["to_uid"].astype(str).str.strip()
    for col in ["distance_m", "duration_s", "price_yuan"]:
        edges[col] = pd.to_numeric(edges[col], errors="coerce")

    ratings["uid"] = ratings["uid"].astype(str).str.strip()
    ratings["overall_rating"] = pd.to_numeric(
        ratings["overall_rating"], errors="coerce"
    )
    ratings["comment_num"] = pd.to_numeric(
        ratings["comment_num"], errors="coerce"
    )

    return nodes, edges, ratings


def make_route_html(route_names, start_name):
    """Render a compact visual route: start -> places -> same start."""
    if len(route_names) < 2:
        return ""

    parts = []
    last_index = len(route_names) - 1

    for index, name in enumerate(route_names):
        safe_name = html.escape(str(name))
        if index == 0:
            label = f"起点 · {safe_name}"
            css = "route-start"
        elif index == last_index:
            label = f"返回起点 · {safe_name}"
            css = "route-end"
        else:
            label = safe_name
            css = "route-place"

        parts.append(f'<span class="route-node {css}">{label}</span>')
        if index < last_index:
            parts.append('<span class="route-arrow">→</span>')

    return f"""
    <style>
      .route-wrap {{
        display:flex; flex-wrap:wrap; align-items:center; gap:9px;
        padding:18px; border:1px solid rgba(128,128,128,.28);
        border-radius:14px; background:rgba(128,128,128,.045);
        line-height:1.6;
      }}
      .route-node {{
        display:inline-block; padding:9px 13px; border-radius:10px;
        font-size:14px; overflow-wrap:anywhere;
      }}
      .route-start {{
        color:#176b43; background:rgba(22,163,74,.12);
        border:1px solid rgba(22,163,74,.35); font-weight:700;
      }}
      .route-end {{
        color:#176b43; background:rgba(22,163,74,.12);
        border:1px dashed rgba(22,163,74,.55); font-weight:700;
      }}
      .route-place {{
        color:inherit; background:rgba(128,128,128,.10);
        border:1px solid rgba(128,128,128,.25);
      }}
      .route-arrow {{ color:rgba(128,128,128,.9); font-weight:700; }}
    </style>
    <div class="route-wrap">{''.join(parts)}</div>
    """


# -------------------- Load data --------------------

st.title("🧭 深圳旅游行程规划系统")

try:
    nodes, edges, ratings = load_databases()
except Exception as exc:
    st.error("数据库读取失败")
    st.code(str(exc))
    st.info(
        "请确认 data 文件夹中存在 nodes.csv、edges.csv、ratings.csv。"
        "程序只读取这三个文件，不会修改它们。"
    )
    st.stop()

# Only the four requested activity types are included.
START_TYPES = ["出发口岸", "对外交通枢纽"]
DESTINATION_TYPES = ["景点游玩", "购物消费"]

starts = nodes[nodes["activity_type"].isin(START_TYPES)].copy()
destinations = nodes[nodes["activity_type"].isin(DESTINATION_TYPES)].copy()

if starts.empty or destinations.empty:
    st.error("数据库中没有找到指定的起点类别或目的地类别。")
    st.stop()

# -------------------- User settings --------------------

st.header("旅行需求设置")

col1, col2 = st.columns(2)

with col1:
    days = st.selectbox(
        "旅行天数",
        options=[1, 2, 3, 4, 5, 6, 7],
        index=1
    )

    preference_label = st.selectbox(
        "地点筛选偏好",
        options=[
            "好评优先（依据综合评分）",
            "评论数优先（依据评论数量）"
        ],
        help=(
            "好评优先只使用 overall_rating；评论数优先只使用 comment_num。"
            "两种方式都是加权随机抽样，不是直接取排名前几名。"
        )
    )
    if preference_label.startswith("好评优先"):
        preference = "rating"
        st.caption(
            "综合评分越高，被抽中的概率越大；评论数量不参与这一模式的权重计算。"
        )
    else:
        preference = "reviews"
        st.caption(
            "评论数量越多，被抽中的概率越大；综合评分不参与这一模式的权重计算。"
        )

with col2:
    start_options = (
        starts[["name", "uid", "activity_type"]]
        .drop_duplicates("uid")
        .sort_values(["activity_type", "name"], kind="stable")
        .reset_index(drop=True)
    )
    start_labels = [
        f"{row['name']}（{row['activity_type']}）"
        for _, row in start_options.iterrows()
    ]

    selected_start_label = st.selectbox(
        "出发起点",
        options=start_labels
    )
    selected_start_row = start_options.iloc[start_labels.index(selected_start_label)]
    start_position = str(selected_start_row["uid"])

    optimization_label = st.radio(
        "通勤优化目标",
        options=["价格优先", "时间优先"],
        horizontal=True
    )
    optimization = "cost" if optimization_label == "价格优先" else "time"

# The system randomly selects 3 or 4 destinations per day.
# This is an internal rule and is intentionally not shown as a UI setting.
st.caption(f"出发起点：{selected_start_row['name']}。")

# Advanced settings collapsed by default.
with st.expander("详细设置", expanded=False):
    st.caption("以下参数用于控制遗传算法的搜索过程，一般保持默认值即可。")
    population_size = st.number_input(
        "种群规模（Population Size）",
        min_value=50, max_value=600, value=300, step=50
    )
    elite_size = st.number_input(
        "精英数量（Elite Size）",
        min_value=1, max_value=30, value=4, step=1
    )
    mutation_rate = st.slider(
        "变异率（Mutation Rate）",
        min_value=0.0, max_value=1.0, value=0.20, step=0.05,
        help="每个新生成的子代发生一次交换变异的概率。默认 0.20，即 20%。"
    )
    generations = st.number_input(
        "迭代代数（Generations）",
        min_value=100, max_value=3000, value=1000, step=100
    )

st.divider()

# -------------------- Generate plan --------------------

if st.button("生成旅游行程", type="primary", use_container_width=True):
    if elite_size >= population_size:
        st.error("精英数量必须小于种群规模。")
        st.stop()

    try:
        with st.spinner("正在根据偏好筛选游览地点……"):
            selection_seed = random.SystemRandom().randint(1, 2**31 - 1)
            selected_rows, daily_counts = weighted_select_destinations(
                nodes=nodes,
                ratings=ratings,
                days=days,
                daily_min=3,
                daily_max=4,
                preference=preference,
                seed=selection_seed
            )
            selected_position = selected_rows["uid"].astype(str).tolist()

        with st.spinner("正在使用遗传算法规划闭环路线……"):
            result = run_genetic_algorithm(
                start_uid=start_position,
                selected_uids=selected_position,
                nodes=nodes,
                edges=edges,
                objective=optimization,
                population_size=int(population_size),
                elite_size=int(elite_size),
                mutation_rate=float(mutation_rate),
                generations=int(generations),
                seed=42
            )

        st.session_state["plan"] = {
            "days": days,
            "preference_label": preference_label,
            "optimization": optimization,
            "start_position": start_position,
            "start_name": str(selected_start_row["name"]),
            "selected_position": selected_position,
            "selected_rows": selected_rows,
            "result": result
        }
    except Exception as exc:
        st.error("行程生成失败")
        st.exception(exc)

# -------------------- Display results --------------------

if "plan" in st.session_state:
    plan = st.session_state["plan"]
    result = plan["result"]

    st.divider()
    st.header("游览地点建议")
    st.caption(
        f"根据「{plan['preference_label']}」为你筛选了 "
        f"{len(plan['selected_position'])} 个地点。"
    )

    # Names only, arranged in multiple columns; no UID/category/rating table.
    place_names = plan["selected_rows"]["name"].astype(str).tolist()
    place_columns = st.columns(3)
    rows_per_column = (len(place_names) + 2) // 3

    for col_index, column in enumerate(place_columns):
        with column:
            start_i = col_index * rows_per_column
            end_i = min(start_i + rows_per_column, len(place_names))
            for place_name in place_names[start_i:end_i]:
                st.markdown(f"• {html.escape(place_name)}")

    st.divider()
    st.header("最优访问路线")

    st.markdown(
        make_route_html(result["route_names"], plan["start_name"]),
        unsafe_allow_html=True
    )

    # Keep the UID route available without letting it dominate the page.
    with st.expander("查看最优访问顺序 UID"):
        st.code(
            "optimal_route = " + repr(result["optimal_route"]),
            language="python"
        )

    if plan["optimization"] == "cost":
        st.metric("总交通费用", f"¥{result['total_cost']:,.2f}")
    else:
        total_minutes = result["total_time"] / 60
        st.metric(
            "总交通时间",
            f"{total_minutes:,.1f} 分钟",
            help=f"合计 {result['total_time']:,.0f} 秒"
        )

    with st.expander("查看各路段交通信息"):
        legs_display = result["legs"].copy()
        legs_display["distance_m"] = (
            legs_display["distance_m"].round(0).astype(int)
        )
        legs_display["duration_min"] = (
            legs_display["duration_s"] / 60
        ).round(1)
        legs_display["price_yuan"] = legs_display["price_yuan"].round(2)
        legs_display = legs_display[
            [
                "from_name", "to_name", "mode",
                "distance_m", "duration_min", "price_yuan", "price_type"
            ]
        ].rename(columns={
            "from_name": "出发地点",
            "to_name": "到达地点",
            "mode": "交通方式",
            "distance_m": "距离（米）",
            "duration_min": "时间（分钟）",
            "price_yuan": "费用（元）",
            "price_type": "费用类型"
        })
        st.dataframe(
            legs_display,
            use_container_width=True,
            hide_index=True
        )

    st.subheader("下载行程")

    output = io.BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        pd.DataFrame({
            "uid": plan["selected_position"]
        }).to_excel(writer, sheet_name="selected_position", index=False)

        pd.DataFrame([{
            "uid": plan["start_position"],
            "name": plan["start_name"]
        }]).to_excel(writer, sheet_name="start_position", index=False)

        pd.DataFrame({
            "访问顺序": [
                "起点"
                if i == 0
                else "返回起点"
                if i == len(result["optimal_route"]) - 1
                else str(i)
                for i in range(len(result["optimal_route"]))
            ],
            "uid": result["optimal_route"],
            "地点名称": result["route_names"]
        }).to_excel(writer, sheet_name="optimal_route", index=False)

        result["legs"].to_excel(
            writer, sheet_name="route_legs", index=False
        )

        pd.DataFrame([{
            "optimization": plan["optimization"],
            "total_cost_yuan": result["total_cost"],
            "total_time_seconds": result["total_time"]
        }]).to_excel(writer, sheet_name="summary", index=False)

    output.seek(0)

    st.download_button(
        "下载完整行程 Excel",
        data=output.getvalue(),
        file_name="travel_plan_result.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        use_container_width=True
    )
