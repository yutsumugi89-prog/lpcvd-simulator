import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ---------------------------------------------------------
# ページ設定
# ---------------------------------------------------------
st.set_page_config(page_title="P-Doped Poly-Si 6スロット＆面内シミュレータ", layout="wide")
st.title("LP-CVD (P-Doped Poly-Si) 膜厚・P濃度シミュレータ")
st.markdown("5ゾーン温度・3ゾーンPH₃制御・6スロット測定・ウェハ面内座標(X, Y)に対応した予測アプリです。")

# ---------------------------------------------------------
# カラム定義
# ---------------------------------------------------------
RECIPE_COLS = [
    "SiH4[sccm]", "PH3_TOP[sccm]", "PH3_CENTER[sccm]", "PH3_BOTTOM[sccm]",
    "圧力[Pa]", "TEMP_TOP[℃]", "TEMP_T-C[℃]", "TEMP_CENTER[℃]", "TEMP_C-B[℃]", "TEMP_BOTTOM[℃]", "Time"
]
COORD_COLS = ["X[mm]", "Y[mm]"]
FEATURE_COLS = RECIPE_COLS + COORD_COLS

SLOTS = ["TOP", "T-C1", "T-C2", "C-B1", "C-B2", "BOTTOM"]
THK_COLS = [f"膜厚_{s}[nm]" for s in SLOTS]
P_COLS = [f"P濃度_{s}[/cm3]" for s in SLOTS]

# ---------------------------------------------------------
# ダミーデータ生成（CSV未アップロード時の動作確認用）
# ---------------------------------------------------------
def generate_dummy_data(n_batches=20):
    np.random.seed(42)
    # 200mmウェハを想定した代表的な面内測定座標（13点）
    xy_points = [
        (0, 0),
        (45, 0), (-45, 0), (0, 45), (0, -45),
        (90, 0), (-90, 0), (0, 90), (0, -90),
        (64, 64), (-64, 64), (64, -64), (-64, -64)
    ]
    rows = []
    for _ in range(n_batches):
        sih4 = np.random.uniform(400, 600)
        ph3_t = np.random.uniform(10, 30)
        ph3_c = np.random.uniform(10, 30)
        ph3_b = np.random.uniform(10, 30)
        press = np.random.uniform(40, 80)
        t_c = np.random.uniform(535, 555)
        t_t = t_c + np.random.uniform(-4, 4)
        t_tc = t_c + np.random.uniform(-2, 2)
        t_cb = t_c + np.random.uniform(-2, 2)
        t_b = t_c + np.random.uniform(-4, 4)
        time_val = np.random.uniform(30, 90)

        for x, y in xy_points:
            r = np.sqrt(x**2 + y**2) / 100.0  # 正規化した半径
            ph3_avg = (ph3_t + ph3_c + ph3_b) / 3.0
            ph3_ratio = ph3_avg / sih4

            base_rate = 5.0 * np.exp((t_c - 545) * 0.04) * (1 - 6.0 * ph3_ratio) * (press / 60)
            # スロットごとの基準膜厚（端部はやや下がる・エッジは厚くなるブルズアイ分布を模擬）
            slot_thk = []
            slot_p = []
            temp_list = [t_t, t_tc, (t_tc + t_c)/2, (t_c + t_cb)/2, t_cb, t_b]
            ph3_list = [ph3_t, (ph3_t + ph3_c)/2, ph3_c, ph3_c, (ph3_c + ph3_b)/2, ph3_b]

            for st_temp, st_ph3 in zip(temp_list, ph3_list):
                thk = base_rate * (1 + 0.015 * (st_temp - t_c)) * (1 + 0.04 * r**2) * time_val + np.random.normal(0, 3)
                p_conc = 1e20 * (st_ph3 / 20.0) * (500.0 / sih4) * np.exp(-(st_temp - 545) * 0.01) * (1 - 0.05 * r**2)
                p_conc *= np.random.uniform(0.95, 1.05)
                slot_thk.append(round(max(thk, 10), 1))
                slot_p.append(float(f"{p_conc:.2e}"))

            rows.append([
                round(sih4, 1), round(ph3_t, 1), round(ph3_c, 1), round(ph3_b, 1),
                round(press, 1), round(t_t, 1), round(t_tc, 1), round(t_c, 1), round(t_cb, 1), round(t_b, 1),
                round(time_val, 1), x, y
            ] + slot_thk + slot_p)

    return pd.DataFrame(rows, columns=FEATURE_COLS + THK_COLS + P_COLS)

# ---------------------------------------------------------
# 1. データ読み込み・前処理
# ---------------------------------------------------------
st.sidebar.header("1. データの読み込み")
uploaded_file = st.sidebar.file_uploader("過去データのCSVをアップロード", type=["csv"])

if uploaded_file is not None:
    df_raw = pd.read_csv(uploaded_file)
    # 1行目が「入力パラメータ1...」で2行目がヘッダーになっている場合に対応
    if "入力パラメータ1" in df_raw.columns:
        uploaded_file.seek(0)
        df_raw = pd.read_csv(uploaded_file, header=1)
    # 表記揺れ吸収（例: 膜厚_TC1[nm] -> 膜厚_T-C1[nm]）
    df_raw = df_raw.rename(columns={"膜厚_TC1[nm]": "膜厚_T-C1[nm]"})
    # 不要な空列を削除
    df = df_raw.dropna(axis=1, how="all").dropna(subset=FEATURE_COLS)
    st.sidebar.success(f"CSVを読み込みました（{len(df)} 行）")
else:
    df = generate_dummy_data(20)
    st.sidebar.info("現在はサンプル（ダミー）データで動作しています。")

# 必須カラムチェック
missing = [c for c in FEATURE_COLS + THK_COLS + P_COLS if c not in df.columns]
if missing:
    st.error(f"CSVに以下の列が見つかりません: {missing}")
    st.stop()

# ---------------------------------------------------------
# 2. モデル学習（P濃度はlog10変換して学習）
# ---------------------------------------------------------
@st.cache_resource
def train_models(data):
    X = data[FEATURE_COLS]
    models_thk = {}
    models_logp = {}
    for col in THK_COLS:
        m = make_pipeline(StandardScaler(), PolynomialFeatures(degree=2), Ridge(alpha=5.0))
        m.fit(X, data[col])
        models_thk[col] = m
    for col in P_COLS:
        # 桁の大きいP濃度は対数変換してから学習すると安定しやすい
        y_log = np.log10(np.clip(data[col].astype(float), 1e15, None))
        m = make_pipeline(StandardScaler(), PolynomialFeatures(degree=2), Ridge(alpha=5.0))
        m.fit(X, y_log)
        models_logp[col] = m
    return models_thk, models_logp

models_thk, models_logp = train_models(df)

# ---------------------------------------------------------
# 3. レシピ条件の入力（サイドバー）
# ---------------------------------------------------------
st.sidebar.header("2. レシピ条件の設定")
st.sidebar.caption("スライダー・数値入力（キーボード）のどちらからでも調整できます。")

def make_slider(label, col_name, step=0.5):
    min_v, max_v, mean_v = float(df[col_name].min()), float(df[col_name].max()), float(df[col_name].mean())
    if min_v == max_v:
        st.number_input(label, value=min_v, disabled=True, key=f"const_{col_name}")
        return min_v

    base_key = f"param_{col_name}"
    slider_key = f"slider_{col_name}"
    num_key = f"num_{col_name}"
    fmt = "%.1f" if step >= 0.1 else "%.2f"

    if base_key not in st.session_state:
        st.session_state[base_key] = mean_v
    val = float(np.clip(st.session_state[base_key], min_v, max_v))
    st.session_state[base_key] = val

    if slider_key not in st.session_state:
        st.session_state[slider_key] = val
    else:
        st.session_state[slider_key] = float(np.clip(st.session_state[slider_key], min_v, max_v))

    if num_key not in st.session_state:
        st.session_state[num_key] = val
    else:
        st.session_state[num_key] = float(np.clip(st.session_state[num_key], min_v, max_v))

    def _sync_from_slider():
        v = float(st.session_state[slider_key])
        st.session_state[base_key] = v
        st.session_state[num_key] = v

    def _sync_from_num():
        v = float(st.session_state[num_key])
        st.session_state[base_key] = v
        st.session_state[slider_key] = v

    st.markdown(f"**{label}**")
    c_sl, c_num = st.columns([3, 2])
    with c_sl:
        st.slider(
            label,
            min_value=min_v,
            max_value=max_v,
            step=step,
            key=slider_key,
            on_change=_sync_from_slider,
            label_visibility="collapsed",
        )
    with c_num:
        st.number_input(
            label,
            min_value=min_v,
            max_value=max_v,
            step=step,
            format=fmt,
            key=num_key,
            on_change=_sync_from_num,
            label_visibility="collapsed",
        )
    return float(st.session_state[base_key])

with st.sidebar.expander("ガス流量・圧力・時間", expanded=True):
    in_sih4 = make_slider("SiH4 [sccm]", "SiH4[sccm]", 5.0)
    in_ph3_t = make_slider("PH3_TOP [sccm]", "PH3_TOP[sccm]", 0.5)
    in_ph3_c = make_slider("PH3_CENTER [sccm]", "PH3_CENTER[sccm]", 0.5)
    in_ph3_b = make_slider("PH3_BOTTOM [sccm]", "PH3_BOTTOM[sccm]", 0.5)
    in_press = make_slider("圧力 [Pa]", "圧力[Pa]", 1.0)
    in_time = make_slider("Time", "Time", 1.0)

with st.sidebar.expander("炉内温度プロファイル (5ゾーン)", expanded=True):
    in_t_t = make_slider("TEMP_TOP [℃]", "TEMP_TOP[℃]", 0.5)
    in_t_tc = make_slider("TEMP_T-C [℃]", "TEMP_T-C[℃]", 0.5)
    in_t_c = make_slider("TEMP_CENTER [℃]", "TEMP_CENTER[℃]", 0.5)
    in_t_cb = make_slider("TEMP_C-B [℃]", "TEMP_C-B[℃]", 0.5)
    in_t_b = make_slider("TEMP_BOTTOM [℃]", "TEMP_BOTTOM[℃]", 0.5)

recipe_vals = [in_sih4, in_ph3_t, in_ph3_c, in_ph3_b, in_press, in_t_t, in_t_tc, in_t_c, in_t_cb, in_t_b, in_time]

# ---------------------------------------------------------
# 4. 予測実行（膜厚: 十字13点 / P濃度: 3点 / 面内グリッド）
# ---------------------------------------------------------
# 膜厚用 十字形13点: (0,0), (±49,0), (0,±49), (±98,0), (0,±98), (±147,0), (0,±147)
CROSS_XY_POINTS = [
    (0.0, 0.0),
    (49.0, 0.0), (-49.0, 0.0), (0.0, 49.0), (0.0, -49.0),
    (98.0, 0.0), (-98.0, 0.0), (0.0, 98.0), (0.0, -98.0),
    (147.0, 0.0), (-147.0, 0.0), (0.0, 147.0), (0.0, -147.0),
]
# P濃度用 3点: (0,0), (0,49), (0,98)
P_XY_POINTS = [
    (0.0, 0.0),
    (0.0, 49.0),
    (0.0, 98.0),
]
cross_df = pd.DataFrame([recipe_vals + [x, y] for x, y in CROSS_XY_POINTS], columns=FEATURE_COLS)
p_df = pd.DataFrame([recipe_vals + [x, y] for x, y in P_XY_POINTS], columns=FEATURE_COLS)

# 膜厚: 13点×6スロット = 計78点 / P濃度: 3点×6スロット = 計18点
pred_thk_all = {c: models_thk[c].predict(cross_df) for c in THK_COLS}
pred_p_all = {c: 10 ** models_logp[c].predict(p_df) for c in P_COLS}

# 各スロットの平均（棒グラフ用）
pred_thk_slot_mean = [float(np.mean(pred_thk_all[c])) for c in THK_COLS]
pred_p_slot_mean = [float(np.mean(pred_p_all[c])) for c in P_COLS]

# バッチ内KPI用配列
flat_thk_78 = np.concatenate([pred_thk_all[c] for c in THK_COLS])
flat_p_18 = np.concatenate([pred_p_all[c] for c in P_COLS])

# 面内分布用グリッド作成（過去データのX, Y範囲から円形グリッドを生成）
max_r = max(np.sqrt(df["X[mm]"]**2 + df["Y[mm]"]**2).max(), 100.0)
grid_vals = np.linspace(-max_r, max_r, 17)
gx, gy = np.meshgrid(grid_vals, grid_vals)
mask = (gx**2 + gy**2) <= (max_r * 1.02)**2
flat_x, flat_y = gx[mask], gy[mask]

grid_df = pd.DataFrame([recipe_vals + [x, y] for x, y in zip(flat_x, flat_y)], columns=FEATURE_COLS)

# ---------------------------------------------------------
# 5. KPI・6スロットプロファイル表示
# ---------------------------------------------------------
thk_mean = float(np.mean(flat_thk_78))
thk_unif = float(((np.max(flat_thk_78) - np.min(flat_thk_78)) / (2 * thk_mean)) * 100) if thk_mean != 0 else 0.0
p_mean = float(np.mean(flat_p_18))
p_unif = float(((np.max(flat_p_18) - np.min(flat_p_18)) / (2 * p_mean)) * 100) if p_mean != 0 else 0.0

k1, k2, k3, k4 = st.columns(4)
k1.metric("バッチ内面内平均膜厚 (nm)", f"{thk_mean:.1f}")
k2.metric("バッチ内 膜厚均一性 (±%)", f"±{thk_unif:.2f}%")
k3.metric("バッチ内面内平均 P濃度 (/cm³)", f"{p_mean:.2e}")
k4.metric("バッチ内 P濃度均一性 (±%)", f"±{p_unif:.2f}%")
st.caption("※ 膜厚: 十字13点 (0,0), (±49,0), (0,±49), (±98,0), (0,±98), (±147,0), (0,±147) [mm] × 6スロット = 計78点 ／ P濃度: 3点 (0,0), (0,49), (0,98) [mm] × 6スロット = 計18点")

fig_slot = make_subplots(rows=1, cols=2, subplot_titles=("6スロット別 面内平均膜厚 (nm, 十字13点)", "6スロット別 面内平均P濃度 (/cm³, 3点)"))
fig_slot.add_trace(
    go.Scatter(
        x=SLOTS,
        y=pred_thk_slot_mean,
        mode="lines+markers+text",
        text=[f"{v:.1f}" for v in pred_thk_slot_mean],
        textposition="top center",
        line=dict(color="#1f77b4", width=3),
        marker=dict(color="#1f77b4", size=9),
    ),
    row=1, col=1
)
fig_slot.add_trace(
    go.Scatter(
        x=SLOTS,
        y=pred_p_slot_mean,
        mode="lines+markers+text",
        text=[f"{v:.2e}" for v in pred_p_slot_mean],
        textposition="top center",
        line=dict(color="#2ca02c", width=3),
        marker=dict(color="#2ca02c", size=9),
    ),
    row=1, col=2
)
fig_slot.update_layout(height=360, showlegend=False, template="plotly_white")
st.plotly_chart(fig_slot, use_container_width=True)

# ---------------------------------------------------------
# 6. 選択スロットのウェハ面内分布マップ (X, Y)
# ---------------------------------------------------------
st.subheader("ウェハ面内分布シミュレーション (X, Y)")
sel_slot = st.selectbox("面内マップを表示するスロットを選択", SLOTS, index=0)
thk_col = f"膜厚_{sel_slot}[nm]"
p_col = f"P濃度_{sel_slot}[/cm3]"

pred_grid_thk = models_thk[thk_col].predict(grid_df)
pred_grid_p = 10 ** models_logp[p_col].predict(grid_df)

w1, w2 = st.columns(2)
with w1:
    fig_map_t = go.Figure(data=go.Scatter(
        x=flat_x, y=flat_y, mode="markers",
        marker=dict(size=14, color=pred_grid_thk, colorscale="Viridis", showscale=True, colorbar=dict(title="nm")),
        text=[f"X:{x:.0f}, Y:{y:.0f}<br>膜厚:{v:.1f} nm" for x, y, v in zip(flat_x, flat_y, pred_grid_thk)],
        hoverinfo="text"
    ))
    fig_map_t.update_layout(
        title=f"{sel_slot} 膜厚 面内マップ (nm)",
        xaxis_title="X [mm]", yaxis_title="Y [mm]",
        height=420, yaxis_scaleanchor="x", template="plotly_white"
    )
    st.plotly_chart(fig_map_t, use_container_width=True)

with w2:
    fig_map_p = go.Figure(data=go.Scatter(
        x=flat_x, y=flat_y, mode="markers",
        marker=dict(size=14, color=pred_grid_p, colorscale="Plasma", showscale=True, colorbar=dict(title="/cm³")),
        text=[f"X:{x:.0f}, Y:{y:.0f}<br>P濃度:{v:.2e} /cm³" for x, y, v in zip(flat_x, flat_y, pred_grid_p)],
        hoverinfo="text"
    ))
    fig_map_p.update_layout(
        title=f"{sel_slot} P濃度 面内マップ (/cm³)",
        xaxis_title="X [mm]", yaxis_title="Y [mm]",
        height=420, yaxis_scaleanchor="x", template="plotly_white"
    )
    st.plotly_chart(fig_map_p, use_container_width=True)

# ---------------------------------------------------------
# 7. 学習データ確認用
# ---------------------------------------------------------
with st.expander("学習に使用しているデータ一覧を表示"):
    st.dataframe(df)
