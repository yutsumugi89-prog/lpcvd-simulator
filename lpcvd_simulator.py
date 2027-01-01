import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score, mean_squared_error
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
# 2. モデル設定・学習（交差検証で α 自動調整 & 精度算出）
# ---------------------------------------------------------
ALPHA_CANDIDATES = [0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0]

st.sidebar.header("2. モデル設定（Ridge 正則化）")
auto_alpha = st.sidebar.checkbox("Ridge α を交差検証で自動調整", value=True)
manual_alpha = st.sidebar.number_input(
    "手動 Ridge α",
    min_value=0.1,
    max_value=200.0,
    value=5.0,
    step=0.5,
    disabled=auto_alpha,
)

@st.cache_resource
def train_and_evaluate(data, use_auto_alpha=True, fixed_alpha=5.0):
    X = data[FEATURE_COLS]
    n_samples = len(data)
    n_splits = min(5, max(2, n_samples))
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)

    models_thk = {}
    models_logp = {}
    metrics_thk = {}
    metrics_p = {}

    def _fit_eval(y_vals, is_log=False):
        y_arr = np.asarray(y_vals, dtype=float)
        if use_auto_alpha:
            cv_pipe = make_pipeline(
                StandardScaler(),
                PolynomialFeatures(degree=2),
                RidgeCV(alphas=ALPHA_CANDIDATES, cv=kf),
            )
            cv_pipe.fit(X, y_arr)
            best_alpha = float(cv_pipe.named_steps["ridgecv"].alpha_)
        else:
            best_alpha = float(fixed_alpha)

        # Out-of-fold (OOF) predictions for honest validation metrics & scatter plots
        oof = np.zeros_like(y_arr, dtype=float)
        for train_idx, val_idx in kf.split(X):
            fold_pipe = make_pipeline(
                StandardScaler(),
                PolynomialFeatures(degree=2),
                Ridge(alpha=best_alpha),
            )
            fold_pipe.fit(X.iloc[train_idx], y_arr[train_idx])
            oof[val_idx] = fold_pipe.predict(X.iloc[val_idx])

        r2 = float(r2_score(y_arr, oof))
        rmse = float(np.sqrt(mean_squared_error(y_arr, oof)))

        final_pipe = make_pipeline(
            StandardScaler(),
            PolynomialFeatures(degree=2),
            Ridge(alpha=best_alpha),
        )
        final_pipe.fit(X, y_arr)

        info = {
            "alpha": best_alpha,
            "r2": r2,
            "rmse": rmse,
            "y_true": y_arr,
            "y_oof": oof,
        }
        if is_log:
            y_real = 10.0 ** y_arr
            oof_real = 10.0 ** oof
            info["y_true_real"] = y_real
            info["y_oof_real"] = oof_real
            info["mape"] = float(np.mean(np.abs(oof_real - y_real) / np.maximum(y_real, 1e-12)) * 100.0)
        return final_pipe, info

    for col in THK_COLS:
        m, info = _fit_eval(data[col], is_log=False)
        models_thk[col] = m
        metrics_thk[col] = info

    for col in P_COLS:
        # 桁の大きいP濃度は対数変換してから学習すると安定しやすい
        y_log = np.log10(np.clip(data[col].astype(float), 1e15, None))
        m, info = _fit_eval(y_log, is_log=True)
        models_logp[col] = m
        metrics_p[col] = info

    return models_thk, models_logp, metrics_thk, metrics_p, n_splits

models_thk, models_logp, metrics_thk, metrics_p, cv_splits = train_and_evaluate(
    df, use_auto_alpha=auto_alpha, fixed_alpha=manual_alpha
)

# ---------------------------------------------------------
# 3. レシピ条件の入力（サイドバー）
# ---------------------------------------------------------
st.sidebar.header("3. レシピ条件の設定")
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

# 面内分布用グリッド作成（半径150mmの円形グリッドを生成）
max_r = 150.0
grid_vals = np.linspace(-max_r, max_r, 17)
gx, gy = np.meshgrid(grid_vals, grid_vals)
mask = (gx**2 + gy**2) <= max_r**2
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
# 7. モデル信頼性・精度検証（交差検証: 予測値 vs 実測値）
# ---------------------------------------------------------
st.subheader(f"モデル信頼性・精度検証（{cv_splits}分割交差検証）")

avg_thk_r2 = float(np.mean([metrics_thk[c]["r2"] for c in THK_COLS]))
avg_thk_rmse = float(np.mean([metrics_thk[c]["rmse"] for c in THK_COLS]))
avg_p_r2 = float(np.mean([metrics_p[c]["r2"] for c in P_COLS]))
avg_p_mape = float(np.mean([metrics_p[c]["mape"] for c in P_COLS]))

v1, v2, v3, v4 = st.columns(4)
v1.metric("膜厚 平均 R²", f"{avg_thk_r2:.3f}")
v2.metric("膜厚 平均 RMSE (nm)", f"{avg_thk_rmse:.1f}")
v3.metric("P濃度 平均 R² (log10)", f"{avg_p_r2:.3f}")
v4.metric("P濃度 平均相対誤差 (%)", f"{avg_p_mape:.1f}%")

if avg_thk_r2 < 0.7 or avg_p_r2 < 0.7:
    st.warning("R² が 0.7 未満の項目があります。条件出しの判断に使う際は、テストウェハでの確認やデータ追加を推奨します。")

val_rows = []
for slot, tc, pc in zip(SLOTS, THK_COLS, P_COLS):
    val_rows.append({
        "スロット": slot,
        "膜厚 最適α": metrics_thk[tc]["alpha"],
        "膜厚 R²": round(metrics_thk[tc]["r2"], 3),
        "膜厚 RMSE (nm)": round(metrics_thk[tc]["rmse"], 1),
        "P濃度 最適α": metrics_p[pc]["alpha"],
        "P濃度 R² (log10)": round(metrics_p[pc]["r2"], 3),
        "P濃度 RMSE (log10)": round(metrics_p[pc]["rmse"], 3),
        "P濃度 平均相対誤差 (%)": round(metrics_p[pc]["mape"], 1),
    })
st.dataframe(pd.DataFrame(val_rows), use_container_width=True, hide_index=True)

val_slot = st.selectbox("予測値 vs 実測値を表示するスロット", SLOTS, index=0, key="val_slot_sel")
mt = metrics_thk[f"膜厚_{val_slot}[nm]"]
mp = metrics_p[f"P濃度_{val_slot}[/cm3]"]

sc1, sc2 = st.columns(2)
with sc1:
    t_min = float(min(np.min(mt["y_true"]), np.min(mt["y_oof"])))
    t_max = float(max(np.max(mt["y_true"]), np.max(mt["y_oof"])))
    fig_sc_t = go.Figure()
    fig_sc_t.add_trace(go.Scatter(
        x=[t_min, t_max], y=[t_min, t_max],
        mode="lines", name="理想線 (y=x)",
        line=dict(color="gray", dash="dash", width=1.5),
    ))
    fig_sc_t.add_trace(go.Scatter(
        x=mt["y_true"], y=mt["y_oof"],
        mode="markers", name="交差検証予測",
        marker=dict(color="#1f77b4", size=7, opacity=0.75),
        text=[f"実測:{yt:.1f} nm<br>予測:{yp:.1f} nm" for yt, yp in zip(mt["y_true"], mt["y_oof"])],
        hoverinfo="text",
    ))
    fig_sc_t.update_layout(
        title=f"{val_slot} 膜厚: 実測 vs 予測 (R²={mt['r2']:.3f}, RMSE={mt['rmse']:.1f} nm)",
        xaxis_title="実測値 (nm)", yaxis_title="交差検証 予測値 (nm)",
        height=380, template="plotly_white", showlegend=False,
    )
    st.plotly_chart(fig_sc_t, use_container_width=True)

with sc2:
    p_true = mp["y_true_real"]
    p_oof = mp["y_oof_real"]
    p_min = float(min(np.min(p_true), np.min(p_oof)))
    p_max = float(max(np.max(p_true), np.max(p_oof)))
    fig_sc_p = go.Figure()
    fig_sc_p.add_trace(go.Scatter(
        x=[p_min, p_max], y=[p_min, p_max],
        mode="lines", name="理想線 (y=x)",
        line=dict(color="gray", dash="dash", width=1.5),
    ))
    fig_sc_p.add_trace(go.Scatter(
        x=p_true, y=p_oof,
        mode="markers", name="交差検証予測",
        marker=dict(color="#2ca02c", size=7, opacity=0.75),
        text=[f"実測:{yt:.2e} /cm³<br>予測:{yp:.2e} /cm³" for yt, yp in zip(p_true, p_oof)],
        hoverinfo="text",
    ))
    fig_sc_p.update_layout(
        title=f"{val_slot} P濃度: 実測 vs 予測 (R²={mp['r2']:.3f}, 誤差={mp['mape']:.1f}%)",
        xaxis_title="実測値 (/cm³)", yaxis_title="交差検証 予測値 (/cm³)",
        xaxis_type="log", yaxis_type="log",
        height=380, template="plotly_white", showlegend=False,
    )
    st.plotly_chart(fig_sc_p, use_container_width=True)

# ---------------------------------------------------------
# 8. 実測データとの答え合わせ（検証比較：手入力 & CSV）
# ---------------------------------------------------------
st.subheader("実測データとの答え合わせ（予測 vs 新規実測）")
st.caption("シミュレーション条件で実際に炉を流した測定結果を入力・アップロードし、予測値とのズレを確認できます。")

def _plot_compare_lines(pred_thk, act_thk, pred_p, act_p, label_suffix=""):
    fig_cmp = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            f"膜厚 比較 (nm){label_suffix}",
            f"P濃度 比較 (/cm³){label_suffix}",
        ),
    )
    fig_cmp.add_trace(
        go.Scatter(
            x=SLOTS, y=pred_thk, mode="lines+markers", name="膜厚 予測",
            line=dict(color="#1f77b4", width=3), marker=dict(size=8),
        ),
        row=1, col=1,
    )
    fig_cmp.add_trace(
        go.Scatter(
            x=SLOTS, y=act_thk, mode="lines+markers", name="膜厚 実測",
            line=dict(color="#d62728", width=2.5, dash="dash"), marker=dict(size=8, symbol="diamond"),
        ),
        row=1, col=1,
    )
    fig_cmp.add_trace(
        go.Scatter(
            x=SLOTS, y=pred_p, mode="lines+markers", name="P濃度 予測",
            line=dict(color="#2ca02c", width=3), marker=dict(size=8),
        ),
        row=1, col=2,
    )
    fig_cmp.add_trace(
        go.Scatter(
            x=SLOTS, y=act_p, mode="lines+markers", name="P濃度 実測",
            line=dict(color="#ff7f0e", width=2.5, dash="dash"), marker=dict(size=8, symbol="diamond"),
        ),
        row=1, col=2,
    )
    fig_cmp.update_layout(height=360, template="plotly_white", legend=dict(orientation="h", y=1.18))
    st.plotly_chart(fig_cmp, use_container_width=True)

cmp_mode = st.radio(
    "実測データの入力方法",
    ["手入力で比較（現在のレシピ条件）", "検証用CSVをアップロードして比較"],
    horizontal=True,
    key="cmp_mode_radio",
)

if cmp_mode == "手入力で比較（現在のレシピ条件）":
    if st.button("現在の予測値を実測欄にコピー", key="copy_pred_btn"):
        for i, s in enumerate(SLOTS):
            st.session_state[f"act_thk_{s}"] = round(pred_thk_slot_mean[i], 1)
            st.session_state[f"act_p_{s}"] = f"{pred_p_slot_mean[i]:.2e}"

    st.caption("※ 比較対象の予測値は、上記グラフと同じ「膜厚: 十字13点平均 / P濃度: 3点平均」です。")
    in_cols_t = st.columns(len(SLOTS))
    act_thk_vals = []
    for i, (s, c) in enumerate(zip(SLOTS, in_cols_t)):
        k = f"act_thk_{s}"
        if k not in st.session_state:
            st.session_state[k] = round(pred_thk_slot_mean[i], 1)
        val = c.number_input(f"膜厚 {s} [nm]", min_value=0.0, step=1.0, format="%.1f", key=k)
        act_thk_vals.append(float(val))

    in_cols_p = st.columns(len(SLOTS))
    act_p_vals = []
    p_parse_ok = True
    for i, (s, c) in enumerate(zip(SLOTS, in_cols_p)):
        k = f"act_p_{s}"
        if k not in st.session_state:
            st.session_state[k] = f"{pred_p_slot_mean[i]:.2e}"
        raw = c.text_input(f"P濃度 {s} [/cm³]", key=k)
        try:
            pv = float(raw)
            if pv <= 0:
                raise ValueError()
            act_p_vals.append(pv)
        except ValueError:
            p_parse_ok = False
            act_p_vals.append(np.nan)

    if not p_parse_ok:
        st.error("P濃度は正の数値（例: 1.00e+20）で入力してください。")
    else:
        thk_diffs = [a - p for a, p in zip(act_thk_vals, pred_thk_slot_mean)]
        thk_errs = [((a - p) / p * 100.0) if p != 0 else 0.0 for a, p in zip(act_thk_vals, pred_thk_slot_mean)]
        p_diffs = [a - p for a, p in zip(act_p_vals, pred_p_slot_mean)]
        p_errs = [((a - p) / p * 100.0) if p != 0 else 0.0 for a, p in zip(act_p_vals, pred_p_slot_mean)]

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("膜厚 MAE (nm)", f"{float(np.mean(np.abs(thk_diffs))):.2f}")
        m2.metric("膜厚 平均誤差率 (%)", f"{float(np.mean(np.abs(thk_errs))):.2f}%")
        m3.metric("P濃度 MAE (/cm³)", f"{float(np.mean(np.abs(p_diffs))):.2e}")
        m4.metric("P濃度 平均誤差率 (%)", f"{float(np.mean(np.abs(p_errs))):.2f}%")

        _plot_compare_lines(pred_thk_slot_mean, act_thk_vals, pred_p_slot_mean, act_p_vals)

        cmp_rows = []
        for i, s in enumerate(SLOTS):
            cmp_rows.append({
                "スロット": s,
                "膜厚 予測 (nm)": round(pred_thk_slot_mean[i], 1),
                "膜厚 実測 (nm)": round(act_thk_vals[i], 1),
                "膜厚 差 (実測−予測)": round(thk_diffs[i], 1),
                "膜厚 誤差 (%)": round(thk_errs[i], 2),
                "P濃度 予測 (/cm³)": f"{pred_p_slot_mean[i]:.2e}",
                "P濃度 実測 (/cm³)": f"{act_p_vals[i]:.2e}",
                "P濃度 差 (実測−予測)": f"{p_diffs[i]:+.2e}",
                "P濃度 誤差 (%)": round(p_errs[i], 2),
            })
        st.dataframe(pd.DataFrame(cmp_rows), use_container_width=True, hide_index=True)

else:
    val_file = st.file_uploader("検証用CSVをアップロード（学習用と同じ25列形式）", type=["csv"], key="val_csv_uploader")
    if val_file is None:
        st.info("実炉で取得した検証用CSVをアップロードすると、各行・各スロットの予測値との差を自動計算します。")
    else:
        v_raw = pd.read_csv(val_file)
        if "入力パラメータ1" in v_raw.columns:
            val_file.seek(0)
            v_raw = pd.read_csv(val_file, header=1)
        v_raw = v_raw.rename(columns={"膜厚_TC1[nm]": "膜厚_T-C1[nm]"})
        v_df = v_raw.dropna(axis=1, how="all").dropna(subset=FEATURE_COLS).reset_index(drop=True)
        v_missing = [c for c in FEATURE_COLS + THK_COLS + P_COLS if c not in v_df.columns]
        if v_missing:
            st.error(f"検証用CSVに以下の列が見つかりません: {v_missing}")
        elif len(v_df) == 0:
            st.error("検証用CSVに有効なデータ行がありません。")
        else:
            X_val = v_df[FEATURE_COLS]
            export_df = v_df[FEATURE_COLS].copy()
            slot_summary = []
            mean_pred_t, mean_act_t, mean_pred_p, mean_act_p = [], [], [], []
            all_t_abs, all_t_sq, all_p_ape = [], [], []

            for slot, tc, pc in zip(SLOTS, THK_COLS, P_COLS):
                yt = v_df[tc].astype(float).to_numpy()
                yp = models_thk[tc].predict(X_val)
                dt = yt - yp
                et = np.where(yp != 0, (dt / yp) * 100.0, 0.0)

                y_p_t = v_df[pc].astype(float).to_numpy()
                y_p_p = 10.0 ** models_logp[pc].predict(X_val)
                dp = y_p_t - y_p_p
                ep = np.where(y_p_p != 0, (dp / y_p_p) * 100.0, 0.0)

                mean_pred_t.append(float(np.mean(yp)))
                mean_act_t.append(float(np.mean(yt)))
                mean_pred_p.append(float(np.mean(y_p_p)))
                mean_act_p.append(float(np.mean(y_p_t)))

                all_t_abs.extend(np.abs(dt).tolist())
                all_t_sq.extend((dt ** 2).tolist())
                all_p_ape.extend(np.abs(ep).tolist())

                slot_summary.append({
                    "スロット": slot,
                    "膜厚 平均差 (実測−予測, nm)": round(float(np.mean(dt)), 2),
                    "膜厚 MAE (nm)": round(float(np.mean(np.abs(dt))), 2),
                    "膜厚 RMSE (nm)": round(float(np.sqrt(np.mean(dt ** 2))), 2),
                    "膜厚 平均誤差 (%)": round(float(np.mean(np.abs(et))), 2),
                    "P濃度 平均誤差 (%)": round(float(np.mean(np.abs(ep))), 2),
                })

                export_df[f"膜厚_{slot}_実測"] = np.round(yt, 1)
                export_df[f"膜厚_{slot}_予測"] = np.round(yp, 1)
                export_df[f"膜厚_{slot}_差"] = np.round(dt, 1)
                export_df[f"P濃度_{slot}_実測"] = y_p_t
                export_df[f"P濃度_{slot}_予測"] = y_p_p
                export_df[f"P濃度_{slot}_誤差%"] = np.round(ep, 2)

            vm1, vm2, vm3, vm4 = st.columns(4)
            vm1.metric("検証データ行数", f"{len(v_df)}")
            vm2.metric("膜厚 MAE (nm)", f"{float(np.mean(all_t_abs)):.2f}")
            vm3.metric("膜厚 RMSE (nm)", f"{float(np.sqrt(np.mean(all_t_sq))):.2f}")
            vm4.metric("P濃度 平均誤差率 (%)", f"{float(np.mean(all_p_ape)):.2f}%")

            _plot_compare_lines(mean_pred_t, mean_act_t, mean_pred_p, mean_act_p, label_suffix="（検証CSV平均）")
            st.dataframe(pd.DataFrame(slot_summary), use_container_width=True, hide_index=True)

            csv_bytes = export_df.to_csv(index=False).encode("utf-8-sig")
            st.download_button(
                label="検証結果（実測・予測・差分）をCSVでダウンロード",
                data=csv_bytes,
                file_name="lpcvd_verification_diff.csv",
                mime="text/csv",
            )
            with st.expander("行ごとの詳細比較を表示"):
                st.dataframe(export_df)

# ---------------------------------------------------------
# 9. 学習データ確認用
# ---------------------------------------------------------
with st.expander("学習に使用しているデータ一覧を表示"):
    st.dataframe(df)
