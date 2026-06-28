# ============================================================
# PRÁCTICA DE LABORATORIO 2 - REGRESIÓN LOGÍSTICA
# Universidad Nacional José Faustino Sánchez Carrión
# App Streamlit interactiva
# ============================================================
# INSTALACIÓN:
#   pip install streamlit pandas numpy matplotlib seaborn scikit-learn statsmodels
# EJECUCIÓN:
#   streamlit run app_regresion_logistica.py
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix,
    classification_report, roc_curve
)
import statsmodels.api as sm
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# CONFIGURACIÓN GENERAL DE LA PÁGINA
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Regresión Logística - Lab 2",
    page_icon="🎓",
    layout="wide"
)

st.markdown("""
<style>
    .header-box {
        background: linear-gradient(135deg, #1a237e, #283593);
        color: white;
        padding: 20px 30px;
        border-radius: 12px;
        margin-bottom: 20px;
    }
    .metric-card {
        background: #f0f4ff;
        border-left: 5px solid #3f51b5;
        padding: 12px 16px;
        border-radius: 8px;
        margin: 6px 0;
    }
    .section-title {
        color: #1a237e;
        font-size: 1.3em;
        font-weight: bold;
        margin-top: 10px;
        border-bottom: 2px solid #3f51b5;
        padding-bottom: 4px;
    }
    .insight-box {
        background: #e8f5e9;
        border-left: 5px solid #4caf50;
        padding: 12px 16px;
        border-radius: 8px;
        margin: 6px 0;
    }
    .warning-box {
        background: #fff3e0;
        border-left: 5px solid #ff9800;
        padding: 12px 16px;
        border-radius: 8px;
        margin: 6px 0;
    }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# ENCABEZADO
# ─────────────────────────────────────────────
st.markdown("""
<div class="header-box">
    <h2 style="margin:0">🎓 Práctica de Laboratorio 2 — Regresión Logística</h2>
    <p style="margin:4px 0 0 0; opacity:0.85">
        Universidad Nacional José Faustino Sánchez Carrión &nbsp;|&nbsp;
        Laboratorio de Automatización — Ciclo X &nbsp;|&nbsp;
        Docente: Ing. Gregorio Collazos Ramírez
    </p>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# SIDEBAR — CONFIGURACIÓN
# ─────────────────────────────────────────────
with st.sidebar:
    st.image("https://upload.wikimedia.org/wikipedia/commons/thumb/0/05/Scikit_learn_logo_small.svg/260px-Scikit_learn_logo_small.svg.png", width=120)
    st.markdown("## ⚙️ Configuración")

    st.markdown("### 📂 Fuente de datos")
    fuente = st.radio("Selecciona la fuente:", ["Subir CSV propio", "Dataset de demostración"])

    df_cargado = None
    if fuente == "Subir CSV propio":
        archivo = st.file_uploader("Sube tu archivo CSV", type=["csv"])
        if archivo:
            df_cargado = pd.read_csv(archivo)
            st.success(f"✅ Archivo cargado: {archivo.name}")
    else:
        st.info("Se usará un dataset sintético de aprobación estudiantil.")

    st.markdown("---")
    st.markdown("### 🎛️ Parámetros del modelo")
    test_size   = st.slider("Tamaño del conjunto de prueba (%)", 10, 40, 20) / 100
    C_value     = st.select_slider("Regularización C", options=[0.01, 0.1, 1.0, 10.0, 100.0], value=1.0)
    penalty     = st.selectbox("Tipo de regularización", ["l2", "l1"], index=0)
    umbral      = st.slider("Umbral de decisión", 0.10, 0.90, 0.50, 0.05)
    random_seed = st.number_input("Semilla aleatoria", value=42, step=1)

    st.markdown("---")
    st.caption("Práctica Lab 2 · 2do Módulo · ML Supervisado")

# ─────────────────────────────────────────────
# GENERAR O CARGAR DATOS
# ─────────────────────────────────────────────
@st.cache_data
def generar_dataset(seed=42, n=300):
    np.random.seed(seed)
    df = pd.DataFrame({
        "StudyHours":  np.random.uniform(0, 10, n),
        "Attendance":  np.random.uniform(50, 100, n),
        "PrevScore":   np.random.uniform(30, 100, n),
        "Assignments": np.random.uniform(0, 10, n),
        "Sleep":       np.random.uniform(4, 10, n),
        "Anxiety":     np.random.uniform(1, 10, n),
    })
    log_odds = (
        -8
        + 0.50 * df["StudyHours"]
        + 0.06 * df["Attendance"]
        + 0.05 * df["PrevScore"]
        + 0.30 * df["Assignments"]
        + 0.10 * df["Sleep"]
        - 0.10 * df["Anxiety"]
        + np.random.normal(0, 0.5, n)
    )
    prob = 1 / (1 + np.exp(-log_odds))
    df["PassFail"] = (prob > 0.5).astype(int)
    return df

if df_cargado is not None:
    df = df_cargado
    st.sidebar.success(f"Usando CSV: {df.shape[0]} filas × {df.shape[1]} columnas")
else:
    df = generar_dataset(seed=int(random_seed))

# Detectar columna objetivo
if "PassFail" in df.columns:
    target_col = "PassFail"
else:
    target_col = st.sidebar.selectbox("Columna objetivo (0/1)", df.columns.tolist())

feature_cols = [c for c in df.columns if c != target_col]

# ─────────────────────────────────────────────
# TABS PRINCIPALES
# ─────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Exploración",
    "🤖 Modelo",
    "📈 Evaluación",
    "💡 Interpretación",
    "🔮 Predicción"
])

# ══════════════════════════════════════════════
# TAB 1 — EXPLORACIÓN DE DATOS
# ══════════════════════════════════════════════
with tab1:
    st.markdown('<p class="section-title">📊 Exploración del Dataset</p>', unsafe_allow_html=True)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total de registros", df.shape[0])
    col2.metric("Variables predictoras", len(feature_cols))
    aprobados = int(df[target_col].sum())
    col3.metric("Aprobados (1)", aprobados)
    col4.metric("Reprobados (0)", df.shape[0] - aprobados)

    st.markdown("#### Vista previa del dataset")
    st.dataframe(df.head(10), use_container_width=True)

    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown("#### Estadísticas descriptivas")
        st.dataframe(df.describe().round(3), use_container_width=True)

    with col_b:
        st.markdown("#### Distribución de PassFail")
        fig, ax = plt.subplots(figsize=(4, 3))
        counts = df[target_col].value_counts()
        colors_pie = ["#ef5350", "#42a5f5"]
        ax.pie(counts, labels=["Reprobado (0)", "Aprobado (1)"],
               autopct="%1.1f%%", colors=colors_pie, startangle=90,
               wedgeprops=dict(edgecolor="white", linewidth=2))
        ax.set_title("Distribución de clases")
        st.pyplot(fig, use_container_width=True)
        plt.close()

    st.markdown("#### Correlación entre variables")
    fig, ax = plt.subplots(figsize=(8, 4))
    corr = df.corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm",
                center=0, ax=ax, linewidths=0.5)
    ax.set_title("Mapa de calor — Correlaciones")
    st.pyplot(fig, use_container_width=True)
    plt.close()

    st.markdown("#### Distribución de variables por clase")
    var_sel = st.selectbox("Selecciona una variable:", feature_cols)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3))
    df.groupby(target_col)[var_sel].plot(kind="kde", ax=axes[0], legend=True)
    axes[0].set_title(f"Densidad de {var_sel} por clase")
    axes[0].legend(["Reprobado (0)", "Aprobado (1)"])
    axes[1].boxplot(
        [df[df[target_col] == 0][var_sel], df[df[target_col] == 1][var_sel]],
        labels=["Reprobado", "Aprobado"],
        patch_artist=True,
        boxprops=dict(facecolor="#bbdefb")
    )
    axes[1].set_title(f"Boxplot de {var_sel}")
    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close()

# ══════════════════════════════════════════════
# TAB 2 — ENTRENAMIENTO DEL MODELO
# ══════════════════════════════════════════════
with tab2:
    st.markdown('<p class="section-title">🤖 Preparación y Entrenamiento</p>', unsafe_allow_html=True)

    # Preparar datos
    X = df[feature_cols].copy()
    y = df[target_col].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=int(random_seed), stratify=y
    )

    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc  = scaler.transform(X_test)

    col1, col2, col3 = st.columns(3)
    col1.metric("Train", f"{X_train.shape[0]} muestras")
    col2.metric("Test",  f"{X_test.shape[0]} muestras")
    col3.metric("Variables", len(feature_cols))

    # Análisis estadístico con statsmodels
    st.markdown("#### 📐 Análisis Estadístico — Coeficientes β y p-valores")
    X_train_sm = sm.add_constant(X_train_sc)
    logit_sm   = sm.Logit(y_train.values, X_train_sm)
    result_sm  = logit_sm.fit(disp=0)

    names = ["Intercepto"] + feature_cols
    coef_df = pd.DataFrame({
        "Variable":      names,
        "Coeficiente (β)": result_sm.params.values,
        "Odds Ratio":    np.exp(result_sm.params.values),
        "p-valor":       result_sm.pvalues.values,
    })
    coef_df["Significancia"] = coef_df["p-valor"].apply(
        lambda p: "*** (p<0.001)" if p < 0.001 else
                  "** (p<0.01)"   if p < 0.01  else
                  "* (p<0.05)"    if p < 0.05  else
                  ". (p<0.10)"    if p < 0.10  else
                  "NS"
    )

    def color_sig(val):
        if "***" in str(val): return "background-color:#c8e6c9; color:#1b5e20"
        if "**"  in str(val): return "background-color:#dcedc8; color:#33691e"
        if "*"   in str(val): return "background-color:#fff9c4; color:#f57f17"
        if "NS"  in str(val): return "background-color:#ffcdd2; color:#b71c1c"
        return ""

    st.dataframe(
        coef_df.style
            .format({"Coeficiente (β)": "{:+.4f}", "Odds Ratio": "{:.4f}", "p-valor": "{:.4f}"})
            .applymap(color_sig, subset=["Significancia"]),
        use_container_width=True
    )

    st.markdown("""
    <div class="insight-box">
    <b>Leyenda de significancia:</b><br>
    🟢 *** p&lt;0.001 — Altamente significativo &nbsp;|&nbsp;
    🟡 ** p&lt;0.01 — Muy significativo &nbsp;|&nbsp;
    🟡 * p&lt;0.05 — Significativo &nbsp;|&nbsp;
    🔴 NS — No significativo
    </div>
    """, unsafe_allow_html=True)

    # Entrenamiento sklearn
    st.markdown("#### 🏋️ Entrenamiento con scikit-learn")
    solver = "liblinear" if penalty == "l1" else "lbfgs"
    model  = LogisticRegression(C=C_value, penalty=penalty, solver=solver,
                                 random_state=int(random_seed), max_iter=1000)
    model.fit(X_train_sc, y_train)
    st.success(f"✅ Modelo entrenado — Penalty: {penalty.upper()} | C={C_value} | Solver: {solver}")

    # Guardar en session para otros tabs
    st.session_state["model"]      = model
    st.session_state["scaler"]     = scaler
    st.session_state["X_test_sc"]  = X_test_sc
    st.session_state["y_test"]     = y_test
    st.session_state["feature_cols"] = feature_cols
    st.session_state["coef_df"]    = coef_df
    st.session_state["umbral"]     = umbral

# ══════════════════════════════════════════════
# TAB 3 — EVALUACIÓN
# ══════════════════════════════════════════════
with tab3:
    st.markdown('<p class="section-title">📈 Evaluación del Modelo</p>', unsafe_allow_html=True)

    if "model" not in st.session_state:
        st.warning("⚠️ Ve primero a la pestaña **Modelo** para entrenar.")
    else:
        model_e   = st.session_state["model"]
        X_test_e  = st.session_state["X_test_sc"]
        y_test_e  = st.session_state["y_test"]
        umb       = st.session_state["umbral"]

        y_prob = model_e.predict_proba(X_test_e)[:, 1]
        y_pred = (y_prob >= umb).astype(int)

        acc    = accuracy_score(y_test_e, y_pred)
        prec   = precision_score(y_test_e, y_pred, zero_division=0)
        rec    = recall_score(y_test_e, y_pred, zero_division=0)
        f1     = f1_score(y_test_e, y_pred, zero_division=0)
        auc    = roc_auc_score(y_test_e, y_prob)

        # Métricas
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("🎯 Accuracy",  f"{acc:.3f}",  f"{acc*100:.1f}%")
        c2.metric("🔍 Precision", f"{prec:.3f}")
        c3.metric("📡 Recall",    f"{rec:.3f}")
        c4.metric("⚖️ F1-Score",  f"{f1:.3f}")
        c5.metric("📉 ROC-AUC",   f"{auc:.3f}")

        # Calidad AUC
        if auc > 0.9:   q, qc = "EXCELENTE ✅", "#c8e6c9"
        elif auc > 0.8: q, qc = "BUENO 👍",     "#dcedc8"
        elif auc > 0.7: q, qc = "ACEPTABLE 🟡", "#fff9c4"
        else:           q, qc = "POBRE ❌",      "#ffcdd2"

        st.markdown(f"""
        <div style="background:{qc}; padding:10px 16px; border-radius:8px; margin:8px 0;">
        <b>Calidad del modelo (ROC-AUC = {auc:.4f}):</b> {q}
        </div>""", unsafe_allow_html=True)

        st.markdown("---")
        col_izq, col_der = st.columns(2)

        # Matriz de confusión
        with col_izq:
            st.markdown("#### Matriz de Confusión")
            cm = confusion_matrix(y_test_e, y_pred)
            fig, ax = plt.subplots(figsize=(5, 4))
            sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                        xticklabels=["Pred. Reprobado", "Pred. Aprobado"],
                        yticklabels=["Real Reprobado",  "Real Aprobado"],
                        linewidths=1, linecolor="white")
            ax.set_ylabel("Valor Real", fontweight="bold")
            ax.set_xlabel("Valor Predicho", fontweight="bold")
            ax.set_title("Matriz de Confusión", fontweight="bold")
            tn, fp, fn, tp_v = cm.ravel()
            ax.text(0.5, -0.18,
                    f"TP={tp_v}  TN={tn}  FP={fp}  FN={fn}",
                    ha="center", transform=ax.transAxes,
                    fontsize=9, color="gray")
            st.pyplot(fig, use_container_width=True)
            plt.close()

        # Curva ROC
        with col_der:
            st.markdown("#### Curva ROC")
            fpr, tpr, _ = roc_curve(y_test_e, y_prob)
            fig, ax = plt.subplots(figsize=(5, 4))
            ax.plot(fpr, tpr, color="#3f51b5", lw=2.5,
                    label=f"ROC (AUC = {auc:.3f})")
            ax.fill_between(fpr, tpr, alpha=0.15, color="#3f51b5")
            ax.plot([0, 1], [0, 1], "k--", lw=1, label="Aleatorio (AUC=0.5)")
            ax.set_xlabel("Tasa Falsos Positivos (FPR)", fontweight="bold")
            ax.set_ylabel("Tasa Verdaderos Positivos (TPR)", fontweight="bold")
            ax.set_title("Curva ROC", fontweight="bold")
            ax.legend()
            ax.grid(alpha=0.3)
            st.pyplot(fig, use_container_width=True)
            plt.close()

        # Distribución de probabilidades predichas
        st.markdown("#### Distribución de Probabilidades Predichas")
        fig, ax = plt.subplots(figsize=(9, 3))
        ax.hist(y_prob[y_test_e == 0], bins=25, alpha=0.6,
                color="#ef5350", label="Reprobado (0)", edgecolor="white")
        ax.hist(y_prob[y_test_e == 1], bins=25, alpha=0.6,
                color="#42a5f5", label="Aprobado (1)",  edgecolor="white")
        ax.axvline(umb, color="black", linestyle="--", lw=2,
                   label=f"Umbral = {umb}")
        ax.set_xlabel("Probabilidad predicha P(Y=1)")
        ax.set_ylabel("Frecuencia")
        ax.set_title("Separación de clases por probabilidad")
        ax.legend()
        ax.grid(alpha=0.3)
        st.pyplot(fig, use_container_width=True)
        plt.close()

        # Reporte completo
        st.markdown("#### Reporte de Clasificación Completo")
        rep = classification_report(y_test_e, y_pred,
                                    target_names=["Reprobado", "Aprobado"],
                                    output_dict=True)
        st.dataframe(pd.DataFrame(rep).T.round(4), use_container_width=True)

# ══════════════════════════════════════════════
# TAB 4 — INTERPRETACIÓN
# ══════════════════════════════════════════════
with tab4:
    st.markdown('<p class="section-title">💡 Interpretación de Resultados</p>', unsafe_allow_html=True)

    if "model" not in st.session_state:
        st.warning("⚠️ Entrena el modelo primero en la pestaña **Modelo**.")
    else:
        model_i  = st.session_state["model"]
        coef_df_i = st.session_state["coef_df"]
        feats    = st.session_state["feature_cols"]
        coefs    = model_i.coef_[0]

        # Gráfico de coeficientes
        st.markdown("#### Importancia de Variables (Coeficientes β)")
        fig, ax = plt.subplots(figsize=(8, 4))
        colors = ["#4caf50" if c > 0 else "#f44336" for c in coefs]
        idx = np.argsort(np.abs(coefs))[::-1]
        bars = ax.barh([feats[i] for i in idx],
                       [coefs[i] for i in idx],
                       color=[colors[i] for i in idx],
                       edgecolor="white", alpha=0.85)
        ax.axvline(0, color="black", lw=1)
        for bar, val in zip(bars, [coefs[i] for i in idx]):
            ax.text(val + (0.01 if val >= 0 else -0.01),
                    bar.get_y() + bar.get_height() / 2,
                    f"{val:+.3f}", va="center",
                    ha="left" if val >= 0 else "right", fontsize=9)
        leg = [mpatches.Patch(color="#4caf50", label="Aumenta P(Aprobar)"),
               mpatches.Patch(color="#f44336", label="Reduce P(Aprobar)")]
        ax.legend(handles=leg)
        ax.set_title("Coeficientes del modelo — mayor |β| = mayor influencia",
                     fontweight="bold")
        ax.grid(axis="x", alpha=0.3)
        st.pyplot(fig, use_container_width=True)
        plt.close()

        st.markdown("---")
        col_sig, col_nosig = st.columns(2)

        sig_df   = coef_df_i[coef_df_i["Significancia"].str.contains(r"\*")].iloc[1:]
        nosig_df = coef_df_i[~coef_df_i["Significancia"].str.contains(r"\*")].iloc[1:]

        with col_sig:
            st.markdown("#### ✅ Variables Significativas")
            for _, row in sig_df.iterrows():
                efecto = "⬆️ AUMENTA" if row["Coeficiente (β)"] > 0 else "⬇️ REDUCE"
                st.markdown(f"""
                <div class="insight-box">
                <b>{row['Variable']}</b><br>
                β = {row['Coeficiente (β)']:+.4f} &nbsp;|&nbsp;
                OR = {row['Odds Ratio']:.4f} &nbsp;|&nbsp;
                p = {row['p-valor']:.4f} {row['Significancia']}<br>
                {efecto} la probabilidad de aprobar
                </div>""", unsafe_allow_html=True)

        with col_nosig:
            st.markdown("#### ❌ Variables No Significativas")
            if nosig_df.empty:
                st.success("¡Todas las variables son significativas!")
            else:
                for _, row in nosig_df.iterrows():
                    st.markdown(f"""
                    <div class="warning-box">
                    <b>{row['Variable']}</b><br>
                    β = {row['Coeficiente (β)']:+.4f} &nbsp;|&nbsp;
                    p = {row['p-valor']:.4f} — {row['Significancia']}<br>
                    No hay evidencia suficiente de efecto
                    </div>""", unsafe_allow_html=True)

        st.markdown("---")
        st.markdown("#### 🤔 ¿Eliminar variables no significativas?")
        st.markdown("""
        | Criterio | Recomendación |
        |---|---|
        | Modelo más simple y parsimónico | ✅ Eliminar variables NS |
        | Variable relevante teóricamente | ❌ Conservar aunque NS |
        | Clases desbalanceadas | 🔄 Comparar con validación cruzada |
        | Multicolinealidad alta | ⚠️ Evaluar con VIF antes de decidir |
        """)

        st.markdown("---")
        st.markdown("#### 📌 Interpretación de Odds Ratio")
        st.markdown("""
        El **Odds Ratio (OR = exp(β))** indica cuánto cambian las probabilidades por cada
        unidad de aumento en la variable:
        - **OR > 1**: La variable **aumenta** las probabilidades de aprobar
        - **OR < 1**: La variable **reduce** las probabilidades de aprobar
        - **OR = 1**: La variable no tiene efecto
        """)
        or_df = coef_df_i.iloc[1:][["Variable", "Coeficiente (β)", "Odds Ratio", "p-valor", "Significancia"]].copy()
        or_df["Efecto"] = or_df["Odds Ratio"].apply(
            lambda x: "⬆️ Aumenta" if x > 1 else "⬇️ Reduce"
        )
        st.dataframe(or_df.style.format({
            "Coeficiente (β)": "{:+.4f}",
            "Odds Ratio": "{:.4f}",
            "p-valor": "{:.4f}"
        }), use_container_width=True)

# ══════════════════════════════════════════════
# TAB 5 — PREDICCIÓN INDIVIDUAL
# ══════════════════════════════════════════════
with tab5:
    st.markdown('<p class="section-title">🔮 Predicción Individual</p>', unsafe_allow_html=True)

    if "model" not in st.session_state:
        st.warning("⚠️ Entrena el modelo primero en la pestaña **Modelo**.")
    else:
        model_p  = st.session_state["model"]
        scaler_p = st.session_state["scaler"]
        feats_p  = st.session_state["feature_cols"]
        umb_p    = st.session_state["umbral"]

        st.markdown("Ingresa los valores de un estudiante para predecir si aprobará:")
        col_inputs = st.columns(3)
        valores = {}
        for i, feat in enumerate(feats_p):
            mn = float(df[feat].min())
            mx = float(df[feat].max())
            md = float(df[feat].mean())
            valores[feat] = col_inputs[i % 3].slider(
                feat, min_value=mn, max_value=mx, value=md, step=0.1
            )

        if st.button("🔮 Predecir", type="primary"):
            input_arr = np.array([[valores[f] for f in feats_p]])
            input_sc  = scaler_p.transform(input_arr)
            prob_pred = model_p.predict_proba(input_sc)[0][1]
            pred_clase = int(prob_pred >= umb_p)

            st.markdown("---")
            col_r1, col_r2 = st.columns(2)
            with col_r1:
                color_res = "#c8e6c9" if pred_clase == 1 else "#ffcdd2"
                emoji_res = "✅ APROBADO" if pred_clase == 1 else "❌ REPROBADO"
                st.markdown(f"""
                <div style="background:{color_res}; padding:20px; border-radius:12px; text-align:center;">
                    <h2 style="margin:0">{emoji_res}</h2>
                    <p style="font-size:1.3em; margin:8px 0">
                        Probabilidad de aprobar: <b>{prob_pred*100:.1f}%</b>
                    </p>
                    <p style="color:gray; margin:0">Umbral de decisión: {umb_p}</p>
                </div>""", unsafe_allow_html=True)

            with col_r2:
                fig, ax = plt.subplots(figsize=(4, 3))
                colores_gauge = ["#ef5350", "#42a5f5"]
                ax.barh(["Reprobado", "Aprobado"],
                        [1 - prob_pred, prob_pred],
                        color=colores_gauge, edgecolor="white", alpha=0.85)
                ax.axvline(umb_p, color="black", linestyle="--",
                           lw=1.5, label=f"Umbral={umb_p}")
                ax.set_xlim(0, 1)
                ax.set_xlabel("Probabilidad")
                ax.set_title("Distribución de probabilidad")
                ax.legend(fontsize=8)
                for i, v in enumerate([1 - prob_pred, prob_pred]):
                    ax.text(v + 0.01, i, f"{v*100:.1f}%", va="center", fontsize=10)
                st.pyplot(fig, use_container_width=True)
                plt.close()

        st.markdown("---")
        st.markdown("#### 📦 Predicción por lote (CSV)")
        lote_file = st.file_uploader("Sube un CSV con múltiples estudiantes", type=["csv"], key="lote")
        if lote_file:
            df_lote = pd.read_csv(lote_file)
            if all(f in df_lote.columns for f in feats_p):
                X_lote    = scaler_p.transform(df_lote[feats_p])
                probs_lote = model_p.predict_proba(X_lote)[:, 1]
                preds_lote = (probs_lote >= umb_p).astype(int)
                df_lote["Probabilidad"] = probs_lote.round(4)
                df_lote["Prediccion"]   = preds_lote
                df_lote["Resultado"]    = df_lote["Prediccion"].map({1: "Aprobado", 0: "Reprobado"})
                st.dataframe(df_lote, use_container_width=True)
                csv_out = df_lote.to_csv(index=False).encode("utf-8")
                st.download_button("⬇️ Descargar predicciones CSV",
                                   csv_out, "predicciones.csv", "text/csv")
            else:
                st.error(f"El CSV debe tener las columnas: {feats_p}")
