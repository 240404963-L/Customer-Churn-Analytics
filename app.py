import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
plt.style.use("dark_background")

plt.rcParams.update({
    "figure.facecolor": "#0F172A",
    "axes.facecolor": "#0F172A",
    "axes.edgecolor": "#94A3B8",
    "axes.labelcolor": "#F8FAFC",
    "xtick.color": "#F8FAFC",
    "ytick.color": "#F8FAFC",
    "text.color": "#F8FAFC",
    "grid.color": "#334155",
    "font.size": 11
})
from sqlalchemy import create_engine, URL
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_curve,
    roc_auc_score
)

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Churn Analytics",
    page_icon="📊",
    layout="wide"
)
st.markdown("""
<style>
[data-testid="stMetric"] {
    background-color: #1E293B;
    border: 1px solid #334155;
    padding: 12px;
    border-radius: 15px;
}

[data-testid="stMetricValue"] {
    color: #38BDF8;
    font-size: 28px;
}
</style>
""", unsafe_allow_html=True)


st.title("📊 CHURN ANALYTICS")
st.subheader("Müşteri Kaybı Tahmin ve Karar Destek Sistemi")
st.caption("PostgreSQL & Makine Öğrenmesi | Lana Kasha")

# ==========================================
# 2. DATABASE CONNECTION
# ==========================================

st.sidebar.title("CHURN ANALYTICS")
st.sidebar.header("🔐 Veritabanı Bağlantısı")

password = st.sidebar.text_input(
    "PostgreSQL Şifresi",
    type="password"
)

if not password:
    st.info("Devam etmek için veritabanı şifrenizi giriniz.")
    st.stop()

url = URL.create(
    drivername="postgresql+psycopg2",
    username="postgres",
    password=password,
    host="localhost",
    port=5432,
    database="customer_churn_db"
)

engine = create_engine(url)

try:
    customers = pd.read_sql_query(
        "SELECT * FROM customers;", engine
    )

    all_predictions = pd.read_sql_query(
        """
        SELECT DISTINCT ON (customer_id, model_name) *
        FROM predictions
        ORDER BY customer_id, model_name, prediction_id DESC;
        """,
        engine
    )

    selected_model = st.sidebar.selectbox(
        "Model Seçimi",
        ["Logistic Regression", "Random Forest"]
    )

    predictions = all_predictions[
        all_predictions["model_name"] == selected_model
    ].copy()

except Exception:
    st.error("Veritabanı bağlantısı başarısız!")
    st.stop()

finally:
    engine.dispose()

st.sidebar.success("Veritabanı bağlantısı aktif")

if predictions.empty:
    st.warning("Tahmin sonuçları bulunamadı.")
    st.stop()

# ==========================================
# 3. MODEL PERFORMANCE METRICS
# ==========================================

y_true = predictions["actual_churn"]
y_pred = predictions["predicted_churn"]
y_prob = predictions["churn_probability"]

accuracy = accuracy_score(y_true, y_pred)
precision = precision_score(y_true, y_pred)
recall = recall_score(y_true, y_pred)
f1 = f1_score(y_true, y_pred)
auc = roc_auc_score(y_true, y_prob)

total_customers = len(customers)
churned_customers = int(
    (customers["churn"] == "Yes").sum()
)

remaining_customers = total_customers - churned_customers
churn_rate = churned_customers / total_customers

# ==========================================
# 4. NAVIGATION
# ==========================================

st.sidebar.divider()
st.sidebar.header("Menü")

page = st.sidebar.radio(
    "Sayfalar",
    [
        "🏠 Genel Bakış",
        "📈 Veri Analizi",
        "🧠 Model Performansı",
        "🔍 Risk Analizi"
    ]
)

st.sidebar.divider()
st.sidebar.caption(f"Model: {selected_model}")
st.sidebar.caption("Database: PostgreSQL 17")
st.sidebar.caption("Geliştirici: Lana Kasha")

# ==========================================
# 5. OVERVIEW PAGE
# ==========================================

if page == "🏠 Genel Bakış":

    st.header("Genel Bakış")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Toplam Müşteri", total_customers)
    c2.metric("Müşteri Kaybı Oranı", f"{churn_rate:.2%}")
    c3.metric("Model Doğruluğu", f"{accuracy:.2%}")
    c4.metric("Test Verisi", len(predictions))

    st.divider()

    left, right = st.columns(2)

    with left:
        st.subheader("Müşteri Dağılımı")

        fig, ax = plt.subplots(figsize=(6, 5))
        fig.patch.set_facecolor("#0F172A")
        ax.set_facecolor("#0F172A")

        ax.pie(
            [remaining_customers, churned_customers],
            labels=["Kalan", "Ayrılan"],
            colors=["#38BDF8", "#F59E0B"],
            autopct="%1.1f%%",
            startangle=90,
            textprops={"color": "white"},
            wedgeprops={"width": 0.4}
        )

        st.pyplot(fig)
        plt.close(fig)

    with right:
        st.subheader("Performans Özeti")

        st.write(f"Accuracy: {accuracy:.2%}")
        st.progress(float(accuracy))

        st.write(f"Precision: {precision:.2%}")
        st.progress(float(precision))

        st.write(f"Recall: {recall:.2%}")
        st.progress(float(recall))

        st.write(f"F1-Score: {f1:.2%}")
        st.progress(float(f1))

    st.divider()

    st.subheader("Projenin Amacı")

    st.write(
        "Bu sistem, telekomünikasyon müşterilerinin "
        "şirketten ayrılma olasılığını makine öğrenmesi "
        "yöntemleriyle analiz etmektedir. "
        "Veriler PostgreSQL veritabanından alınmakta "
        "ve tahmin sonuçları tekrar veritabanına "
        "kaydedilmektedir."
    )

# ==========================================
# 6. DATA ANALYSIS PAGE
# ==========================================

elif page == "📈 Veri Analizi":

    st.header("Keşifsel Veri Analizi")

    c1, c2, c3 = st.columns(3)

    c1.metric("Toplam Kayıt", total_customers)
    c2.metric("Ayrılan Müşteri", churned_customers)
    c3.metric("Kalan Müşteri", remaining_customers)

    st.divider()

    st.subheader("Sözleşme Türüne Göre Müşteri Kaybı")

    contract_data = pd.crosstab(
        customers["contract"],
        customers["churn"]
    )

    st.bar_chart(contract_data)
    contract_rate = (
        contract_data["Yes"] /
        contract_data.sum(axis=1) * 100
    ).round(2)

    st.subheader("Sözleşme Türüne Göre Kayıp Oranı (%)")

    st.bar_chart(contract_rate, color="#F59E0B")

    st.caption(
        "Her sözleşme türü için müşteri kaybı "
        "oranı ayrı ayrı hesaplanmıştır."
    )
    st.subheader("İnternet Hizmetine Göre Müşteri Kaybı")

    internet_data = pd.crosstab(
        customers["internet_service"],
        customers["churn"]
    )

    st.bar_chart(internet_data)
    internet_rate = (
        internet_data["Yes"] /
        internet_data.sum(axis=1) * 100
    ).round(2)

    st.subheader("İnternet Hizmetine Göre Kayıp Oranı (%)")

    st.bar_chart(internet_rate, color="#F59E0B")

    st.caption(
        "Müşteri kaybı oranı, internet hizmeti "
        "türüne göre ayrı ayrı hesaplanmıştır."
    )
    st.subheader("Aylık Ücret Dağılımı")

    fig, ax = plt.subplots(figsize=(10, 4))

    sns.histplot(
        data=customers,
        x="monthly_charges",
        hue="churn",
        multiple="stack",
        ax=ax
    )

    ax.set_xlabel("Aylık Ücret")
    ax.set_ylabel("Müşteri Sayısı")

    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Müşteri Veri Tablosu")

    st.dataframe(
        customers,
        hide_index=True,
        width="stretch"
    )

# ==========================================
# 7. MODEL PERFORMANCE PAGE
# ==========================================

elif page == "🧠 Model Performansı":

    st.header(f"{selected_model} Performansı")

    st.subheader("Model Karşılaştırması")

    comparison = []

    for name, group in all_predictions.groupby("model_name"):
        actual = group["actual_churn"]
        predicted = group["predicted_churn"]
        probability = group["churn_probability"]

        comparison.append({
            "Model": name,
            "Accuracy": accuracy_score(actual, predicted),
            "Precision": precision_score(actual, predicted),
            "Recall": recall_score(actual, predicted),
            "F1-Score": f1_score(actual, predicted),
            "ROC-AUC": roc_auc_score(actual, probability)
        })

    comparison_df = pd.DataFrame(comparison).set_index("Model")

    st.dataframe(
        comparison_df.style.format("{:.2%}"),
        width="stretch"
    )

    st.bar_chart(comparison_df.T, stack=False)

    st.divider()
    c1, c2, c3, c4, c5 = st.columns(5)

    c1.metric("Accuracy", f"{accuracy:.2%}")
    c2.metric("Precision", f"{precision:.2%}")
    c3.metric("Recall", f"{recall:.2%}")
    c4.metric("F1-Score", f"{f1:.2%}")
    c5.metric("ROC-AUC", f"{auc:.4f}")

    st.divider()

    left, right = st.columns(2)

    with left:

        st.subheader("Confusion Matrix")

        cm = confusion_matrix(
            y_true, y_pred, labels=[0, 1]
        )

        fig, ax = plt.subplots(figsize=(6, 5))

        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=["Kalan", "Ayrılan"],
            yticklabels=["Kalan", "Ayrılan"],
            ax=ax
        )

        ax.set_xlabel("Tahmin Edilen")
        ax.set_ylabel("Gerçek Değer")

        st.pyplot(fig)
        plt.close(fig)

    with right:

        st.subheader("ROC Curve")

        fpr, tpr, thresholds = roc_curve(
            y_true, y_prob
        )

        fig, ax = plt.subplots(figsize=(6, 5))

        ax.plot(
            fpr,
            tpr,
            color="#0284C7",
            linewidth=2,
            label=f"AUC = {auc:.4f}"
        )

        ax.plot(
            [0, 1],
            [0, 1],
            linestyle="--",
            color="gray"
        )

        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.legend(loc="lower right")

        st.pyplot(fig)
        plt.close(fig)

    st.subheader("Model Değerlendirmesi")

    st.write(
        f"Modelin test verisi üzerindeki doğruluk "
        f"oranı {accuracy:.2%} olarak hesaplanmıştır."
    )

    st.info(
        f"Recall değerinin {recall:.2%} olması, "
        "modelin ayrılan müşterilerin bir bölümünü "
        "tespit edemediğini göstermektedir."
    )

# ==========================================
# 8. RISK ANALYSIS PAGE
# ==========================================

elif page == "🔍 Risk Analizi":

    st.header("Müşteri Risk Analizi")

    st.caption(
        "Analiz, test verisine ait kayıtlı "
        "tahmin sonuçlarını kapsamaktadır."
    )

    search = st.text_input(
        "Müşteri ID ile ara",
        placeholder="Örn: 3988-RQIXO"
    )

    risk_threshold = st.slider(
        "Minimum kayıp olasılığı (%)",
        min_value=0,
        max_value=100,
        value=50
    )

    filtered = predictions[
        predictions["churn_probability"]
        >= risk_threshold / 100
    ].copy()

    if search.strip():

        filtered = filtered[
            filtered["customer_id"].str.contains(
                search.strip(),
                case=False,
                regex=False
            )
        ]

    filtered = filtered.sort_values(
        "churn_probability",
        ascending=False
    )

    st.metric("Filtrelenen Müşteri Sayısı", len(filtered))

    filtered["risk_level"] = filtered[
        "churn_probability"
    ].apply(
        lambda p: (
            "Yüksek" if p >= 0.70
            else "Orta" if p >= 0.50
            else "Düşük"
        )
    )

    display_data = filtered.copy()

    display_data["churn_probability"] *= 100

    st.dataframe(
        display_data[[
            "customer_id",
            "actual_churn",
            "predicted_churn",
            "churn_probability",
            "risk_level",
            "model_name"
        ]],
        column_config={
            "customer_id": "Müşteri ID",
            "actual_churn": "Gerçek Durum",
            "predicted_churn": "Tahmin",
            "churn_probability":
                st.column_config.ProgressColumn(
                    "Kayıp Olasılığı (%)",
                    min_value=0,
                    max_value=100,
                    format="%.2f%%"
                ),
            "risk_level": "Risk Seviyesi",
            "model_name": "Model"
        },
        hide_index=True,
        width="stretch"
    )

    st.caption("0 = Kalan | 1 = Ayrılan")

    csv = display_data.to_csv(
        index=False
    ).encode("utf-8-sig")

    st.download_button(
        label="📥 Tahmin Sonuçlarını İndir",
        data=csv,
        file_name="musteri_kaybi_tahminleri.csv",
        mime="text/csv"
    )

# ==========================================
# 9. FOOTER
# ==========================================

st.divider()

st.caption(
    "CHURN ANALYTICS | PostgreSQL + Python + "
    "Scikit-learn + Streamlit | Lana Kasha"
)