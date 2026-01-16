# ==================================================
# AI-Based Network Intrusion Detection System
# FRONTEND VERSION (STREAMLIT)
# NO DATASET REQUIRED
# ==================================================

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix

st.set_page_config(page_title="AI-Based NIDS", layout="wide")

st.title("🔐 AI-Based Network Intrusion Detection System")
st.write("Machine Learning based Intrusion Detection with Live Frontend")

# -----------------------------
# DATA SIMULATION
# -----------------------------
def generate_data(n=2000):
    np.random.seed(42)
    df = pd.DataFrame({
        "packet_size": np.random.randint(40, 1500, n),
        "duration": np.random.rand(n) * 10,
        "protocol": np.random.randint(0, 3, n),
        "src_bytes": np.random.randint(0, 50000, n),
        "dst_bytes": np.random.randint(0, 50000, n),
        "failed_logins": np.random.randint(0, 6, n)
    })

    df["label"] = (
        (df["failed_logins"] > 3) |
        (df["src_bytes"] > 40000) |
        (df["packet_size"] > 1300)
    ).astype(int)

    return df

# -----------------------------
# SIDEBAR
# -----------------------------
st.sidebar.header("⚙️ Controls")

if st.sidebar.button("Generate Network Traffic"):
    st.session_state.data = generate_data()
    st.success("Network traffic generated")

# -----------------------------
# DATA DISPLAY
# -----------------------------
if "data" in st.session_state:
    df = st.session_state.data
    st.subheader("📊 Network Traffic Data")
    st.dataframe(df.head())

    # -----------------------------
    # TRAIN MODEL
    # -----------------------------
    if st.sidebar.button("Train AI Model"):
        X = df.drop("label", axis=1)
        y = df["label"]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.25, random_state=42
        )

        model = RandomForestClassifier(n_estimators=120, max_depth=10)
        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)

        st.session_state.model = model
        st.session_state.accuracy = accuracy_score(y_test, y_pred)
        st.session_state.cm = confusion_matrix(y_test, y_pred)

        st.success("Model trained successfully")

# -----------------------------
# MODEL PERFORMANCE
# -----------------------------
if "model" in st.session_state:
    st.subheader("📈 Model Performance")

    st.metric("Accuracy", f"{st.session_state.accuracy*100:.2f}%")

    fig, ax = plt.subplots()
    sns.heatmap(st.session_state.cm, annot=True, fmt="d", cmap="Blues", ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    st.pyplot(fig)

# -----------------------------
# LIVE DETECTION
# -----------------------------
st.subheader("🚦 Live Intrusion Detection")

if "model" in st.session_state:
    c1, c2, c3 = st.columns(3)

    with c1:
        packet_size = st.slider("Packet Size", 40, 1500, 500)
        duration = st.slider("Duration", 0.0, 10.0, 2.0)

    with c2:
        protocol = st.selectbox("Protocol", [0, 1, 2])
        src_bytes = st.slider("Source Bytes", 0, 50000, 10000)

    with c3:
        dst_bytes = st.slider("Destination Bytes", 0, 50000, 8000)
        failed_logins = st.slider("Failed Logins", 0, 6, 1)

    if st.button("Detect Intrusion"):
        input_data = np.array([
            packet_size, duration, protocol,
            src_bytes, dst_bytes, failed_logins
        ]).reshape(1, -1)

        result = st.session_state.model.predict(input_data)

        if result[0] == 1:
            st.error("🚨 INTRUSION DETECTED")
        else:
            st.success("✅ NORMAL TRAFFIC")

else:
    st.info("Generate data and train model to activate detection")

st.markdown("---")
st.markdown("### AI-Based Network Intrusion Detection System")

