# ✅ iris_lime_app.py

import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.model_selection import train_test_split
from lime.lime_tabular import LimeTabularExplainer

# ================================
# STEP 1: Load Data and Train Model
# ================================
iris = load_iris()
X, y = iris.data, iris.target
feature_names = iris.feature_names
target_names = iris.target_names

# Train/Test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=1
)

# Train Decision Tree
model = DecisionTreeClassifier(random_state=1)
model.fit(X_train, y_train)

# Accuracy
accuracy = model.score(X_test, y_test)

# LIME Explainer
explainer = LimeTabularExplainer(
    training_data=X_train,
    feature_names=feature_names,
    class_names=target_names,
    discretize_continuous=True
)

# ================================
# STEP 2: Streamlit Frontend
# ================================
st.set_page_config(page_title="🌸 Iris LIME Explanation", layout="wide")

# Inject Custom CSS + HTML
st.markdown("""
    <style>
        body {
            background-color: #f9f9f9;
            font-family: 'Arial', sans-serif;
        }
        .title {
            text-align: center;
            font-size: 40px;
            color: #ff4081;
            font-weight: bold;
        }
        .subtitle {
            text-align: center;
            font-size: 18px;
            color: #555;
            margin-bottom: 20px;
        }
        .metric-box {
            background: #fff3e0;
            padding: 15px;
            border-radius: 12px;
            text-align: center;
            font-size: 22px;
            color: #e65100;
            box-shadow: 0px 3px 8px rgba(0,0,0,0.1);
        }
    </style>
    <div class="title">🌸 Iris Classification with LIME 🌸</div>
    <div class="subtitle">Interactive ML Model Explanation using Decision Tree & LIME</div>
""", unsafe_allow_html=True)

# Show accuracy in styled box
st.markdown(f"""
    <div class="metric-box">
        ✅ Model Test Accuracy: <b>{accuracy*100:.2f}%</b>
    </div>
""", unsafe_allow_html=True)

# Sidebar: Choose test sample
st.sidebar.header("🔎 Select Test Sample")
sample_index = st.sidebar.slider("Pick a sample index", 0, len(X_test)-1, 0)

# Pick instance
instance = X_test[sample_index]
true_class = target_names[y_test[sample_index]]
pred_class = target_names[model.predict([instance])[0]]

# Show features
st.subheader("📊 Selected Sample Features")
st.json({f: round(v, 2) for f, v in zip(feature_names, instance)})

# Show prediction
st.subheader("🔮 Prediction Result")
st.write(f"**True Class:** {true_class}")
st.write(f"**Predicted Class:** {pred_class}")

# Generate LIME explanation
exp = explainer.explain_instance(
    data_row=instance,
    predict_fn=model.predict_proba,
    num_features=len(feature_names)
)

# Extract influential feature
feature_weights = exp.as_list()
most_influential_feature, highest_weight = max(
    feature_weights, key=lambda x: abs(x[1])
)

st.subheader("⭐ Most Influential Feature")
st.write(f"{most_influential_feature} (weight: {highest_weight:.3f})")

# Plot LIME explanation
st.subheader("📈 LIME Explanation Plot")
fig = exp.as_pyplot_figure()
st.pyplot(fig)

# Decision Tree visualization (expandable)
with st.expander("🌳 Show Decision Tree"):
    fig2, ax = plt.subplots(figsize=(12, 8))
    plot_tree(model, feature_names=feature_names,
              class_names=target_names,
              filled=True, rounded=True, fontsize=10, ax=ax)
    st.pyplot(fig2)
