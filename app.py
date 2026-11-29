import pickle
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
import phik

st.set_page_config(
    page_title="Car Price Prediction",
    layout="wide"
)

@st.cache_resource
def load_model(path: str = "car_price_model.pickle"):
    with open(path, "rb") as f:
        return pickle.load(f)

artifact = load_model()
pipeline = artifact["pipeline"]
features = artifact["features"]
medians = artifact["medians"]
eda_df = artifact["train_data"]
best_params = artifact.get("best_params", {})

st.title("Used car price prediction")
tab_pred, tab_eda, tab_weights = st.tabs([
    "Price prediction",
    "EDA",
    "Model weights"
])

with tab_pred:
    st.header("Price prediction")


    st.subheader("Input car information")
    col1, col2, col3 = st.columns(3)

    with col1:
        year = st.number_input("Year", min_value=1990, max_value=2026, value=2017, step=1)
        km_driven = st.number_input("KM driven", min_value=0, max_value=3000000, value=45000, step=1000)
    with col2:
        mileage = st.number_input("Mileage", min_value=0.0, max_value=50.0, value=19.5, step=0.1)
        engine = st.number_input("Engine", min_value=500, max_value=6000, value=1498, step=50)
    with col3:
        max_power = st.number_input("Max power", min_value=20.0, max_value=600.0, value=98.6, step=1.0)
        seats = st.number_input("Seats",  min_value=2, max_value=20, value=2, step=1)
    if st.button("Calculate price", type="primary"):
        input_df = pd.DataFrame([{
            "year": year,
            "km_driven": km_driven,
            "mileage": mileage,
            "engine": engine,
            "max_power": max_power,
            "seats": seats
        }])
        pred_price = pipeline.predict(input_df[features])[0]

        pred_price_clipped = max(0.0, pred_price)
        st.success(f"### Predicted car price: **{pred_price_clipped:,.0f}** у.е.")
        if pred_price < 0:
            st.warning("Prediction was < 0, clipped")

with tab_eda:
    st.header("EDA")
   
    c1, c2, c3 = st.columns(3)
    c1.metric("Count of objects", f"{len(eda_df):,}")
    c2.metric("Count of features", eda_df.shape[1])

    if "selling_price" in eda_df.columns:
        c3.metric("Median price", f"{eda_df['selling_price'].median():,.0f}")

    st.subheader("Numeric feature distribution")

    num_cols_eda = eda_df.select_dtypes(include="number").columns.tolist()

    selected_col = st.selectbox("Choose a feature", num_cols_eda, index=0)

    fig1, ax1 = plt.subplots(figsize=(9, 4))
    sns.histplot(eda_df[selected_col], kde=True, bins=40, ax=ax1)
    ax1.set_title(f"Distribution: {selected_col}")
    ax1.set_xlabel(selected_col)
    ax1.set_ylabel("Frequenct")
    st.pyplot(fig1, use_container_width=False)
    st.subheader("Distribution of 2 features")
    col_x, col_y = st.columns(2)

    with col_x:
        x_col = st.selectbox(
            "Feature X:",
            num_cols_eda,
            index=num_cols_eda.index("max_power")
        )
    with col_y:
        y_col = st.selectbox(
            "Feature Y:",
            num_cols_eda,
            index=num_cols_eda.index("max_power")
        )

    joint_grid = sns.jointplot(
        data=eda_df,
        x=x_col,
        y=y_col,
        kind="scatter",
        alpha=0.45,
        s=20,
        height=6
    )

    joint_grid.fig.suptitle(f"Distribution of: {x_col} и {y_col}")
    joint_grid.fig.subplots_adjust()

    st.pyplot(joint_grid.fig, use_container_width=False)
    plt.close(joint_grid.fig)

    st.subheader("3. Pearson matrix correlation")
    fig3, ax3 = plt.subplots(figsize=(9, 6))
    corr = eda_df[num_cols_eda].corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, ax=ax3)
    st.pyplot(fig3, use_container_width=False)

    st.subheader("4. Phik")
    fig4, ax4 = plt.subplots(figsize=(9, 6))
    ph = eda_df.drop(columns=['name']).phik_matrix()
    sns.heatmap(ph, cmap="Blues", annot=True)
    st.pyplot(fig4, use_container_width=False)


with tab_weights:
    st.header("Weights")
    if best_params:
        st.write(f"best alpha = {best_params.get('alpha', 0)}, best l1_ratio = {best_params.get('l1_ratio', 0)}")

    model_step = pipeline.named_steps["model"]
    coefs = model_step.coef_
    intercept = model_step.intercept_

    weights_df = pd.DataFrame({
        "Feature": features,
        "Weight": coefs,
        "Abs weight": np.abs(coefs)
    }).sort_values(by="Abs weight", ascending=False)

    st.subheader("Weight importance chart")
    fig_w, ax_w = plt.subplots(figsize=(8, 4.5))
    sns.barplot(
        data=weights_df,
        x="Weight",
        y="Feature",
        ax=ax_w
    )
    ax_w.axvline(0, color="black", linewidth=0.8)
    ax_w.set_title("Fetaure weights in ElasticNet")
    st.pyplot(fig_w)