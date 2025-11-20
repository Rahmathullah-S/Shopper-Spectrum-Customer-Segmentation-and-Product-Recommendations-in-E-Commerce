import streamlit as st
import pickle
import pandas as pd

# Load models
with open('C:\DS-python\Shopper_Spectrum\kmeans_model.pkl', 'rb') as f:
    kmeans = pickle.load(f)

with open('C:\DS-python\Shopper_Spectrum\scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)

#Load product_similariy csv
product_similarity_df=pd.read_csv("C:\DS-python\Shopper_Spectrum\product_similarity_with_index.csv",index_col="Description")


st.set_page_config(page_title="Shopper Spectrum", page_icon="🛒", layout="wide")

st.title("🛒 Shopper Spectrum")


st.sidebar.title("📌 Shopper Spectrum Menu")
option = st.sidebar.radio("Select an option:",[ "Customer Segmentation","Product Recommendation"])


if option == "Customer Segmentation":
    st.header("👥 Customer Segmentation")
    recency = st.number_input("Recency (days since last purchase)", min_value=0)
    frequency = st.number_input("Frequency (number of purchases)", min_value=0)
    monetary = st.number_input("Monetary (total spend)", min_value=0.0)
    cluster_labels = {
                0: 'High-Value Customer',
                1: 'Regular Customer',
                2: 'Occasional Shopper',
                3: 'At-Risk Customer'
                  }
    if st.button("Predict Segment"):
            user_scaled = scaler.transform([[recency, frequency, monetary]])
            cluster_number = kmeans.predict(user_scaled)[0]
            # Map to label
            cluster_name = cluster_labels[cluster_number]

            st.write(f"This customer belongs to (Cluster= {cluster_number}): {cluster_name}")

elif option == "Product Recommendation":
    st.header("🎯 Product Recommendation")
    input_option=product_similarity_df.columns[1:]
    product_name = st.selectbox("Select a porduct",(input_option),)
    
    if st.button("Recommend"):
        if product_name not in product_similarity_df.columns:
            st.write("Product not found.")
        else:
            recommendations = (
            product_similarity_df[product_name]
            .sort_values(ascending=False)[1:6]
            .index
            .tolist()
            )
            
            st.write("Recommended Products:")
            for i in recommendations:
                st.write("⭐ ",i)


 