import streamlit as st
import pandas as pd
import numpy as np
import pickle
import sklearn

import sklearn
import sys


st.title('Laptop Price Predictor')

# import the model
pipe=pickle.load(open('pipe.pkl','rb'))
df=pickle.load(open("df.pkl","rb"))

# brand
company=st.selectbox("Brand",df["brand"].unique())

# type of model
model=st.selectbox("Model",df["TypeName"].unique())

# RAM
ram=st.selectbox("RAM",np.sort(df["ram(GB)"].unique()))

# SSD
ssd=st.selectbox("SSD",np.sort(df["ssd(GB)"].unique()))

# HDD
hdd=st.selectbox("HDD",np.sort(df["Hard Disk(GB)"].unique()))

# Operating System
os=st.selectbox("Operating System",df["Operating System"].unique())

# no_of_cores
cores=st.selectbox("No of Cores",np.sort(df["no_of_cores"].unique()))

# no_of_threads
threads=st.selectbox("No of Threads",np.sort(df["no_of_threads"].unique()))

# cpu_brand
cpu=st.selectbox("CPU Brand",df["cpu_brand"].unique())

# graphics_brand
graphic=st.selectbox("Graphics Brand",df["graphics_brand"].unique())
graphic = "Unknown" if pd.isna(graphic) else graphic

# screensize
screensize=st.number_input("ScreenSize (in Inches)")

# Resolution
resolution=st.selectbox("Screen Reslution",["1280x720","1366x768","1600x900","1920x1080","1920x1200","2560x1440","2560x1600","3840x2160","2304x1440"])


# st.write(graphic)
# st.write(type(graphic))
# st.write(pd.isna(graphic))


if st.button("Predict"):
    # query
    X_res=int(resolution.split("x")[0])
    Y_res =int(resolution.split("x")[1])
    ppi=((X_res**2)+(Y_res**2))**0.5/screensize
    if pd.isna(graphic):
        graphic = "Unknown"
    query = pd.DataFrame(
        [[
            company,
            int(ram),
            int(ssd),
            int(hdd),
            os,
            int(cores),
            int(threads),
            model,
            float(ppi),
            cpu,
            graphic
        ]],
        columns=[
            'brand',
            'ram(GB)',
            'ssd(GB)',
            'Hard Disk(GB)',
            'Operating System',
            'no_of_cores',
            'no_of_threads',
            'TypeName',
            'ppi',
            'cpu_brand',
            'graphics_brand'
        ]
    )
    st.write(query)
    prediction = np.exp(pipe.predict(query)[0])
    st.title(f"₹ {prediction:,.0f}")