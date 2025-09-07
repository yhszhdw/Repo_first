import joblib, pandas as pd, streamlit as st

pack = joblib.load("models/iris_lr.joblib")
model = pack["model"]
feat = pack["feature_names"]
targets = pack["target_names"]

st.title("Iris Classifier (LogReg)")
vals = {}
for f in feat:
    vals[f] = st.slider(f, 0.0, 10.0, 5.0, 0.1)

X = pd.DataFrame([vals], columns=feat)
pred = int(model.predict(X)[0])
proba = model.predict_proba(X)[0]
st.write("Prediction:", targets[pred])
st.write("Probabilities:", {targets[i]: float(proba[i]) for i in range(len(targets))})

