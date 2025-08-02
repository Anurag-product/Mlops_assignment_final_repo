import joblib
import numpy as np

model = joblib.load("model.joblib")

coef = model.coef_
intercept = model.intercept_

params = {"coef": coef, "intercept": intercept}
joblib.dump(params, "unquant_params.joblib")

coef_q = np.clip((coef * 100).astype(np.uint8), 0, 255)
intercept_q = np.clip(int(intercept * 100), 0, 255)

quant_params = {"coef": coef_q, "intercept": intercept_q}
joblib.dump(quant_params, "quant_params.joblib")

# Inference with de-quantized weights
coef_deq = coef_q.astype(np.float32) / 100
intercept_deq = intercept_q / 100

def predict(X):
    return np.dot(X, coef_deq) + intercept_deq
