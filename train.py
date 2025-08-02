from utils import load_data, train_model, evaluate_model
import joblib

X_train, X_test, y_train, y_test = load_data()
model = train_model(X_train, y_train)
r2, loss = evaluate_model(model, X_test, y_test)

print(f"R2 Score: {r2:.4f}")
print(f"MSE Loss: {loss:.4f}")

joblib.dump(model, "model.joblib")
