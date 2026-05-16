import requests

payload = {
    "age": 55, "hba1c": 8.5, "glucose": 210, "bmi": 32,
    "gender": "Female", "on_diabetes_meds": 1, "model": "XGBoost"
}
r = requests.post(
    "http://localhost:5000/api/predict",
    json=payload,
    headers={"X-API-Key": "demo-key-change-in-production"}
)
data = r.json()
print("Status :", r.status_code)
print("Success:", data.get("success"))
print("Model  :", data.get("model_used"))
print("Recommended:", data.get("recommended_medications"))
print()
print("All predictions:")
for p in data.get("all_predictions", []):
    bar = "#" * int(p["probability_percent"] / 5)
    print("  " + p["name"].ljust(20) + str(round(p["probability_percent"],1)).rjust(6) + "%  " + bar)
print()
print("SHAP top features:")
for s in data.get("shap_features", [])[:6]:
    sign = "+" if s["value"] > 0 else ""
    print("  " + s["name"].ljust(22) + sign + str(round(s["value"],4)) + "  (" + s["rawValue"] + ")")
