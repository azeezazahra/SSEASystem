from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import pandas as pd
import joblib
import uvicorn

app = FastAPI(title="SSEA API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], 
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Pastikan nama model sesuai dengan yang kamu buat terakhir kali
model = joblib.load('SSEA_Model.pkl')

class SensorData(BaseModel):
    Depth_MD_ft: float
    BHT_Temp_F: float
    Mud_pH: float
    Sensor_H2S_ppm: float

@app.post("/predict_dose")
def predict_zno_dose(data: SensorData):
    input_df = pd.DataFrame([{
        'Depth_MD_ft': data.Depth_MD_ft,
        'BHT_Temp_F': data.BHT_Temp_F,
        'Mud_pH': data.Mud_pH,
        'Sensor_H2S_ppm': data.Sensor_H2S_ppm
    }])
    
    prediksi_dosis = model.predict(input_df)[0]
    
    # 1. LOGIKA OPERATIONAL H2S SAFETY (Tabel 3.1)
    status_bahaya = "OPERATIONAL: SAFE"
    if data.Sensor_H2S_ppm > 1000 or data.Mud_pH < 9.0:
        status_bahaya = "OPERATIONAL: CRITICAL"
    elif data.Sensor_H2S_ppm >= 100 or data.Mud_pH < 10.5:
        status_bahaya = "OPERATIONAL: WARNING"

    # 2. LOGIKA MUD RHEOLOGY & CHEMISTRY (Tabel 3.2 - 4 Level M-I SWACO)
    rheology_status = "STABLE: MINIMUM BOUNDARY"
    if data.Mud_pH > 11.5:
        rheology_status = "DANGER: FLOCCULATION RISK"
    elif 11.0 <= data.Mud_pH <= 11.5:
        rheology_status = "OPTIMAL: TREATMENT TARGET"
    elif 10.5 <= data.Mud_pH < 11.0:
        rheology_status = "STABLE: MINIMUM BOUNDARY"
    else: # Jika pH di bawah 10.5
        rheology_status = "CRITICAL: GAS RELEASE"
        
    return {
        "status": status_bahaya,
        "rheology": rheology_status,
        "h2s_detected_ppm": data.Sensor_H2S_ppm,
        "ph_level": data.Mud_pH,
        "recommended_zno_dose_ppb": round(prediksi_dosis, 2)
    }

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)