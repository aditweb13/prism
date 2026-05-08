from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import threading
import time
import pandas as pd
from src.simulator import VitalsSimulator
from src.features import compute_features
from src.model import DeteriorationModel
from src.narrative import AlertNarrator

app = FastAPI()

# Enable CORS for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
async def root():
    return {"status": "online", "service": "SilentCode API", "version": "1.0.0"}

class SilentCodeState:
    def __init__(self):
        self.simulator = VitalsSimulator(num_patients=10)
        self.model = DeteriorationModel()
        self.narrator = AlertNarrator()
        self.patient_history = {} # subject_id: DataFrame
        self.latest_results = {}
        self.alerts = []
        
        # Start a deterioration for patient P001 to demonstrate
        self.simulator.start_deterioration("P001")
        self.simulator.start_deterioration("P005")

    def run_simulation(self):
        while True:
            tick_data = self.simulator.get_tick_data()
            
            for record in tick_data:
                pid = record['subject_id']
                vitals = record['vitals']
                vitals['timestamp'] = record['timestamp']
                
                # 1. Update History
                if pid not in self.patient_history:
                    self.patient_history[pid] = pd.DataFrame([vitals])
                else:
                    self.patient_history[pid] = pd.concat([self.patient_history[pid], pd.DataFrame([vitals])]).tail(20)
                
                # 2. Compute Features
                risk_score = 0.1
                narrative = ""
                if len(self.patient_history[pid]) > 1:
                    features = compute_features(self.patient_history[pid])
                    risk_score = self.model.predict(features)
                    
                    if risk_score > 0.65:
                        top_feats = self.model.get_top_shap_features(features)
                        narrative = self.narrator.generate_alert(pid, risk_score, top_feats)
                        
                        alert = {
                            "id": f"{pid}-{time.time()}",
                            "patient_id": pid,
                            "timestamp": record['timestamp'],
                            "risk_score": risk_score,
                            "narrative": narrative
                        }
                        if not any(a['patient_id'] == pid for a in self.alerts[-5:]):
                            self.alerts.append(alert)
                
                self.latest_results[pid] = {
                    "subject_id": pid,
                    "vitals": vitals,
                    "risk_score": risk_score,
                    "narrative": narrative,
                    "trend": "rising" if risk_score > 0.4 else "stable"
                }
            
            time.sleep(2)

state = SilentCodeState()

@app.on_event("startup")
async def startup_event():
    thread = threading.Thread(target=state.run_simulation, daemon=True)
    thread.start()

@app.get("/patients")
async def get_patients():
    return list(state.latest_results.values())

@app.get("/alerts")
async def get_alerts():
    return state.alerts[-10:]

@app.post("/deteriorate/{patient_id}")
async def trigger_deterioration(patient_id: str):
    state.simulator.start_deterioration(patient_id)
    return {"status": "success", "message": f"Deterioration started for {patient_id}"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8008)
