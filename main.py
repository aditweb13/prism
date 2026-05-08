import time
import pandas as pd
from src.simulator import VitalsSimulator
from src.features import compute_features
from src.model import DeteriorationModel
from src.narrative import AlertNarrator

class SilentCodeAgent:
    def __init__(self):
        self.simulator = VitalsSimulator(num_patients=10)
        self.model = DeteriorationModel()
        self.narrator = AlertNarrator()
        self.patient_history = {} # subject_id: DataFrame

        # Start a deterioration for patient P001 to demonstrate
        self.simulator.start_deterioration("P001")

    def run_tick(self):
        print(f"\n--- Tick: {pd.Timestamp.now()} ---")
        tick_data = self.simulator.get_tick_data()
        
        for record in tick_data:
            pid = record['subject_id']
            vitals = record['vitals']
            vitals['timestamp'] = record['timestamp']
            
            # 1. Update History
            if pid not in self.patient_history:
                self.patient_history[pid] = pd.DataFrame([vitals])
            else:
                self.patient_history[pid] = pd.concat([self.patient_history[pid], pd.DataFrame([vitals])]).tail(20) # Keep 100 mins
            
            # 2. Compute Features (if we have enough data)
            if len(self.patient_history[pid]) > 1:
                features = compute_features(self.patient_history[pid])
                
                # 3. Score Patient
                risk_score = self.model.predict(features)
                
                # 4. Check Threshold
                if risk_score > 0.65:
                    print(f"ALERT: Patient {pid} Risk Score: {risk_score:.2f}")
                    top_feats = self.model.get_top_shap_features(features)
                    alert_text = self.narrator.generate_alert(pid, risk_score, top_feats)
                    
                    print(f"WhatsApp Alert Dispatching to Bed {pid} Nurse...")
                    print(f"Message: {alert_text}")
                else:
                    print(f"Patient {pid}: {risk_score:.2f} (Stable)")

    def start(self, interval=5):
        try:
            while True:
                self.run_tick()
                time.sleep(interval)
        except KeyboardInterrupt:
            print("Shutting down SilentCode...")

if __name__ == "__main__":
    agent = SilentCodeAgent()
    # Speed up ticks for demo (1 second instead of 5 mins)
    agent.start(interval=2)
