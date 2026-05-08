import time
import pandas as pd
from src.fhir_client import FHIRClient
from src.features import compute_features
from src.model import DeteriorationModel
from src.narrative import AlertNarrator

class SilentCodePilotAgent:
    def __init__(self, fhir_base_url=None):
        self.fhir = FHIRClient(base_url=fhir_base_url) if fhir_base_url else FHIRClient()
        self.model = DeteriorationModel()
        self.narrator = AlertNarrator()
        self.patient_history = {} # subject_id: DataFrame
        
        # Target patients for the pilot ward
        self.ward_patients = ["example-patient-1", "example-patient-2"]

    def sync_from_fhir(self, patient_id):
        """Fetches latest data from HIS and updates local history."""
        observations = self.fhir.get_patient_vitals(patient_id)
        if not observations:
            return
            
        # Convert FHIR observations to the internal format
        # This is a simplified mapping for the pilot
        mapping = {
            "8867-4": "heart_rate",
            "9279-1": "respiratory_rate",
            "2708-6": "spo2",
            "8480-6": "systolic_bp",
            "8462-4": "diastolic_bp",
            "8310-5": "temp"
        }
        
        # Group by timestamp (simplified)
        data_points = {}
        for obs in observations:
            ts = obs["timestamp"]
            if ts not in data_points:
                data_points[ts] = {"timestamp": ts}
            
            internal_key = mapping.get(obs["code"])
            if internal_key:
                data_points[ts][internal_key] = obs["value"]

        new_df = pd.DataFrame(list(data_points.values()))
        if not new_df.empty:
            new_df["map"] = new_df.get("systolic_bp", 120) * (1/3) + new_df.get("diastolic_bp", 80) * (2/3)
            self.patient_history[patient_id] = new_df.sort_values("timestamp").tail(50)

    def run_pilot_loop(self):
        print(f"\n--- Pilot Sync Tick: {pd.Timestamp.now()} ---")
        
        for pid in self.ward_patients:
            # 1. Sync from HIS
            self.sync_from_fhir(pid)
            
            # 2. Process if enough data
            history = self.patient_history.get(pid)
            if history is not None and len(history) > 1:
                features = compute_features(history)
                risk_score = self.model.predict(features)
                
                print(f"Patient {pid}: Risk {risk_score:.2f}")
                
                # 3. Alert and Document
                if risk_score > 0.65:
                    top_feats = self.model.get_top_shap_features(features)
                    narrative = self.narrator.generate_alert(pid, risk_score, top_feats)
                    
                    print(f"Pushing alert to HIS and WhatsApp for {pid}...")
                    self.fhir.push_risk_score(pid, risk_score, narrative)
                    # WhatsApp dispatch would go here
                
    def start(self, interval=300): # 5 minutes
        while True:
            try:
                self.run_pilot_loop()
                time.sleep(interval)
            except KeyboardInterrupt:
                break

if __name__ == "__main__":
    pilot = SilentCodePilotAgent()
    print("SilentCode Pilot Agent started (Phase 2).")
    # In pilot mode, we run every 5 minutes
    pilot.run_pilot_loop() # Run once for demo
