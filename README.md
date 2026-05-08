# 🩺 SilentCode: Proactive Clinical AI Monitoring

**SilentCode** is a production-grade AI deterioration monitoring system designed for hospital wards. It bridges the gap between bedside vitals and proactive nursing interventions by utilizing advanced machine learning to predict patient deterioration hours before a critical event occurs.

---

## 📺 Project Presentation & Demo

- **Project Presentation**: [Google Slides Link](https://docs.google.com/presentation/d/1dfZ80yYiMng3y2kPVMLiTXZHaeObIXgO/edit?slide=id.g3e7b55a5b64_1_11#slide=id.g3e7b55a5b64_1_11)
- **Video Demonstration**: [Drive Video Link](https://drive.google.com/file/d/1zskdaOfh1loYyPWpU_-y4HMxsK0fKdGl/view)


## 🚀 Key Features

- **Real-Time Command Center**: A high-fidelity, military-grade dark mode dashboard for monitoring entire wards.
- **Predictive Deterioration Engine**: Powered by **LightGBM**, the system analyzes 47 clinical features and trajectories every 5 minutes.
- **AI Clinical Narrator**: Integrated with **Claude 3 API** to transform raw vital signs into 3-sentence clinical explanations.
- **Explainable AI (XAI)**: SHAP-based feature importance visualization for every risk prediction.
- **FHIR Integration**: Full HL7 FHIR compatibility for seamless integration with modern Electronic Health Records (EHR).
- **Tactical Alerts**: Automated alert dispatch via WhatsApp and integrated dashboard notifications.

---

## 🛠️ Technology Stack

### Frontend
- **Framework**: React + Vite
- **Styling**: Tailwind CSS + Framer Motion (Animations)
- **Charts**: React-Chartjs-2
- **Icons**: Lucide-React

### Backend
- **Server**: FastAPI + Uvicorn (Python 3.10+)
- **Simulation**: Real-time bedside monitor simulator.
- **Data Handling**: Pandas + Numpy

### AI/ML Layer
- **Risk Model**: LightGBM (Gradient Boosting Machine)
- **Clinical Narrative**: Anthropic Claude 3 API
- **Interpretability**: SHAP (SHapley Additive exPlanations)

---

## 📂 Project Structure

```text
├── src/                  # Core clinical logic
│   ├── simulator.py      # Bedside monitor simulator
│   ├── features.py       # Extraction of 47 clinical features
│   ├── model.py          # LightGBM risk model
│   └── narrative.py      # Claude API integration
├── frontend/             # React + Tailwind Dashboard
│   └── src/App.jsx       # High-fidelity dashboard UI
├── api.py                # FastAPI server (Bridge)
├── main.py               # Original simulation agent
└── project.md            # Comprehensive project documentation
```

---

## 🚦 Getting Started

### Prerequisites
- Python 3.10+
- Node.js & npm

### 1. Backend Setup
```bash
# Install dependencies
pip install -r requirements.txt

# Start the API server
python api.py
```
*The API will be available at http://localhost:8008*

### 2. Frontend Setup
```bash
cd frontend
npm install

# Start the development server
npm run dev
```
*The Dashboard will be available at http://localhost:5173*

---

## 📊 Dataset Disclosure
SilentCode is trained on a curated subset of the **MIMIC-IV** (Medical Information Mart for Intensive Care IV) dataset, utilizing over 668,000 vital sign recordings across 100 unique patients.

---

## 🛡️ AI Disclosure
This project utilizes **Claude 3 (Anthropic API)** for narrative generation and **LightGBM** for risk prediction. It was developed with the assistance of **Antigravity (Google DeepMind)**.

---

## 📄 License
This project is for educational and pilot deployment purposes. See [project.md](project.md) for full clinical and technical methodology.
