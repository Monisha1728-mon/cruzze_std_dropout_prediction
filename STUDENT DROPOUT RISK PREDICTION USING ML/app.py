from flask import Flask, request, jsonify, render_template
import pickle, os, pandas as pd
app = Flask(__name__, template_folder='templates', static_folder='static')
BASE_DIR = os.path.dirname(__file__)
MODEL_PATH = os.path.join(BASE_DIR, 'model', 'dropout_model.pkl')
with open(MODEL_PATH, 'rb') as f:
    model_obj = pickle.load(f)
scaler = model_obj.get('scaler')
model = model_obj.get('model')
def risk_label(p):
    if p >= 0.66: return 'High'
    if p >= 0.33: return 'Medium'
    return 'Low'
@app.route('/')
def index():
    return render_template('index.html')
@app.route('/predict_dropout', methods=['POST'])
def predict_dropout():
    data = request.get_json(force=True)
    try:
        df = pd.DataFrame([{
            'attendance_pct': float(data.get('attendance_pct')),
            'cgpa': float(data.get('cgpa')),
            'num_backlogs': int(data.get('num_backlogs')),
            'extracurricular': int(data.get('extracurricular')),
            'scholarship': int(data.get('scholarship'))
        }])
    except Exception as e:
        return jsonify({'error': 'Invalid input', 'details': str(e)}), 400
    X_input = df[['attendance_pct','cgpa','num_backlogs','extracurricular','scholarship']]
    try:
        if hasattr(model, 'predict_proba'):
            prob = float(model.predict_proba(X_input)[:,1][0])
        else:
            prob = float(model.predict(X_input)[0])
        label = risk_label(prob)
        return jsonify({'dropout_probability': round(prob,4), 'dropout_risk': label})
    except Exception as e:
        return jsonify({'error': 'prediction failed', 'details': str(e)}), 500
if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=False, use_reloader=False)
