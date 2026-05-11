from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

# Load model dan label encoder yang kita buat di Colab tadi
model = joblib.load('model_udara.joblib')
le = joblib.load('label_encoder.joblib')

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if request.method == 'POST':
        # Mengambil input dari form HTML
        # Pastikan urutan fitur sama dengan saat training: [PM2.5, PM10, NO2, CO, SO2, O3]
        features = [
            float(request.form['pm25']),
            float(request.form['pm10']),
            float(request.form['no2']),
            float(request.form['co']),
            float(request.form['so2']),
            float(request.form['o3'])
        ]
        
        # Reshape data untuk prediksi
        final_features = [np.array(features)]
        prediction_encoded = model.predict(final_features)
        
        # Mengubah hasil angka kembali menjadi teks kategori
        prediction_text = le.inverse_transform(prediction_encoded)[0]
        
        return render_template('index.html', prediction=f'Status Kualitas Udara: {prediction_text}')

if __name__ == '__main__':
    app.run(debug=True, port=8080)