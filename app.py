from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

# Load Model
model = pickle.load(open('model/model.pkl', 'rb'))

# Load Encoder
encoder = pickle.load(open('model/encoder.pkl', 'rb'))

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():

    features = [float(x) for x in request.form.values()]

    final_features = [np.array(features)]

    prediction = model.predict(final_features)

    output = encoder.inverse_transform(prediction)

    return render_template(
        'index.html',
        prediction_text='Predicted Crime Category: {}'.format(output[0])
    )

if __name__ == "__main__":
    app.run(debug=True)