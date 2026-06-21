from flask import Flask, render_template, request
from flask_sqlalchemy import SQLAlchemy
import joblib
import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt

app = Flask(__name__)

# Database config
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///history.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

db = SQLAlchemy(app)

# Load model and accuracy
model = joblib.load("model.pkl")
accuracy = joblib.load("accuracy.pkl")


# Database model
class Prediction(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    area = db.Column(db.Integer)
    bedrooms = db.Column(db.Integer)
    bathrooms = db.Column(db.Integer)
    location = db.Column(db.Integer)
    predicted_price = db.Column(db.Float)


# Home page
@app.route('/')
def home():
    return render_template(
        "index.html",
        accuracy=round(accuracy * 100, 2)
    )


# Prediction route
@app.route('/predict', methods=['POST'])
def predict():
    area = int(request.form['area'])
    bedrooms = int(request.form['bedrooms'])
    bathrooms = int(request.form['bathrooms'])
    location = int(request.form['location'])

    prediction = model.predict([[area, bedrooms, bathrooms, location]])

    # Save to database
    record = Prediction(
        area=area,
        bedrooms=bedrooms,
        bathrooms=bathrooms,
        location=location,
        predicted_price=prediction[0]
    )

    db.session.add(record)
    db.session.commit()

    # Generate chart
    labels = ['Area', 'Bedrooms', 'Bathrooms', 'Location']
    values = [area, bedrooms, bathrooms, location]

    plt.figure(figsize=(8, 5))
    plt.bar(labels, values)
    plt.savefig("static/chart.png")
    plt.close()

    return render_template(
        "result.html",
        price=round(prediction[0], 2)
    )


# History page
@app.route('/history')
def history():
    records = Prediction.query.all()

    prices = [record.predicted_price for record in records]

    plt.figure(figsize=(8, 5))
    plt.plot(prices)
    plt.savefig("static/history_chart.png")
    plt.close()

    return render_template(
        "history.html",
        records=records
    )


if __name__ == "__main__":
    with app.app_context():
        db.create_all()

    app.run(debug=True)