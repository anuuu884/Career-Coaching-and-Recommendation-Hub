from flask import Flask, render_template, request
import pickle

app = Flask(__name__)
 
# Load model, vectorizer, encoder
model = pickle.load(open("career_model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))
label_encoder = pickle.load(open("label_encoder.pkl", "rb"))

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        # Here you can validate username/password if needed
        return render_template('profile.html')
    return render_template('login.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    return render_template('register.html')

@app.route('/profile')
def profile():
    return render_template('profile.html')

@app.route('/predict', methods=['POST'])
def predict():
    skills = request.form.get('skills', '')
    interests = request.form.get('interests', '')

    # Combine user input into a single text string
    combined_text = skills + " " + interests

    # Convert to vector and predict
    user_vector = vectorizer.transform([combined_text])
    predicted_label = model.predict(user_vector)[0]
    predicted_career = label_encoder.inverse_transform([predicted_label])[0]

    return render_template('profile.html', prediction=predicted_career)

if __name__ == '__main__':   # ✅ FIXED HERE (was _main_)
    app.run(debug=True)
