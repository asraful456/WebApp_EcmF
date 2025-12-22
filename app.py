import sys
import os
import random
import json
import torch
from flask import Flask, render_template, request, jsonify, redirect, url_for
from flask_sqlalchemy import SQLAlchemy
from flask_login import LoginManager, UserMixin, login_user, logout_user, login_required, current_user

# FIX: Tell Python to look in the current folder
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from model import NeuralNet
from nltk_utils import bag_of_words, tokenize

app = Flask(__name__)
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///database.db'
app.config['SECRET_KEY'] = 'university_project_key'
db = SQLAlchemy(app)
login_manager = LoginManager(app)
login_manager.login_view = 'login'

# --- DB MODELS ---
class User(UserMixin, db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    password = db.Column(db.String(80), nullable=False)
    role = db.Column(db.String(20), nullable=False) # admin, seller, buyer

class Product(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(100), nullable=False)
    price = db.Column(db.Float, nullable=False)
    seller_id = db.Column(db.Integer, db.ForeignKey('user.id'))

class Cart(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'))
    product_id = db.Column(db.Integer, db.ForeignKey('product.id'))

@login_manager.user_loader
def load_user(user_id): return User.query.get(int(user_id))

# --- BOT INIT ---
data = torch.load("data.pth")
bot = NeuralNet(data["input_size"], data["hidden_size"], data["output_size"])
bot.load_state_dict(data["model_state"])
bot.eval()
with open('intents.json', 'r') as f: intents = json.load(f)

# --- ROUTES ---
@app.route('/')
def home(): return render_template('home.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        u = User.query.filter_by(username=request.form['username']).first()
        if u and u.password == request.form['password']:
            login_user(u)
            return redirect(url_for('dashboard'))
    return render_template('login.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        u = User(username=request.form['username'], password=request.form['password'], role=request.form['role'])
        db.session.add(u); db.session.commit()
        return redirect(url_for('login'))
    return render_template('register.html')

@app.route('/dashboard')
@login_required
def dashboard():
    if current_user.role == 'admin': return render_template('admin.html', users=User.query.all())
    if current_user.role == 'seller': return render_template('seller.html', prods=Product.query.filter_by(seller_id=current_user.id).all())
    return render_template('buyer.html')

@app.route('/products')
def products(): return render_template('products.html', prods=Product.query.all())

@app.route('/predict', methods=['POST'])
def predict():
    msg = request.get_json().get("message")
    X = torch.from_numpy(bag_of_words(tokenize(msg), data['all_words']).reshape(1, -1))
    output = bot(X)
    _, pred = torch.max(output, dim=1)
    tag = data['tags'][pred.item()]
    for i in intents['intents']:
        if tag == i["tag"]: return jsonify({"answer": random.choice(i['responses'])})
    return jsonify({"answer": "I don't understand."})

@app.route('/logout')
def logout(): logout_user(); return redirect(url_for('home'))

with app.app_context(): db.create_all()
if __name__ == "__main__": app.run(debug=True, host='0.0.0.0', port=5000)