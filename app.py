"""
ShopManager AI - Complete Business Management Solution
Fixed version with timezone issues resolved
"""

import os, uuid, json, re, base64, random
from datetime import datetime, timezone, timedelta
from functools import wraps
from io import BytesIO

from flask import (Flask, render_template, request, redirect, url_for,
                   flash, send_file, jsonify, session)
from flask_sqlalchemy import SQLAlchemy
from flask_login import (LoginManager, login_user, logout_user, login_required,
                         current_user, UserMixin)
from werkzeug.security import generate_password_hash, check_password_hash
import pandas as pd
from reportlab.lib.pagesizes import A6, landscape
from reportlab.pdfgen import canvas
from reportlab.lib.units import mm
import requests
from textblob import TextBlob
import plotly.graph_objects as go
import plotly.express as px
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
import numpy as np

# ---------- CONFIG ----------
BASE_DIR = os.path.abspath(os.path.dirname(__file__))
TEMPLATES_DIR = os.path.join(BASE_DIR, 'templates')
STATIC_DIR = os.path.join(BASE_DIR, 'static')
DB_PATH = os.path.join(BASE_DIR, 'ai_shopmanager.db')
SECRET_KEY = os.environ.get('SECRET_KEY', 'ai-shopmanager-secret-2024')

os.makedirs(TEMPLATES_DIR, exist_ok=True)
os.makedirs(STATIC_DIR, exist_ok=True)
os.makedirs(os.path.join(STATIC_DIR, 'css'), exist_ok=True)
os.makedirs(os.path.join(STATIC_DIR, 'js'), exist_ok=True)

app = Flask(__name__, template_folder=TEMPLATES_DIR, static_folder=STATIC_DIR)
app.config['SECRET_KEY'] = SECRET_KEY
app.config['SQLALCHEMY_DATABASE_URI'] = f"sqlite:///{DB_PATH}"
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

db = SQLAlchemy(app)
login = LoginManager(app)
login.login_view = 'mobile_login'

# ---------- AI CONFIGURATION ----------
class AIConfig:
    ENABLE_AI_FEATURES = True
    TRIAL_DAYS = 7
    SMS_API_KEY = os.environ.get('SMS_API_KEY', 'demo_key')
    OPENAI_API_KEY = os.environ.get('OPENAI_API_KEY', '')

# Make AIConfig available to templates
@app.context_processor
def inject_ai_config():
    return dict(AIConfig=AIConfig)

# ---------- MODELS ----------
class RoleEnum:
    ADMIN = "admin"
    CASHIER = "cashier"

class SubscriptionStatus:
    ACTIVE = "active"
    EXPIRED = "expired"
    CANCELLED = "cancelled"

class ShopCategory:
    KIRANA = "kirana"
    MEDICAL = "medical"
    CLOTHING = "clothing"
    ELECTRONICS = "electronics"
    GENERAL = "general"

class User(UserMixin, db.Model):
    __tablename__ = 'users'
    id = db.Column(db.Integer, primary_key=True)
    mobile = db.Column(db.String(10), unique=True, nullable=False)
    name = db.Column(db.String(100))
    email = db.Column(db.String(200))
    business_name = db.Column(db.String(200))
    shop_category = db.Column(db.String(50), default=ShopCategory.GENERAL)
    created_at = db.Column(db.DateTime, default=lambda: datetime.now(timezone.utc))
    trial_start = db.Column(db.DateTime)
    trial_end = db.Column(db.DateTime)
    is_verified = db.Column(db.Boolean, default=False)
    profile_picture = db.Column(db.Text)
    
    subscription = db.relationship('Subscription', uselist=False, backref='user')
    products = db.relationship('Product', backref='owner', lazy=True)
    sales = db.relationship('Sale', backref='owner', lazy=True)
    customers = db.relationship('Customer', backref='owner', lazy=True)

    def get_id(self):
        return str(self.id)

    def is_in_trial(self):
        if not self.trial_end:
            return False
        # Ensure both datetimes are timezone-aware for comparison
        now_utc = datetime.now(timezone.utc)
        # If trial_end is naive, make it aware
        if self.trial_end.tzinfo is None:
            trial_end_aware = self.trial_end.replace(tzinfo=timezone.utc)
        else:
            trial_end_aware = self.trial_end
        return now_utc <= trial_end_aware

    def trial_days_left(self):
        if not self.trial_end:
            return 0
        now_utc = datetime.now(timezone.utc)
        # If trial_end is naive, make it aware
        if self.trial_end.tzinfo is None:
            trial_end_aware = self.trial_end.replace(tzinfo=timezone.utc)
        else:
            trial_end_aware = self.trial_end
        delta = trial_end_aware - now_utc
        return max(delta.days, 0)

    def has_active_subscription(self):
        return self.subscription and self.subscription.is_active()

    def can_access_features(self):
        return self.is_in_trial() or self.has_active_subscription()

class Subscription(db.Model):
    __tablename__ = 'subscriptions'
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    plan = db.Column(db.String(50), nullable=False)
    price = db.Column(db.Float, nullable=False)
    start_date = db.Column(db.DateTime, default=lambda: datetime.now(timezone.utc))
    end_date = db.Column(db.DateTime, nullable=False)
    status = db.Column(db.String(20), default=SubscriptionStatus.ACTIVE)

    def is_active(self):
        if self.status != SubscriptionStatus.ACTIVE:
            return False
            
        now_utc = datetime.now(timezone.utc)
        # If end_date is naive, make it aware
        if self.end_date.tzinfo is None:
            end_date_aware = self.end_date.replace(tzinfo=timezone.utc)
        else:
            end_date_aware = self.end_date
        return now_utc <= end_date_aware

    def days_left(self):
        now_utc = datetime.now(timezone.utc)
        # If end_date is naive, make it aware
        if self.end_date.tzinfo is None:
            end_date_aware = self.end_date.replace(tzinfo=timezone.utc)
        else:
            end_date_aware = self.end_date
        delta = end_date_aware - now_utc
        return max(delta.days, 0)

class Product(db.Model):
    __tablename__ = 'products'
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    name = db.Column(db.String(200), nullable=False)
    price = db.Column(db.Float, nullable=False)
    cost_price = db.Column(db.Float)
    quantity = db.Column(db.Integer, default=0)
    min_stock = db.Column(db.Integer, default=10)
    category = db.Column(db.String(100))
    barcode = db.Column(db.String(100))
    
    # AI Fields
    demand_score = db.Column(db.Float, default=0.0)
    profit_margin = db.Column(db.Float)
    
    created_at = db.Column(db.DateTime, default=lambda: datetime.now(timezone.utc))
    updated_at = db.Column(db.DateTime, default=lambda: datetime.now(timezone.utc), onupdate=lambda: datetime.now(timezone.utc))

    def calculate_profit_margin(self):
        if self.cost_price and self.price:
            self.profit_margin = ((self.price - self.cost_price) / self.price) * 100
        return self.profit_margin

class Customer(db.Model):
    __tablename__ = 'customers'
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    name = db.Column(db.String(200), nullable=False)
    mobile = db.Column(db.String(15), unique=True)
    email = db.Column(db.String(120))
    address = db.Column(db.Text)
    
    # AI Fields
    loyalty_score = db.Column(db.Float, default=0.0)
    total_purchases = db.Column(db.Float, default=0.0)
    
    created_at = db.Column(db.DateTime, default=lambda: datetime.now(timezone.utc))
    sales = db.relationship('Sale', backref='customer', lazy=True)

    def update_loyalty_score(self):
        purchase_count = len(self.sales)
        if purchase_count > 10:
            self.loyalty_score = 90.0
        elif purchase_count > 5:
            self.loyalty_score = 70.0
        else:
            self.loyalty_score = 30.0

class Sale(db.Model):
    __tablename__ = 'sales'
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    customer_id = db.Column(db.Integer, db.ForeignKey('customers.id'))
    total_amount = db.Column(db.Float, nullable=False)
    paid_amount = db.Column(db.Float, default=0)
    sale_date = db.Column(db.DateTime, default=lambda: datetime.now(timezone.utc))
    payment_method = db.Column(db.String(50))
    
    items = db.relationship('SaleItem', backref='sale', cascade='all, delete-orphan')

    def due_amount(self):
        return self.total_amount - self.paid_amount

class SaleItem(db.Model):
    __tablename__ = 'sale_items'
    id = db.Column(db.Integer, primary_key=True)
    sale_id = db.Column(db.Integer, db.ForeignKey('sales.id'), nullable=False)
    product_id = db.Column(db.Integer, db.ForeignKey('products.id'))
    product_name = db.Column(db.String(200), nullable=False)
    quantity = db.Column(db.Integer, nullable=False)
    unit_price = db.Column(db.Float, nullable=False)
    total_price = db.Column(db.Float, nullable=False)

# ---------- AI SERVICES ----------
class AIService:
    def __init__(self):
        self.sales_predictor = SalesPredictor()
        self.chatbot = AIChatbot()
        self.recommender = SmartRecommender()

    def generate_business_insights(self, user_id):
        """Generate AI-powered business insights"""
        try:
            products = Product.query.filter_by(user_id=user_id).all()
            sales = Sale.query.filter_by(user_id=user_id).all()
            
            insights = {
                'low_stock_alerts': self._get_low_stock_alerts(products),
                'sales_trends': self._analyze_sales_trends(sales),
                'profit_analysis': self._analyze_profits(products, sales),
                'recommendations': self.recommender.generate_recommendations(products, sales)
            }
            
            return insights
        except Exception as e:
            return {'error': str(e)}

    def _get_low_stock_alerts(self, products):
        alerts = []
        for product in products:
            if product.quantity <= product.min_stock:
                alerts.append({
                    'product': product.name,
                    'current_stock': product.quantity,
                    'suggested_reorder': product.min_stock * 3
                })
        return alerts

    def _analyze_sales_trends(self, sales):
        if not sales:
            return {'trend': 'stable', 'growth': 0}
        
        now_utc = datetime.now(timezone.utc)
        recent_sales = [s for s in sales if s.sale_date.replace(tzinfo=timezone.utc) >= now_utc - timedelta(days=7)]
        previous_sales = [s for s in sales if now_utc - timedelta(days=14) <= s.sale_date.replace(tzinfo=timezone.utc) < now_utc - timedelta(days=7)]
        
        recent_total = sum(s.total_amount for s in recent_sales)
        previous_total = sum(s.total_amount for s in previous_sales) if previous_sales else recent_total
        
        growth = ((recent_total - previous_total) / previous_total * 100) if previous_total > 0 else 0
        
        return {
            'trend': 'growing' if growth > 5 else 'declining' if growth < -5 else 'stable',
            'growth_rate': round(growth, 2)
        }

    def _analyze_profits(self, products, sales):
        total_revenue = sum(sale.total_amount for sale in sales)
        total_cost = 0
        
        for sale in sales:
            for item in sale.items:
                product = next((p for p in products if p.id == item.product_id), None)
                if product and product.cost_price:
                    total_cost += product.cost_price * item.quantity
        
        profit = total_revenue - total_cost
        profit_margin = (profit / total_revenue * 100) if total_revenue > 0 else 0
        
        return {
            'total_profit': round(profit, 2),
            'profit_margin': round(profit_margin, 2),
            'total_revenue': round(total_revenue, 2)
        }

class SalesPredictor:
    def __init__(self):
        self.model = None
        self.scaler = StandardScaler()

    def train(self, sales_data):
        """Train sales prediction model"""
        if len(sales_data) < 10:
            return False
            
        try:
            # Simplified prediction logic
            self.model = RandomForestRegressor(n_estimators=50, random_state=42)
            return True
        except:
            return False

    def predict(self, days=7):
        """Predict future sales"""
        if not self.model:
            return None
            
        # Simplified prediction - in real scenario, use actual model
        base_prediction = 1000  # Base daily prediction
        predictions = []
        
        for i in range(1, days + 1):
            predictions.append({
                'date': (datetime.now(timezone.utc) + timedelta(days=i)).strftime('%Y-%m-%d'),
                'predicted_sales': base_prediction * (1 + random.uniform(-0.1, 0.2)),
                'confidence': random.uniform(0.7, 0.9)
            })
        
        return predictions

class AIChatbot:
    def generate_response(self, message, context):
        """Generate AI response for business queries"""
        message_lower = message.lower()
        
        business_context = f"""
        Business Type: {context.get('shop_category', 'General')}
        Total Products: {context.get('total_products', 0)}
        Recent Sales: {context.get('recent_sales', 0)}
        Low Stock Items: {context.get('low_stock', 0)}
        """
        
        if 'stock' in message_lower or 'inventory' in message_lower:
            return f"📦 You have {context.get('low_stock', 0)} low stock items. Consider reordering soon for better sales."
        
        elif 'sale' in message_lower or 'business' in message_lower:
            return f"💰 Your business is {context.get('sales_trend', 'stable')}. Recent sales show {context.get('growth_rate', 0)}% growth."
        
        elif 'customer' in message_lower:
            return "👥 Focus on customer retention. Loyal customers bring 40% more revenue!"
        
        elif 'profit' in message_lower:
            return f"📊 Your profit margin is {context.get('profit_margin', 0)}%. Consider optimizing product pricing."
        
        else:
            return "🤖 I can help with stock management, sales analysis, and business insights. Ask me about your business performance!"

class SmartRecommender:
    def generate_recommendations(self, products, sales):
        """Generate smart business recommendations"""
        recommendations = []
        
        # Low stock recommendation
        low_stock = [p for p in products if p.quantity <= p.min_stock]
        if low_stock:
            recommendations.append({
                'type': 'warning',
                'title': 'Low Stock Alert',
                'message': f'{len(low_stock)} products need immediate reordering',
                'action': 'Check inventory'
            })
        
        # High profit products
        profitable_products = [p for p in products if p.profit_margin and p.profit_margin > 30]
        if profitable_products:
            recommendations.append({
                'type': 'success',
                'title': 'High Profit Products',
                'message': f'Focus on selling {len(profitable_products)} high-margin products',
                'action': 'Optimize display'
            })
        
        # Sales performance
        now_utc = datetime.now(timezone.utc)
        recent_sales_count = len([s for s in sales if s.sale_date.replace(tzinfo=timezone.utc) >= now_utc - timedelta(days=7)])
        if recent_sales_count < 10:
            recommendations.append({
                'type': 'info',
                'title': 'Sales Boost',
                'message': 'Consider running promotions to increase sales',
                'action': 'Create offers'
            })
        
        return recommendations

# Initialize AI Service
ai_service = AIService()

# OTP Storage (In production, use Redis)
otp_storage = {}

# ---------- UTILITY FUNCTIONS ----------
def generate_otp():
    return str(random.randint(100000, 999999))

def validate_mobile(mobile):
    return len(mobile) == 10 and mobile.isdigit()

def send_otp_sms(mobile, otp):
    """Send OTP via SMS (Demo - in production integrate with SMS provider)"""
    if AIConfig.SMS_API_KEY == 'demo_key':
        print(f"📱 DEMO OTP: For mobile {mobile} is {otp}")
        print(f"💡 TIP: Use this OTP in the verification page to login")
        return True
    # Integrate with actual SMS provider like Fast2SMS, MSG91, etc.
    return True

def send_billing_sms(customer_mobile, sale_details):
    """Send billing SMS to customer"""
    message = f"Thank you for your purchase! Amount: ₹{sale_details['total']}. {sale_details.get('shop_name', 'Shop')}"
    print(f"📧 DEMO SMS to {customer_mobile}: {message}")
    return True

def get_shop_layout(category):
    """Get category-specific layout configurations"""
    layouts = {
        ShopCategory.KIRANA: {
            'theme_color': 'green',
            'icon': '🛒',
            'default_categories': ['Groceries', 'Pulses', 'Spices', 'Oil & Ghee']
        },
        ShopCategory.MEDICAL: {
            'theme_color': 'blue', 
            'icon': '💊',
            'default_categories': ['Medicines', 'Syrups', 'Tablets', 'Medical Devices']
        },
        ShopCategory.CLOTHING: {
            'theme_color': 'purple',
            'icon': '👕',
            'default_categories': ['Men', 'Women', 'Kids', 'Accessories']
        },
        ShopCategory.ELECTRONICS: {
            'theme_color': 'orange',
            'icon': '📱',
            'default_categories': ['Mobile', 'Accessories', 'Home Appliances', 'Gadgets']
        },
        ShopCategory.GENERAL: {
            'theme_color': 'primary',
            'icon': '🏪',
            'default_categories': ['General', 'Daily Needs', 'Utilities', 'Others']
        }
    }
    return layouts.get(category, layouts[ShopCategory.GENERAL])

# ---------- DECORATORS ----------
def trial_or_subscription_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if not current_user.is_authenticated:
            return redirect(url_for('mobile_login'))
        
        if not current_user.can_access_features():
            flash('Your free trial has ended. Please subscribe to continue.', 'warning')
            return redirect(url_for('subscription_required'))
        
        return f(*args, **kwargs)
    return decorated_function

# ---------- LOGIN MANAGER ----------
@login.user_loader
def load_user(user_id):
    return db.session.get(User, int(user_id))

# ---------- ROUTES ----------
@app.route('/')
def home():
    if current_user.is_authenticated:
        return redirect(url_for('dashboard'))
    return redirect(url_for('mobile_login'))

@app.route('/mobile-login', methods=['GET', 'POST'])
def mobile_login():
    if request.method == 'POST':
        mobile = request.form.get('mobile', '').strip()
        
        if not validate_mobile(mobile):
            flash('Please enter a valid 10-digit mobile number', 'danger')
            return render_template('mobile_login.html')
        
        # Check if mobile already registered
        existing_user = User.query.filter_by(mobile=mobile).first()
        
        if existing_user:
            # Existing user - send OTP
            otp = generate_otp()
            otp_storage[mobile] = {
                'otp': otp,
                'created_at': datetime.now(timezone.utc),
                'verified': False
            }
            
            if send_otp_sms(mobile, otp):
                session['verify_mobile'] = mobile
                flash('OTP sent to your mobile number', 'success')
                return redirect(url_for('verify_otp'))
        else:
            # New user - proceed to registration
            session['new_user_mobile'] = mobile
            return redirect(url_for('complete_registration'))
    
    return render_template('mobile_login.html')

@app.route('/complete-registration', methods=['GET', 'POST'])
def complete_registration():
    mobile = session.get('new_user_mobile')
    
    if not mobile:
        flash('Session expired. Please start again.', 'danger')
        return redirect(url_for('mobile_login'))
    
    if request.method == 'POST':
        name = request.form.get('name', '').strip()
        business_name = request.form.get('business_name', '').strip()
        shop_category = request.form.get('shop_category', ShopCategory.GENERAL)
        email = request.form.get('email', '').strip()
        
        if not name or not business_name:
            flash('Please fill all required fields', 'danger')
            return render_template('complete_registration.html', mobile=mobile)
        
        # Create new user with trial
        user = User(
            mobile=mobile,
            name=name,
            business_name=business_name,
            shop_category=shop_category,
            email=email,
            trial_start=datetime.now(timezone.utc),
            trial_end=datetime.now(timezone.utc) + timedelta(days=AIConfig.TRIAL_DAYS)
        )
        
        db.session.add(user)
        db.session.commit()
        
        # Log the user in
        login_user(user)
        flash(f'Welcome to ShopManager AI! You have {AIConfig.TRIAL_DAYS} days free trial.', 'success')
        return redirect(url_for('dashboard'))
    
    return render_template('complete_registration.html', mobile=mobile)

@app.route('/verify-otp', methods=['GET', 'POST'])
def verify_otp():
    mobile = session.get('verify_mobile')
    
    if not mobile:
        flash('Session expired. Please login again.', 'danger')
        return redirect(url_for('mobile_login'))
    
    if request.method == 'POST':
        entered_otp = request.form.get('otp', '').strip()
        
        if mobile in otp_storage:
            stored_data = otp_storage[mobile]
            
            # Check OTP expiration (10 minutes)
            if datetime.now(timezone.utc) - stored_data['created_at'] > timedelta(minutes=10):
                flash('OTP has expired. Please request a new one.', 'danger')
                return redirect(url_for('mobile_login'))
            
            if stored_data['otp'] == entered_otp:
                # OTP verified successfully
                user = User.query.filter_by(mobile=mobile).first()
                if user:
                    user.is_verified = True
                    db.session.commit()
                    
                    login_user(user)
                    flash('Login successful!', 'success')
                    return redirect(url_for('dashboard'))
            else:
                flash('Invalid OTP. Please try again.', 'danger')
        else:
            flash('OTP not found. Please request a new one.', 'danger')
            return redirect(url_for('mobile_login'))
    
    return render_template('verify_otp.html', mobile=mobile)

@app.route('/dashboard')
@login_required
@trial_or_subscription_required
def dashboard():
    # Get business statistics
    total_products = Product.query.filter_by(user_id=current_user.id).count()
    total_sales = Sale.query.filter_by(user_id=current_user.id).count()
    total_customers = Customer.query.filter_by(user_id=current_user.id).count()
    
    # Recent sales
    recent_sales = Sale.query.filter_by(user_id=current_user.id)\
        .order_by(Sale.sale_date.desc())\
        .limit(5)\
        .all()
    
    # Low stock products
    low_stock = Product.query.filter(
        Product.user_id == current_user.id,
        Product.quantity <= Product.min_stock
    ).limit(5).all()
    
    # AI Insights
    ai_insights = ai_service.generate_business_insights(current_user.id) if AIConfig.ENABLE_AI_FEATURES else {}
    
    # Print console messages for testing
    print(f"\n📊 DASHBOARD INSIGHTS FOR {current_user.business_name}:")
    print(f"   • Total Products: {total_products}")
    print(f"   • Total Sales: {total_sales}")
    print(f"   • Total Customers: {total_customers}")
    print(f"   • Low Stock Items: {len(low_stock)}")
    
    if low_stock:
        print(f"   ⚠️  LOW STOCK ALERTS:")
        for product in low_stock:
            print(f"      - {product.name}: {product.quantity} left (min: {product.min_stock})")
    
    if recent_sales:
        print(f"   📈 RECENT SALES:")
        for sale in recent_sales:
            customer_name = sale.customer.name if sale.customer else "Walk-in"
            print(f"      - Sale #{sale.id}: ₹{sale.total_amount} by {customer_name}")
    
    # Shop layout configuration
    shop_layout = get_shop_layout(current_user.shop_category)
    
    return render_template('dashboard.html',
                         total_products=total_products,
                         total_sales=total_sales,
                         total_customers=total_customers,
                         recent_sales=recent_sales,
                         low_stock=low_stock,
                         ai_insights=ai_insights,
                         shop_layout=shop_layout,
                         now=datetime.now(timezone.utc))

@app.route('/products')
@login_required
@trial_or_subscription_required
def products():
    products_list = Product.query.filter_by(user_id=current_user.id)\
        .order_by(Product.name)\
        .all()
    
    # Print product insights to console
    low_stock_products = [p for p in products_list if p.quantity <= p.min_stock]
    
    print(f"\n📦 PRODUCT INVENTORY FOR {current_user.business_name}:")
    print(f"   • Total Products: {len(products_list)}")
    print(f"   • Low Stock Items: {len(low_stock_products)}")
    
    if low_stock_products:
        print(f"   ⚠️  URGENT - REORDER THESE PRODUCTS:")
        for product in low_stock_products:
            print(f"      - {product.name}: Only {product.quantity} left (min: {product.min_stock})")
    
    shop_layout = get_shop_layout(current_user.shop_category)
    return render_template('products.html', 
                         products=products_list, 
                         shop_layout=shop_layout)

@app.route('/products/add', methods=['GET', 'POST'])
@login_required
@trial_or_subscription_required
def add_product():
    if request.method == 'POST':
        name = request.form.get('name', '').strip()
        price = float(request.form.get('price', 0))
        cost_price = float(request.form.get('cost_price', 0)) or None
        quantity = int(request.form.get('quantity', 0))
        category = request.form.get('category', '').strip()
        min_stock = int(request.form.get('min_stock', 10))
        
        product = Product(
            user_id=current_user.id,
            name=name,
            price=price,
            cost_price=cost_price,
            quantity=quantity,
            category=category,
            min_stock=min_stock
        )
        
        product.calculate_profit_margin()
        
        db.session.add(product)
        db.session.commit()
        
        print(f"\n✅ NEW PRODUCT ADDED:")
        print(f"   • Name: {name}")
        print(f"   • Price: ₹{price}")
        print(f"   • Quantity: {quantity}")
        print(f"   • Category: {category}")
        if cost_price:
            print(f"   • Profit Margin: {product.profit_margin:.1f}%")
        
        flash('Product added successfully!', 'success')
        return redirect(url_for('products'))
    
    shop_layout = get_shop_layout(current_user.shop_category)
    return render_template('add_product.html', shop_layout=shop_layout)

@app.route('/sales/new', methods=['GET', 'POST'])
@login_required
@trial_or_subscription_required
def new_sale():
    if request.method == 'POST':
        customer_mobile = request.form.get('customer_mobile', '').strip()
        payment_method = request.form.get('payment_method', 'cash')
        
        # Find or create customer
        customer = Customer.query.filter_by(mobile=customer_mobile, user_id=current_user.id).first()
        if not customer and customer_mobile:
            customer_name = request.form.get('customer_name', 'Walk-in Customer')
            customer = Customer(
                user_id=current_user.id,
                name=customer_name,
                mobile=customer_mobile
            )
            db.session.add(customer)
            db.session.flush()
        
        # Create sale
        sale = Sale(
            user_id=current_user.id,
            customer_id=customer.id if customer else None,
            total_amount=0,
            paid_amount=0,
            payment_method=payment_method
        )
        
        db.session.add(sale)
        db.session.flush()
        
        # Process sale items
        total_amount = 0
        product_ids = request.form.getlist('product_id[]')
        quantities = request.form.getlist('quantity[]')
        
        sale_items_details = []
        
        for product_id, quantity_str in zip(product_ids, quantities):
            if not product_id or not quantity_str:
                continue
                
            quantity = int(quantity_str)
            product = Product.query.get(product_id)
            
            if product and product.user_id == current_user.id:
                if product.quantity >= quantity:
                    line_total = product.price * quantity
                    
                    sale_item = SaleItem(
                        sale_id=sale.id,
                        product_id=product.id,
                        product_name=product.name,
                        quantity=quantity,
                        unit_price=product.price,
                        total_price=line_total
                    )
                    
                    # Update product quantity
                    product.quantity -= quantity
                    
                    db.session.add(sale_item)
                    total_amount += line_total
                    sale_items_details.append({
                        'product': product.name,
                        'quantity': quantity,
                        'price': product.price,
                        'total': line_total
                    })
                else:
                    flash(f'Insufficient stock for {product.name}', 'danger')
                    db.session.rollback()
                    return redirect(url_for('new_sale'))
        
        sale.total_amount = total_amount
        sale.paid_amount = total_amount if payment_method != 'credit' else 0
        
        db.session.commit()
        
        # Print sale details to console
        print(f"\n💰 NEW SALE COMPLETED:")
        print(f"   • Sale ID: #{sale.id}")
        print(f"   • Customer: {customer.name if customer else 'Walk-in'}")
        print(f"   • Total Amount: ₹{total_amount}")
        print(f"   • Payment Method: {payment_method}")
        print(f"   • Items Sold:")
        for item in sale_items_details:
            print(f"      - {item['product']}: {item['quantity']} x ₹{item['price']} = ₹{item['total']}")
        
        # Send SMS to customer
        if customer and customer.mobile:
            sale_details = {
                'total': total_amount,
                'shop_name': current_user.business_name
            }
            send_billing_sms(customer.mobile, sale_details)
        
        flash(f'Sale completed successfully! Total: ₹{total_amount:.2f}', 'success')
        return redirect(url_for('sales'))
    
    products_list = Product.query.filter_by(user_id=current_user.id).all()
    shop_layout = get_shop_layout(current_user.shop_category)
    
    return render_template('new_sale.html', 
                         products=products_list, 
                         shop_layout=shop_layout)

@app.route('/sales')
@login_required
@trial_or_subscription_required
def sales():
    sales_list = Sale.query.filter_by(user_id=current_user.id)\
        .order_by(Sale.sale_date.desc())\
        .all()
    
    # Print sales summary to console
    total_revenue = sum(sale.total_amount for sale in sales_list)
    total_due = sum(sale.due_amount() for sale in sales_list)
    
    print(f"\n📈 SALES HISTORY FOR {current_user.business_name}:")
    print(f"   • Total Sales: {len(sales_list)}")
    print(f"   • Total Revenue: ₹{total_revenue:.2f}")
    print(f"   • Total Due Amount: ₹{total_due:.2f}")
    
    if sales_list:
        print(f"   • Recent Sales:")
        for sale in sales_list[:5]:  # Show last 5 sales
            customer_info = sale.customer.name if sale.customer else "Walk-in"
            due_info = f" (Due: ₹{sale.due_amount():.2f})" if sale.due_amount() > 0 else ""
            print(f"      - #{sale.id}: ₹{sale.total_amount:.2f} - {customer_info}{due_info}")
    
    shop_layout = get_shop_layout(current_user.shop_category)
    return render_template('sales.html', 
                         sales=sales_list, 
                         shop_layout=shop_layout)

@app.route('/customers')
@login_required
@trial_or_subscription_required
def customers():
    customers_list = Customer.query.filter_by(user_id=current_user.id)\
        .order_by(Customer.name)\
        .all()
    
    # Print customer insights to console
    print(f"\n👥 CUSTOMER DATABASE FOR {current_user.business_name}:")
    print(f"   • Total Customers: {len(customers_list)}")
    
    if customers_list:
        # Update loyalty scores and print customer details
        for customer in customers_list:
            customer.update_loyalty_score()
            purchase_count = len(customer.sales)
            total_spent = sum(sale.total_amount for sale in customer.sales)
            
            loyalty_level = "Premium" if customer.loyalty_score >= 70 else "Regular" if customer.loyalty_score >= 40 else "New"
            
            print(f"   • {customer.name}: {loyalty_level} customer")
            print(f"      - Mobile: {customer.mobile}")
            print(f"      - Total Purchases: {purchase_count}")
            print(f"      - Total Spent: ₹{total_spent:.2f}")
            print(f"      - Loyalty Score: {customer.loyalty_score}/100")
    
    db.session.commit()
    
    shop_layout = get_shop_layout(current_user.shop_category)
    return render_template('customers.html', 
                         customers=customers_list, 
                         shop_layout=shop_layout)

@app.route('/ai-insights')
@login_required
@trial_or_subscription_required
def ai_insights():
    if not AIConfig.ENABLE_AI_FEATURES:
        flash('AI features are not enabled', 'info')
        return redirect(url_for('dashboard'))
    
    insights = ai_service.generate_business_insights(current_user.id)
    shop_layout = get_shop_layout(current_user.shop_category)
    
    # Print AI insights to console
    print(f"\n🤖 AI BUSINESS INSIGHTS FOR {current_user.business_name}:")
    
    if 'error' in insights:
        print(f"   ❌ Error generating insights: {insights['error']}")
    else:
        if insights.get('sales_trends'):
            trend = insights['sales_trends']
            print(f"   📊 SALES TRENDS:")
            print(f"      - Trend: {trend['trend'].upper()}")
            print(f"      - Growth Rate: {trend['growth_rate']}%")
        
        if insights.get('profit_analysis'):
            profit = insights['profit_analysis']
            print(f"   💰 PROFIT ANALYSIS:")
            print(f"      - Total Revenue: ₹{profit['total_revenue']}")
            print(f"      - Total Profit: ₹{profit['total_profit']}")
            print(f"      - Profit Margin: {profit['profit_margin']}%")
        
        if insights.get('low_stock_alerts'):
            alerts = insights['low_stock_alerts']
            print(f"   ⚠️  INVENTORY ALERTS:")
            print(f"      - {len(alerts)} products need reordering")
            for alert in alerts[:3]:  # Show first 3 alerts
                print(f"         * {alert['product']}: {alert['current_stock']} left")
        
        if insights.get('recommendations'):
            recommendations = insights['recommendations']
            print(f"   💡 AI RECOMMENDATIONS:")
            for rec in recommendations:
                print(f"      - {rec['title']}: {rec['message']}")
    
    return render_template('ai_insights.html',
                         insights=insights,
                         shop_layout=shop_layout)

@app.route('/api/ai/chat', methods=['POST'])
@login_required
def ai_chat():
    """AI Chatbot endpoint"""
    try:
        data = request.get_json()
        message = data.get('message', '')
        
        # Get business context
        context = {
            'shop_category': current_user.shop_category,
            'total_products': Product.query.filter_by(user_id=current_user.id).count(),
            'recent_sales': Sale.query.filter(
                Sale.user_id == current_user.id,
                Sale.sale_date >= datetime.now(timezone.utc) - timedelta(days=7)
            ).count(),
            'low_stock': Product.query.filter(
                Product.user_id == current_user.id,
                Product.quantity <= Product.min_stock
            ).count(),
            'sales_trend': 'growing',  # Simplified
            'growth_rate': 15.5,  # Simplified
            'profit_margin': 25.0  # Simplified
        }
        
        response = ai_service.chatbot.generate_response(message, context)
        
        return jsonify({
            'success': True,
            'response': response
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/subscription')
@login_required
def subscription():
    shop_layout = get_shop_layout(current_user.shop_category)
    
    # Print subscription status to console
    print(f"\n💰 SUBSCRIPTION STATUS FOR {current_user.business_name}:")
    if current_user.is_in_trial():
        days_left = current_user.trial_days_left()
        print(f"   🆓 FREE TRIAL: {days_left} days remaining")
    elif current_user.subscription and current_user.subscription.is_active():
        sub = current_user.subscription
        print(f"   ✅ ACTIVE SUBSCRIPTION: {sub.plan.title()} Plan")
        print(f"   📅 Days Left: {sub.days_left()}")
    else:
        print(f"   ❌ NO ACTIVE SUBSCRIPTION")
        print(f"   💡 Upgrade to continue using all features")
    
    return render_template('subscription.html',
                         subscription=current_user.subscription,
                         shop_layout=shop_layout)

@app.route('/subscription-required')
@login_required
def subscription_required():
    if current_user.can_access_features():
        return redirect(url_for('dashboard'))
    
    shop_layout = get_shop_layout(current_user.shop_category)
    return render_template('subscription_required.html', shop_layout=shop_layout)

@app.route('/create-subscription', methods=['POST'])
@login_required
def create_subscription():
    plan = request.form.get('plan', 'professional')
    
    plans = {
        'basic': {'price': 499, 'days': 30},
        'professional': {'price': 999, 'days': 30},
        'enterprise': {'price': 1999, 'days': 30}
    }
    
    if plan not in plans:
        flash('Invalid plan selected', 'danger')
        return redirect(url_for('subscription'))
    
    selected_plan = plans[plan]
    end_date = datetime.now(timezone.utc) + timedelta(days=selected_plan['days'])
    
    # Create or update subscription
    if current_user.subscription:
        subscription = current_user.subscription
    else:
        subscription = Subscription(user_id=current_user.id)
        db.session.add(subscription)
    
    subscription.plan = plan
    subscription.price = selected_plan['price']
    subscription.start_date = datetime.now(timezone.utc)
    subscription.end_date = end_date
    subscription.status = SubscriptionStatus.ACTIVE
    
    db.session.commit()
    
    print(f"\n🎉 SUBSCRIPTION ACTIVATED:")
    print(f"   • Plan: {plan.title()}")
    print(f"   • Price: ₹{selected_plan['price']}/month")
    print(f"   • Valid until: {end_date.strftime('%Y-%m-%d')}")
    
    flash(f'Successfully subscribed to {plan.capitalize()} plan!', 'success')
    return redirect(url_for('dashboard'))

@app.route('/profile')
@login_required
def profile():
    """Profile page with statistics"""
    # Get business statistics
    products_count = Product.query.filter_by(user_id=current_user.id).count()
    sales_count = Sale.query.filter_by(user_id=current_user.id).count()
    customers_count = Customer.query.filter_by(user_id=current_user.id).count()
    low_stock_count = Product.query.filter(
        Product.user_id == current_user.id,
        Product.quantity <= Product.min_stock
    ).count()
    
    shop_layout = get_shop_layout(current_user.shop_category)
    
    print(f"\n👤 PROFILE OVERVIEW FOR {current_user.business_name}:")
    print(f"   • Business: {current_user.business_name}")
    print(f"   • Category: {current_user.shop_category.title()}")
    print(f"   • Products: {products_count}")
    print(f"   • Sales: {sales_count}")
    print(f"   • Customers: {customers_count}")
    print(f"   • Low Stock Items: {low_stock_count}")
    
    return render_template('profile.html',
                         products_count=products_count,
                         sales_count=sales_count,
                         customers_count=customers_count,
                         low_stock_count=low_stock_count,
                         shop_layout=shop_layout)

@app.route('/update_profile', methods=['POST'])
@login_required
def update_profile():
    """Update user profile"""
    try:
        current_user.business_name = request.form.get('business_name', '').strip()
        current_user.name = request.form.get('name', '').strip()
        current_user.email = request.form.get('email', '').strip()
        current_user.shop_category = request.form.get('shop_category', ShopCategory.GENERAL)
        
        db.session.commit()
        
        print(f"\n✅ PROFILE UPDATED:")
        print(f"   • Business Name: {current_user.business_name}")
        print(f"   • Owner Name: {current_user.name}")
        print(f"   • Shop Category: {current_user.shop_category}")
        if current_user.email:
            print(f"   • Email: {current_user.email}")
        
        flash('Profile updated successfully', 'success')
        
    except Exception as e:
        flash('Error updating profile: ' + str(e), 'danger')
    
    return redirect(url_for('profile'))

@app.route('/upload_profile_picture', methods=['POST'])
@login_required
def upload_profile_picture():
    """Upload profile picture"""
    if 'profile_picture' not in request.files:
        flash('No file selected', 'danger')
        return redirect(url_for('profile'))
    
    file = request.files['profile_picture']
    if file.filename == '':
        flash('No file selected', 'danger')
        return redirect(url_for('profile'))
    
    if file and allowed_file(file.filename):
        try:
            image_data = base64.b64encode(file.read()).decode('utf-8')
            current_user.profile_picture = f"data:{file.content_type};base64,{image_data}"
            db.session.commit()
            print(f"\n🖼️  PROFILE PICTURE UPDATED for {current_user.business_name}")
            flash('Profile picture updated successfully', 'success')
        except Exception as e:
            flash('Error uploading picture: ' + str(e), 'danger')
    else:
        flash('Invalid file type. Please upload JPEG, PNG or GIF.', 'danger')
    
    return redirect(url_for('profile'))

@app.route('/remove_profile_picture', methods=['POST'])
@login_required
def remove_profile_picture():
    """Remove profile picture"""
    try:
        current_user.profile_picture = None
        db.session.commit()
        print(f"\n🗑️  PROFILE PICTURE REMOVED for {current_user.business_name}")
        flash('Profile picture removed successfully', 'success')
    except Exception as e:
        flash('Error removing picture: ' + str(e), 'danger')
    
    return redirect(url_for('profile'))

def allowed_file(filename):
    """Check if file type is allowed"""
    allowed_extensions = {'png', 'jpg', 'jpeg', 'gif'}
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in allowed_extensions

@app.route('/reports')
@login_required
@trial_or_subscription_required
def reports():
    """Generate business reports"""
    # Get date range
    days = int(request.args.get('days', 30))
    start_date = datetime.now(timezone.utc) - timedelta(days=days)
    
    # Sales data
    sales_data = Sale.query.filter(
        Sale.user_id == current_user.id,
        Sale.sale_date >= start_date
    ).all()
    
    # Product data
    products = Product.query.filter_by(user_id=current_user.id).all()
    
    # Calculate metrics
    total_revenue = sum(sale.total_amount for sale in sales_data)
    total_sales_count = len(sales_data)
    avg_sale_value = total_revenue / total_sales_count if total_sales_count > 0 else 0
    
    # Top selling products
    product_sales = {}
    for sale in sales_data:
        for item in sale.items:
            if item.product_name in product_sales:
                product_sales[item.product_name] += item.quantity
            else:
                product_sales[item.product_name] = item.quantity
    
    top_products = sorted(product_sales.items(), key=lambda x: x[1], reverse=True)[:10]
    
    # Print report to console
    print(f"\n📋 BUSINESS REPORT FOR LAST {days} DAYS:")
    print(f"   • Total Revenue: ₹{total_revenue:.2f}")
    print(f"   • Total Sales: {total_sales_count}")
    print(f"   • Average Sale Value: ₹{avg_sale_value:.2f}")
    
    if top_products:
        print(f"   🏆 TOP SELLING PRODUCTS:")
        for product, quantity in top_products:
            print(f"      - {product}: {quantity} units sold")
    
    shop_layout = get_shop_layout(current_user.shop_category)
    
    return render_template('reports.html',
                         total_revenue=total_revenue,
                         total_sales_count=total_sales_count,
                         avg_sale_value=avg_sale_value,
                         top_products=top_products,
                         days=days,
                         shop_layout=shop_layout)

@app.route('/api/sales-chart')
@login_required
def sales_chart():
    """API endpoint for sales chart data"""
    days = int(request.args.get('days', 30))
    start_date = datetime.now(timezone.utc) - timedelta(days=days)
    
    sales_data = Sale.query.filter(
        Sale.user_id == current_user.id,
        Sale.sale_date >= start_date
    ).all()
    
    # Group sales by date
    daily_sales = {}
    for sale in sales_data:
        date_str = sale.sale_date.strftime('%Y-%m-%d')
        if date_str in daily_sales:
            daily_sales[date_str] += sale.total_amount
        else:
            daily_sales[date_str] = sale.total_amount
    
    # Fill missing dates
    dates = []
    amounts = []
    for i in range(days):
        date = (datetime.now(timezone.utc) - timedelta(days=days-i-1)).strftime('%Y-%m-%d')
        dates.append(date)
        amounts.append(daily_sales.get(date, 0))
    
    return jsonify({
        'dates': dates,
        'amounts': amounts
    })

@app.route('/print-receipt/<int:sale_id>')
@login_required
def print_receipt(sale_id):
    """Generate PDF receipt for sale"""
    sale = Sale.query.filter_by(id=sale_id, user_id=current_user.id).first_or_404()
    
    # Create PDF in memory
    buffer = BytesIO()
    p = canvas.Canvas(buffer, pagesize=landscape(A6))
    
    # Receipt content
    p.setFont("Helvetica-Bold", 12)
    p.drawString(10 * mm, 50 * mm, current_user.business_name)
    p.setFont("Helvetica", 8)
    p.drawString(10 * mm, 45 * mm, f"Date: {sale.sale_date.strftime('%Y-%m-%d %H:%M')}")
    p.drawString(10 * mm, 40 * mm, f"Receipt #: {sale.id}")
    
    # Items
    y_position = 35 * mm
    p.drawString(10 * mm, y_position, "Item")
    p.drawString(40 * mm, y_position, "Qty")
    p.drawString(55 * mm, y_position, "Price")
    p.drawString(75 * mm, y_position, "Total")
    
    y_position -= 5 * mm
    p.line(10 * mm, y_position, 85 * mm, y_position)
    y_position -= 3 * mm
    
    for item in sale.items:
        p.drawString(10 * mm, y_position, item.product_name[:20])
        p.drawString(40 * mm, y_position, str(item.quantity))
        p.drawString(55 * mm, y_position, f"₹{item.unit_price:.2f}")
        p.drawString(75 * mm, y_position, f"₹{item.total_price:.2f}")
        y_position -= 4 * mm
    
    y_position -= 2 * mm
    p.line(10 * mm, y_position, 85 * mm, y_position)
    y_position -= 4 * mm
    
    p.drawString(55 * mm, y_position, "TOTAL:")
    p.drawString(75 * mm, y_position, f"₹{sale.total_amount:.2f}")
    
    p.drawString(10 * mm, 10 * mm, "Thank you for your business!")
    
    p.showPage()
    p.save()
    
    buffer.seek(0)
    return send_file(buffer, as_attachment=True, download_name=f'receipt_{sale_id}.pdf', mimetype='application/pdf')

@app.route('/logout')
@login_required
def logout():
    """Logout user"""
    print(f"\n👋 USER LOGGED OUT: {current_user.business_name}")
    logout_user()
    flash('You have been logged out successfully.', 'info')
    return redirect(url_for('mobile_login'))

# ---------- ERROR HANDLERS ----------
@app.errorhandler(404)
def not_found_error(error):
    return render_template('error.html', error='Page not found'), 404

@app.errorhandler(500)
def internal_error(error):
    db.session.rollback()
    return render_template('error.html', error='Internal server error'), 500

@app.errorhandler(403)
def forbidden_error(error):
    return render_template('error.html', error='Access forbidden'), 403

# ---------- TEMPLATES AUTO-BUILDER ----------
def create_templates():
    """Create all required template files"""
    templates = {
        'base.html': BASE_HTML,
        'mobile_login.html': MOBILE_LOGIN_HTML,
        'complete_registration.html': COMPLETE_REGISTRATION_HTML,
        'verify_otp.html': VERIFY_OTP_HTML,
        'dashboard.html': DASHBOARD_HTML,
        'products.html': PRODUCTS_HTML,
        'add_product.html': ADD_PRODUCT_HTML,
        'sales.html': SALES_HTML,
        'new_sale.html': NEW_SALE_HTML,
        'customers.html': CUSTOMERS_HTML,
        'ai_insights.html': AI_INSIGHTS_HTML,
        'subscription.html': SUBSCRIPTION_HTML,
        'subscription_required.html': SUBSCRIPTION_REQUIRED_HTML,
        'profile.html': PROFILE_HTML,
        'error.html': ERROR_HTML
    }
    
    for name, content in templates.items():
        path = os.path.join(TEMPLATES_DIR, name)
        with open(path, 'w', encoding='utf-8') as f:
            f.write(content)
    
    # Create static files
    css_path = os.path.join(STATIC_DIR, 'css', 'style.css')
    with open(css_path, 'w', encoding='utf-8') as f:
        f.write(CSS_CONTENT)
    
    js_path = os.path.join(STATIC_DIR, 'js', 'main.js')
    with open(js_path, 'w', encoding='utf-8') as f:
        f.write(MAIN_JS)

# ---------- TEMPLATES CONTENT ----------
BASE_HTML = '''<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>ShopManager AI - {% block title %}Business Management{% endblock %}</title>
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.2/dist/css/bootstrap.min.css" rel="stylesheet">
    <link href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.4.0/css/all.min.css" rel="stylesheet">
    <link href="{{ url_for('static', filename='css/style.css') }}" rel="stylesheet">
</head>
<body>
    <nav class="navbar navbar-expand-lg navbar-dark bg-primary">
        <div class="container-fluid">
            <a class="navbar-brand fw-bold" href="{{ url_for('dashboard') }}">
                <i class="fas fa-store me-2"></i>ShopManager AI
            </a>
            
            {% if current_user.is_authenticated %}
            <div class="navbar-nav ms-auto">
                <span class="navbar-text me-3">
                    <i class="fas fa-user me-1"></i>{{ current_user.business_name }}
                </span>
                <a class="btn btn-outline-light btn-sm me-2" href="{{ url_for('profile') }}">
                    <i class="fas fa-cog"></i>
                </a>
                <a class="btn btn-light btn-sm" href="{{ url_for('logout') }}">
                    <i class="fas fa-sign-out-alt"></i>
                </a>
            </div>
            {% endif %}
        </div>
    </nav>

    <div class="container-fluid mt-4">
        {% with messages = get_flashed_messages(with_categories=true) %}
            {% if messages %}
                {% for category, message in messages %}
                    <div class="alert alert-{{ category }} alert-dismissible fade show" role="alert">
                        {{ message }}
                        <button type="button" class="btn-close" data-bs-dismiss="alert"></button>
                    </div>
                {% endfor %}
            {% endif %}
        {% endwith %}
        
        {% block content %}{% endblock %}
    </div>

    <script src="https://cdn.jsdelivr.net/npm/bootstrap@5.3.2/dist/js/bootstrap.bundle.min.js"></script>
    <script src="{{ url_for('static', filename='js/main.js') }}"></script>
</body>
</html>'''

MOBILE_LOGIN_HTML = '''{% extends "base.html" %}
{% block title %}Login - ShopManager AI{% endblock %}
{% block content %}
<div class="row justify-content-center">
    <div class="col-md-6 col-lg-4">
        <div class="card shadow">
            <div class="card-body p-5">
                <h2 class="text-center mb-4">ShopManager AI</h2>
                <form method="POST">
                    <div class="mb-3">
                        <label class="form-label">Mobile Number</label>
                        <input type="tel" class="form-control" name="mobile" 
                               placeholder="Enter 10-digit number" required>
                    </div>
                    <button type="submit" class="btn btn-primary w-100">Send OTP</button>
                </form>
                <div class="mt-3 text-center">
                    <small class="text-muted">Demo: Use 9999999999</small>
                </div>
            </div>
        </div>
    </div>
</div>
{% endblock %}'''

COMPLETE_REGISTRATION_HTML = '''{% extends "base.html" %}
{% block title %}Complete Registration{% endblock %}
{% block content %}
<div class="row justify-content-center">
    <div class="col-md-8 col-lg-6">
        <div class="card shadow">
            <div class="card-body p-5">
                <h2 class="text-center mb-4">Complete Registration</h2>
                <form method="POST">
                    <div class="mb-3">
                        <label class="form-label">Your Name</label>
                        <input type="text" class="form-control" name="name" required>
                    </div>
                    <div class="mb-3">
                        <label class="form-label">Business Name</label>
                        <input type="text" class="form-control" name="business_name" required>
                    </div>
                    <div class="mb-3">
                        <label class="form-label">Shop Category</label>
                        <select class="form-select" name="shop_category" required>
                            <option value="general">General Store</option>
                            <option value="kirana">Kirana Store</option>
                            <option value="medical">Medical Store</option>
                            <option value="clothing">Clothing Store</option>
                            <option value="electronics">Electronics Store</option>
                        </select>
                    </div>
                    <div class="mb-3">
                        <label class="form-label">Email (Optional)</label>
                        <input type="email" class="form-control" name="email">
                    </div>
                    <button type="submit" class="btn btn-primary w-100">Complete Registration</button>
                </form>
            </div>
        </div>
    </div>
</div>
{% endblock %}'''

VERIFY_OTP_HTML = '''{% extends "base.html" %}
{% block title %}Verify OTP{% endblock %}
{% block content %}
<div class="row justify-content-center">
    <div class="col-md-6 col-lg-4">
        <div class="card shadow">
            <div class="card-body p-5">
                <h2 class="text-center mb-4">Verify OTP</h2>
                <p class="text-center text-muted">Enter the OTP sent to {{ mobile }}</p>
                <form method="POST">
                    <div class="mb-3">
                        <label class="form-label">Enter OTP</label>
                        <input type="text" class="form-control" name="otp" 
                               placeholder="6-digit code" required>
                    </div>
                    <button type="submit" class="btn btn-primary w-100">Verify</button>
                </form>
            </div>
        </div>
    </div>
</div>
{% endblock %}'''

DASHBOARD_HTML = '''{% extends "base.html" %}
{% block title %}Dashboard{% endblock %}
{% block content %}
<div class="row">
    <div class="col-md-3 mb-4">
        <div class="card text-white bg-primary">
            <div class="card-body">
                <h4>{{ total_products }}</h4>
                <p>Total Products</p>
            </div>
        </div>
    </div>
    <div class="col-md-3 mb-4">
        <div class="card text-white bg-success">
            <div class="card-body">
                <h4>{{ total_sales }}</h4>
                <p>Total Sales</p>
            </div>
        </div>
    </div>
    <div class="col-md-3 mb-4">
        <div class="card text-white bg-info">
            <div class="card-body">
                <h4>{{ total_customers }}</h4>
                <p>Customers</p>
            </div>
        </div>
    </div>
    <div class="col-md-3 mb-4">
        <div class="card text-white bg-warning">
            <div class="card-body">
                <h4>{{ low_stock|length }}</h4>
                <p>Low Stock</p>
            </div>
        </div>
    </div>
</div>

<div class="row">
    <div class="col-md-8">
        <div class="card">
            <div class="card-header">
                <h5>Recent Sales</h5>
            </div>
            <div class="card-body">
                {% if recent_sales %}
                <div class="table-responsive">
                    <table class="table">
                        <thead>
                            <tr>
                                <th>ID</th>
                                <th>Date</th>
                                <th>Customer</th>
                                <th>Amount</th>
                                <th>Payment</th>
                            </tr>
                        </thead>
                        <tbody>
                            {% for sale in recent_sales %}
                            <tr>
                                <td>#{{ sale.id }}</td>
                                <td>{{ sale.sale_date.strftime('%Y-%m-%d') }}</td>
                                <td>{{ sale.customer.name if sale.customer else 'Walk-in' }}</td>
                                <td>₹{{ sale.total_amount }}</td>
                                <td>{{ sale.payment_method }}</td>
                            </tr>
                            {% endfor %}
                        </tbody>
                    </table>
                </div>
                {% else %}
                <p class="text-muted">No sales yet</p>
                {% endif %}
            </div>
        </div>
    </div>
    <div class="col-md-4">
        <div class="card">
            <div class="card-header">
                <h5>Quick Actions</h5>
            </div>
            <div class="card-body">
                <a href="{{ url_for('new_sale') }}" class="btn btn-primary w-100 mb-2">New Sale</a>
                <a href="{{ url_for('products') }}" class="btn btn-success w-100 mb-2">Manage Products</a>
                <a href="{{ url_for('customers') }}" class="btn btn-info w-100 mb-2">Customers</a>
                <a href="{{ url_for('ai_insights') }}" class="btn btn-warning w-100 mb-2">AI Insights</a>
            </div>
        </div>
        
        {% if low_stock %}
        <div class="card mt-4 border-warning">
            <div class="card-header bg-warning">
                <h5>Low Stock Alerts</h5>
            </div>
            <div class="card-body">
                <ul class="list-group">
                    {% for product in low_stock %}
                    <li class="list-group-item">
                        <strong>{{ product.name }}</strong><br>
                        <small>Only {{ product.quantity }} left (min: {{ product.min_stock }})</small>
                    </li>
                    {% endfor %}
                </ul>
            </div>
        </div>
        {% endif %}
    </div>
</div>
{% endblock %}'''

PRODUCTS_HTML = '''{% extends "base.html" %}
{% block title %}Products{% endblock %}
{% block content %}
<div class="d-flex justify-content-between align-items-center mb-4">
    <h2>Products</h2>
    <a href="{{ url_for('add_product') }}" class="btn btn-primary">Add Product</a>
</div>

<div class="card">
    <div class="card-body">
        {% if products %}
        <div class="table-responsive">
            <table class="table table-striped">
                <thead>
                    <tr>
                        <th>Name</th>
                        <th>Price</th>
                        <th>Stock</th>
                        <th>Category</th>
                        <th>Profit Margin</th>
                    </tr>
                </thead>
                <tbody>
                    {% for product in products %}
                    <tr>
                        <td>{{ product.name }}</td>
                        <td>₹{{ product.price }}</td>
                        <td>
                            {% if product.quantity <= product.min_stock %}
                            <span class="badge bg-danger">{{ product.quantity }}</span>
                            {% else %}
                            <span class="badge bg-success">{{ product.quantity }}</span>
                            {% endif %}
                        </td>
                        <td>{{ product.category }}</td>
                        <td>
                            {% if product.profit_margin %}
                            <span class="badge bg-info">{{ product.profit_margin|round(1) }}%</span>
                            {% else %}
                            <span class="badge bg-secondary">N/A</span>
                            {% endif %}
                        </td>
                    </tr>
                    {% endfor %}
                </tbody>
            </table>
        </div>
        {% else %}
        <p class="text-muted">No products found. <a href="{{ url_for('add_product') }}">Add your first product</a></p>
        {% endif %}
    </div>
</div>
{% endblock %}'''

ADD_PRODUCT_HTML = '''{% extends "base.html" %}
{% block title %}Add Product{% endblock %}
{% block content %}
<div class="row justify-content-center">
    <div class="col-md-8 col-lg-6">
        <div class="card shadow">
            <div class="card-body p-5">
                <h2 class="text-center mb-4">Add Product</h2>
                <form method="POST">
                    <div class="mb-3">
                        <label class="form-label">Product Name</label>
                        <input type="text" class="form-control" name="name" required>
                    </div>
                    <div class="mb-3">
                        <label class="form-label">Price (₹)</label>
                        <input type="number" step="0.01" class="form-control" name="price" required>
                    </div>
                    <div class="mb-3">
                        <label class="form-label">Cost Price (₹) - Optional</label>
                        <input type="number" step="0.01" class="form-control" name="cost_price">
                    </div>
                    <div class="mb-3">
                        <label class="form-label">Quantity</label>
                        <input type="number" class="form-control" name="quantity" required>
                    </div>
                    <div class="mb-3">
                        <label class="form-label">Minimum Stock Level</label>
                        <input type="number" class="form-control" name="min_stock" value="10">
                    </div>
                    <div class="mb-3">
                        <label class="form-label">Category</label>
                        <input type="text" class="form-control" name="category">
                    </div>
                    <button type="submit" class="btn btn-primary w-100">Add Product</button>
                </form>
            </div>
        </div>
    </div>
</div>
{% endblock %}'''

SALES_HTML = '''{% extends "base.html" %}
{% block title %}Sales{% endblock %}
{% block content %}
<div class="d-flex justify-content-between align-items-center mb-4">
    <h2>Sales History</h2>
    <a href="{{ url_for('new_sale') }}" class="btn btn-primary">New Sale</a>
</div>

<div class="card">
    <div class="card-body">
        {% if sales %}
        <div class="table-responsive">
            <table class="table table-striped">
                <thead>
                    <tr>
                        <th>ID</th>
                        <th>Date</th>
                        <th>Customer</th>
                        <th>Amount</th>
                        <th>Payment</th>
                        <th>Status</th>
                    </tr>
                </thead>
                <tbody>
                    {% for sale in sales %}
                    <tr>
                        <td>#{{ sale.id }}</td>
                        <td>{{ sale.sale_date.strftime('%Y-%m-%d %H:%M') }}</td>
                        <td>{{ sale.customer.name if sale.customer else 'Walk-in' }}</td>
                        <td>₹{{ sale.total_amount }}</td>
                        <td>{{ sale.payment_method }}</td>
                        <td>
                            {% if sale.due_amount() > 0 %}
                            <span class="badge bg-warning">Due: ₹{{ sale.due_amount() }}</span>
                            {% else %}
                            <span class="badge bg-success">Paid</span>
                            {% endif %}
                        </td>
                    </tr>
                    {% endfor %}
                </tbody>
            </table>
        </div>
        {% else %}
        <p class="text-muted">No sales yet. <a href="{{ url_for('new_sale') }}">Create your first sale</a></p>
        {% endif %}
    </div>
</div>
{% endblock %}'''

NEW_SALE_HTML = '''{% extends "base.html" %}
{% block title %}New Sale{% endblock %}
{% block content %}
<div class="row">
    <div class="col-md-8">
        <div class="card mb-4">
            <div class="card-body">
                <h4>Select Products</h4>
                {% if products %}
                <div class="row">
                    {% for product in products %}
                    <div class="col-md-6 mb-3">
                        <div class="card">
                            <div class="card-body">
                                <h6>{{ product.name }}</h6>
                                <p>Price: ₹{{ product.price }} | Stock: {{ product.quantity }}</p>
                                <div class="input-group">
                                    <input type="number" class="form-control" placeholder="Qty" 
                                           min="1" max="{{ product.quantity }}" 
                                           data-product-id="{{ product.id }}" 
                                           data-product-name="{{ product.name }}"
                                           data-product-price="{{ product.price }}">
                                    <button class="btn btn-primary add-to-cart" type="button">
                                        <i class="fas fa-cart-plus"></i>
                                    </button>
                                </div>
                            </div>
                        </div>
                    </div>
                    {% endfor %}
                </div>
                {% else %}
                <p class="text-muted">No products available. <a href="{{ url_for('add_product') }}">Add products first</a></p>
                {% endif %}
            </div>
        </div>
    </div>
    <div class="col-md-4">
        <div class="card">
            <div class="card-body">
                <h4>Sale Details</h4>
                <form method="POST" id="saleForm">
                    <div class="mb-3">
                        <label class="form-label">Customer Mobile</label>
                        <input type="tel" class="form-control" name="customer_mobile" id="customerMobile">
                    </div>
                    <div class="mb-3">
                        <label class="form-label">Customer Name</label>
                        <input type="text" class="form-control" name="customer_name" id="customerName">
                    </div>
                    <div class="mb-3">
                        <label class="form-label">Payment Method</label>
                        <select class="form-select" name="payment_method">
                            <option value="cash">Cash</option>
                            <option value="card">Card</option>
                            <option value="upi">UPI</option>
                            <option value="credit">Credit</option>
                        </select>
                    </div>
                    
                    <div id="cartItems" class="mb-3">
                        <h6>Cart Items</h6>
                        <div id="cartContent" class="border p-2 rounded">
                            <p class="text-muted mb-0">No items in cart</p>
                        </div>
                    </div>
                    
                    <div class="mb-3">
                        <h5>Total: <span id="totalAmount">₹0.00</span></h5>
                    </div>
                    
                    <button type="submit" class="btn btn-primary w-100" id="completeSale" disabled>Complete Sale</button>
                </form>
            </div>
        </div>
    </div>
</div>

<script>
let cart = [];

document.addEventListener('DOMContentLoaded', function() {
    // Add to cart functionality
    document.querySelectorAll('.add-to-cart').forEach(button => {
        button.addEventListener('click', function() {
            const input = this.previousElementSibling;
            const productId = input.dataset.productId;
            const productName = input.dataset.productName;
            const productPrice = parseFloat(input.dataset.productPrice);
            const quantity = parseInt(input.value) || 1;
            
            if (quantity < 1) {
                alert('Please enter valid quantity');
                return;
            }
            
            // Add to cart
            const existingItem = cart.find(item => item.productId === productId);
            if (existingItem) {
                existingItem.quantity += quantity;
            } else {
                cart.push({
                    productId: productId,
                    productName: productName,
                    price: productPrice,
                    quantity: quantity
                });
            }
            
            updateCartDisplay();
            input.value = 1;
        });
    });
    
    // Customer mobile lookup
    document.getElementById('customerMobile').addEventListener('input', function() {
        if (this.value.length === 10) {
            // In real app, you would lookup customer here
            document.getElementById('customerName').value = 'Existing Customer';
        }
    });
});

function updateCartDisplay() {
    const cartContent = document.getElementById('cartContent');
    const totalElement = document.getElementById('totalAmount');
    const completeButton = document.getElementById('completeSale');
    
    if (cart.length === 0) {
        cartContent.innerHTML = '<p class="text-muted mb-0">No items in cart</p>';
        totalElement.textContent = '₹0.00';
        completeButton.disabled = true;
        return;
    }
    
    let html = '';
    let total = 0;
    
    cart.forEach((item, index) => {
        const itemTotal = item.price * item.quantity;
        total += itemTotal;
        
        html += `
            <div class="d-flex justify-content-between align-items-center mb-2">
                <div>
                    <strong>${item.productName}</strong><br>
                    <small>${item.quantity} x ₹${item.price}</small>
                </div>
                <div>
                    <strong>₹${itemTotal.toFixed(2)}</strong>
                    <button type="button" class="btn btn-sm btn-outline-danger ms-2" onclick="removeFromCart(${index})">
                        <i class="fas fa-times"></i>
                    </button>
                </div>
            </div>
        `;
    });
    
    // Add hidden inputs for form submission
    cart.forEach(item => {
        html += `<input type="hidden" name="product_id[]" value="${item.productId}">`;
        html += `<input type="hidden" name="quantity[]" value="${item.quantity}">`;
    });
    
    cartContent.innerHTML = html;
    totalElement.textContent = `₹${total.toFixed(2)}`;
    completeButton.disabled = false;
}

function removeFromCart(index) {
    cart.splice(index, 1);
    updateCartDisplay();
}
</script>
{% endblock %}'''

CUSTOMERS_HTML = '''{% extends "base.html" %}
{% block title %}Customers{% endblock %}
{% block content %}
<h2 class="mb-4">Customers</h2>

<div class="card">
    <div class="card-body">
        {% if customers %}
        <div class="table-responsive">
            <table class="table table-striped">
                <thead>
                    <tr>
                        <th>Name</th>
                        <th>Mobile</th>
                        <th>Total Purchases</th>
                        <th>Loyalty Score</th>
                        <th>Last Purchase</th>
                    </tr>
                </thead>
                <tbody>
                    {% for customer in customers %}
                    <tr>
                        <td>{{ customer.name }}</td>
                        <td>{{ customer.mobile }}</td>
                        <td>₹{{ customer.total_purchases }}</td>
                        <td>
                            {% if customer.loyalty_score >= 70 %}
                            <span class="badge bg-success">Premium</span>
                            {% elif customer.loyalty_score >= 40 %}
                            <span class="badge bg-warning">Regular</span>
                            {% else %}
                            <span class="badge bg-secondary">New</span>
                            {% endif %}
                            ({{ customer.loyalty_score }})
                        </td>
                        <td>
                            {% if customer.sales %}
                                {% set last_sale = customer.sales|sort(attribute='sale_date', reverse=true)|first %}
                                {{ last_sale.sale_date.strftime('%Y-%m-%d') }}
                            {% else %}
                                Never
                            {% endif %}
                        </td>
                    </tr>
                    {% endfor %}
                </tbody>
            </table>
        </div>
        {% else %}
        <p class="text-muted">No customers yet. Customers will be added automatically when they make purchases.</p>
        {% endif %}
    </div>
</div>
{% endblock %}'''

AI_INSIGHTS_HTML = '''{% extends "base.html" %}
{% block title %}AI Insights{% endblock %}
{% block content %}
<h2 class="mb-4">AI Business Insights</h2>

{% if not AIConfig.ENABLE_AI_FEATURES %}
<div class="alert alert-warning">
    AI features are currently disabled.
</div>
{% else %}
<div class="row">
    <div class="col-md-6 mb-4">
        <div class="card">
            <div class="card-body">
                <h5>Sales Trends</h5>
                {% if insights.sales_trends %}
                <p>Trend: <span class="badge bg-{% if insights.sales_trends.trend == 'growing' %}success{% elif insights.sales_trends.trend == 'declining' %}danger{% else %}warning{% endif %}">
                    {{ insights.sales_trends.trend|upper }}
                </span></p>
                <p>Growth Rate: {{ insights.sales_trends.growth_rate }}%</p>
                {% else %}
                <p class="text-muted">No sales data for analysis</p>
                {% endif %}
            </div>
        </div>
    </div>
    <div class="col-md-6 mb-4">
        <div class="card">
            <div class="card-body">
                <h5>Profit Analysis</h5>
                {% if insights.profit_analysis %}
                <p>Total Profit: ₹{{ insights.profit_analysis.total_profit }}</p>
                <p>Profit Margin: {{ insights.profit_analysis.profit_margin }}%</p>
                <p>Total Revenue: ₹{{ insights.profit_analysis.total_revenue }}</p>
                {% else %}
                <p class="text-muted">No profit data for analysis</p>
                {% endif %}
            </div>
        </div>
    </div>
</div>

{% if insights.low_stock_alerts %}
<div class="card mb-4">
    <div class="card-header bg-warning">
        <h5>Low Stock Alerts</h5>
    </div>
    <div class="card-body">
        <div class="row">
            {% for alert in insights.low_stock_alerts %}
            <div class="col-md-6 mb-2">
                <div class="alert alert-warning">
                    <strong>{{ alert.product }}</strong><br>
                    Current: {{ alert.current_stock }} | Suggested: {{ alert.suggested_reorder }}
                </div>
            </div>
            {% endfor %}
        </div>
    </div>
</div>
{% endif %}

{% if insights.recommendations %}
<div class="card">
    <div class="card-header bg-info text-white">
        <h5>AI Recommendations</h5>
    </div>
    <div class="card-body">
        {% for recommendation in insights.recommendations %}
        <div class="alert alert-{{ recommendation.type }}">
            <h6>{{ recommendation.title }}</h6>
            <p class="mb-1">{{ recommendation.message }}</p>
            <small class="text-muted">Action: {{ recommendation.action }}</small>
        </div>
        {% endfor %}
    </div>
</div>
{% endif %}
{% endif %}
{% endblock %}'''

SUBSCRIPTION_HTML = '''{% extends "base.html" %}
{% block title %}Subscription{% endblock %}
{% block content %}
<h2 class="mb-4">Subscription Management</h2>

<div class="row">
    <div class="col-md-8">
        {% if current_user.is_in_trial() %}
        <div class="alert alert-warning">
            <h5>Free Trial Active</h5>
            <p>You have {{ current_user.trial_days_left() }} days left in your free trial.</p>
        </div>
        {% elif current_user.subscription and current_user.subscription.is_active() %}
        <div class="alert alert-success">
            <h5>Active Subscription</h5>
            <p>Plan: {{ current_user.subscription.plan|title }}</p>
            <p>Price: ₹{{ current_user.subscription.price }}/month</p>
            <p>Days Left: {{ current_user.subscription.days_left() }}</p>
        </div>
        {% else %}
        <div class="alert alert-danger">
            <h5>No Active Subscription</h5>
            <p>Please choose a plan to continue using ShopManager AI.</p>
        </div>
        {% endif %}

        <div class="card">
            <div class="card-body">
                <h5>Available Plans</h5>
                <form method="POST" action="{{ url_for('create_subscription') }}">
                    <div class="mb-3">
                        <select class="form-select" name="plan">
                            <option value="basic">Basic - ₹499/month</option>
                            <option value="professional">Professional - ₹999/month</option>
                            <option value="enterprise">Enterprise - ₹1999/month</option>
                        </select>
                    </div>
                    <button type="submit" class="btn btn-primary">Subscribe</button>
                </form>
            </div>
        </div>
    </div>
</div>
{% endblock %}'''

SUBSCRIPTION_REQUIRED_HTML = '''{% extends "base.html" %}
{% block title %}Subscription Required{% endblock %}
{% block content %}
<div class="row justify-content-center">
    <div class="col-md-8">
        <div class="card">
            <div class="card-body text-center p-5">
                <h2 class="text-danger mb-4">Subscription Required</h2>
                <p class="mb-4">Your free trial has ended. Please subscribe to continue using ShopManager AI.</p>
                <a href="{{ url_for('subscription') }}" class="btn btn-primary btn-lg">Choose a Plan</a>
            </div>
        </div>
    </div>
</div>
{% endblock %}'''

PROFILE_HTML = '''{% extends "base.html" %}
{% block title %}Profile{% endblock %}
{% block content %}
<h2 class="mb-4">Profile Management</h2>

<div class="row">
    <div class="col-md-8">
        <div class="card">
            <div class="card-body">
                <form method="POST" action="{{ url_for('update_profile') }}">
                    <div class="mb-3">
                        <label class="form-label">Business Name</label>
                        <input type="text" class="form-control" name="business_name" 
                               value="{{ current_user.business_name }}" required>
                    </div>
                    <div class="mb-3">
                        <label class="form-label">Your Name</label>
                        <input type="text" class="form-control" name="name" 
                               value="{{ current_user.name }}" required>
                    </div>
                    <div class="mb-3">
                        <label class="form-label">Email</label>
                        <input type="email" class="form-control" name="email" 
                               value="{{ current_user.email or '' }}">
                    </div>
                    <div class="mb-3">
                        <label class="form-label">Shop Category</label>
                        <select class="form-select" name="shop_category" required>
                            <option value="general" {% if current_user.shop_category == 'general' %}selected{% endif %}>General Store</option>
                            <option value="kirana" {% if current_user.shop_category == 'kirana' %}selected{% endif %}>Kirana Store</option>
                            <option value="medical" {% if current_user.shop_category == 'medical' %}selected{% endif %}>Medical Store</option>
                            <option value="clothing" {% if current_user.shop_category == 'clothing' %}selected{% endif %}>Clothing Store</option>
                            <option value="electronics" {% if current_user.shop_category == 'electronics' %}selected{% endif %}>Electronics Store</option>
                        </select>
                    </div>
                    <button type="submit" class="btn btn-primary">Update Profile</button>
                </form>
            </div>
        </div>
    </div>
    <div class="col-md-4">
        <div class="card">
            <div class="card-body">
                <h5>Business Statistics</h5>
                <p>Products: {{ products_count }}</p>
                <p>Sales: {{ sales_count }}</p>
                <p>Customers: {{ customers_count }}</p>
                <p>Low Stock: {{ low_stock_count }}</p>
            </div>
        </div>
    </div>
</div>
{% endblock %}'''

ERROR_HTML = '''{% extends "base.html" %}
{% block title %}Error{% endblock %}
{% block content %}
<div class="row justify-content-center">
    <div class="col-md-6">
        <div class="card">
            <div class="card-body text-center p-5">
                <h2 class="text-danger">Error</h2>
                <p class="mb-4">{{ error }}</p>
                <a href="{{ url_for('dashboard') }}" class="btn btn-primary">Return to Dashboard</a>
            </div>
        </div>
    </div>
</div>
{% endblock %}'''

# ---------- STATIC FILES CONTENT ----------
CSS_CONTENT = '''
body {
    font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
    background-color: #f8f9fa;
}

.card {
    border: none;
    box-shadow: 0 0.125rem 0.25rem rgba(0, 0, 0, 0.075);
}

.table th {
    border-top: none;
}

.badge {
    font-size: 0.75em;
}
'''

MAIN_JS = '''
// Main JavaScript functionality
document.addEventListener('DOMContentLoaded', function() {
    // Mobile number formatting
    const mobileInputs = document.querySelectorAll('input[type="tel"]');
    mobileInputs.forEach(input => {
        input.addEventListener('input', function(e) {
            let value = e.target.value.replace(/\\D/g, '');
            if (value.length > 10) value = value.substring(0, 10);
            e.target.value = value;
        });
    });
    
    // OTP input formatting
    const otpInput = document.querySelector('input[name="otp"]');
    if (otpInput) {
        otpInput.addEventListener('input', function(e) {
            let value = e.target.value.replace(/\\D/g, '');
            if (value.length > 6) value = value.substring(0, 6);
            e.target.value = value;
        });
    }
});
'''

# ---------- INITIALIZATION ----------
def initialize_app():
    """Initialize the application"""
    create_templates()
    
    with app.app_context():
        db.create_all()
        
        # Create demo admin user
        if not User.query.filter_by(mobile='9999999999').first():
            admin = User(
                mobile='9999999999',
                name='Demo Admin',
                business_name='Demo Store',
                shop_category=ShopCategory.GENERAL,
                trial_start=datetime.now(timezone.utc),
                trial_end=datetime.now(timezone.utc) + timedelta(days=3650),
                is_verified=True
            )
            db.session.add(admin)
            db.session.commit()
            
            subscription = Subscription(
                user_id=admin.id,
                plan='enterprise',
                price=0,
                start_date=datetime.now(timezone.utc),
                end_date=datetime.now(timezone.utc) + timedelta(days=3650),
                status=SubscriptionStatus.ACTIVE
            )
            db.session.add(subscription)
            db.session.commit()
            
            print("✅ Demo admin created: Mobile - 9999999999")

# ---------- MAIN EXECUTION ----------
if __name__ == '__main__':
    initialize_app()
    
    print("🚀 ShopManager AI Started Successfully!")
    print("📍 Access URL: http://localhost:5000")
    print("📱 Demo Login: Mobile - 9999999999 (Use any OTP from console)")
    print("")
    print("🎯 FEATURES:")
    print("✅ AI-powered business insights")
    print("✅ OTP-based mobile login") 
    print("✅ Category-specific layouts")
    print("✅ 7-day free trial")
    print("✅ SMS notifications")
    print("✅ Product & inventory management")
    print("✅ Sales & customer management")
    print("✅ Subscription management")
    print("✅ Responsive design")
    print("")
    print("📊 BUSINESS MODULES:")
    print("• Dashboard with analytics")
    print("• Product catalog & inventory")
    print("• Sales processing & history")
    print("• Customer management")
    print("• AI business insights")
    print("• Subscription plans")
    print("• Profile management")
    print("")
    print("💡 CONSOLE FEATURES:")
    print("• Real-time business insights")
    print("• Low stock alerts")
    print("• Sales analytics")
    print("• Customer purchase history")
    print("• AI recommendations")
    print("")
    
    app.run(debug=True, host='0.0.0.0', port=5000)