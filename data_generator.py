"""Generate realistic sample data for the analytics platform."""
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

def generate_sales_data(days=365, seed=42):
    np.random.seed(seed)
    start_date = datetime.now() - timedelta(days=days)
    dates = [start_date + timedelta(days=i) for i in range(days)]
    
    # Base trend + seasonality + noise
    trend = np.linspace(1000, 1800, days)
    seasonality = 300 * np.sin(2 * np.pi * np.arange(days) / 365)
    weekly_pattern = np.array([200 if d.weekday() < 5 else -100 for d in dates])
    noise = np.random.normal(0, 150, days)
    
    revenue = trend + seasonality + weekly_pattern + noise
    
    # Generate transactions
    transactions = []
    for i, date in enumerate(dates):
        n_transactions = max(1, int(revenue[i] / (np.random.uniform(40, 80))))
        for _ in range(n_transactions):
            transactions.append({
                'date': date,
                'customer_id': np.random.randint(1, 501),
                'product_category': np.random.choice(['Electronics', 'Clothing', 'Food', 'Home', 'Sports']),
                'amount': np.random.uniform(20, 500),
                'quantity': np.random.randint(1, 6)
            })
    
    df = pd.DataFrame(transactions)
    df['date'] = pd.to_datetime(df['date'])
    return df

def generate_customer_data(n_customers=500, seed=42):
    np.random.seed(seed)
    segments = ['Premium', 'Regular', 'Occasional', 'New']
    segment_weights = [0.15, 0.40, 0.30, 0.15]
    
    customers = []
    for i in range(1, n_customers + 1):
        signup_days_ago = np.random.randint(1, 730)
        signup_date = datetime.now() - timedelta(days=signup_days_ago)
        total_purchases = np.random.randint(1, 50)
        lifetime_value = np.random.uniform(200, 15000)
        avg_order_value = lifetime_value / max(1, total_purchases)
        churn_prob = np.random.uniform(0.05, 0.4)
        
        customers.append({
            'customer_id': i,
            'name': f'Customer {i}',
            'segment': np.random.choice(segments, p=segment_weights),
            'signup_date': signup_date,
            'total_purchases': total_purchases,
            'lifetime_value': round(lifetime_value, 2),
            'avg_order_value': round(avg_order_value, 2),
            'last_purchase_date': datetime.now() - timedelta(days=np.random.randint(1, 90)),
            'churn_probability': round(churn_prob, 3),
            'city': np.random.choice(['New York', 'Los Angeles', 'Chicago', 'Houston', 'Phoenix']),
            'age_group': np.random.choice(['18-24', '25-34', '35-44', '45-54', '55+'])
        })
    
    return pd.DataFrame(customers)

def generate_funnel_data(seed=42):
    np.random.seed(seed)
    stages = ['Website Visit', 'Product View', 'Add to Cart', 'Checkout Started', 'Purchase Complete']
    counts = [45000, 28000, 12000, 7500, 4200]
    
    return pd.DataFrame({
        'stage': stages,
        'users': counts,
        'conversion_rate': [100.0, round(28000/45000*100, 1), round(12000/45000*100, 1), 
                           round(7500/45000*100, 1), round(4200/45000*100, 1)]
    })

if __name__ == '__main__':
    # Test data generation
    sales = generate_sales_data()
    print(f"Sales data: {len(sales)} records")
    print(sales.head())
    
    customers = generate_customer_data()
    print(f"\nCustomer data: {len(customers)} records")
    print(customers.head())
    
    funnel = generate_funnel_data()
    print(f"\nFunnel data: {len(funnel)} stages")
    print(funnel)
