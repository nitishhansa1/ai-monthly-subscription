from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import joblib
import pandas as pd
import os

app = FastAPI(title="Subscription Cost Analyzer API", version="1.0.0")

# Allow all origins for the frontend to connect
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Model configuration
MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)))
MODEL_FILENAME = "best_subscription_cost_model.joblib"
MODEL_PATH = os.path.join(MODEL_DIR, MODEL_FILENAME)
MODEL_URL = os.environ.get("MODEL_URL", None)

# Try loading the model on startup
model = None

@app.on_event("startup")
def load_model():
    global model
    try:
        # If MODEL_URL is set (e.g., on Render), download the model first
        if MODEL_URL and not os.path.exists(MODEL_PATH):
            print(f"Downloading model from {MODEL_URL}...")
            import urllib.request
            os.makedirs(MODEL_DIR, exist_ok=True)
            urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
            print("Model downloaded successfully.")

        print(f"Loading model from {MODEL_PATH}...")
        model = joblib.load(MODEL_PATH)
        print("Model loaded successfully.")
    except Exception as e:
        print(f"Failed to load model: {e}")

class SubscriptionData(BaseModel):
    Subscription_Type: int = Field(..., description="0:Netflix, 1:Spotify, 2:Gym, 3:Software_A, 4:Software_B")
    Plan_Type: int = Field(..., description="0:Basic, 1:Standard, 2:Premium")
    Usage_Hours_Per_Month: int = Field(..., description="Usage Hours Per Month")
    Monthly_Fee: float = Field(..., description="Current Monthly Fee")
    Auto_Renew: int = Field(..., description="0:No, 1:Yes")
    User_Income: int = Field(..., description="Annual User Income")
    age: int = Field(..., description="User age")
    gender: int = Field(..., description="0:female, 1:male")

def get_ai_insights(user_data, model, threshold_cost=50, threshold_usage=50):
    predicted_cost = model.predict(user_data)[0]

    insights = {
        "predicted_monthly_cost": round(predicted_cost, 2),
        "recommendations": []
    }

    current_monthly_fee = user_data['Monthly_Fee'].iloc[0]
    current_usage = user_data['Usage_Hours_Per_Month'].iloc[0]

    if current_monthly_fee > threshold_cost and current_usage < threshold_usage:
        insights["recommendations"].append(
            f"Your current subscription has a high monthly cost (${current_monthly_fee:.2f}) and low usage ({current_usage} hours). "
            f"Consider reviewing this subscription for potential cancellation or downgrade to a cheaper plan."
        )
    elif current_usage < threshold_usage:
         insights["recommendations"].append(
            f"Your usage ({current_usage} hours) is quite low. You might be paying for features you don't fully utilize. Consider a lower-tier plan."
        )

    if not insights["recommendations"]:
        insights["recommendations"].append("Your subscriptions appear to be well-optimized based on current criteria.")

    return insights

@app.post("/predict")
async def predict_subscription_cost(data: SubscriptionData):
    if model is None:
        raise HTTPException(status_code=503, detail="Model is currently unavailable or failed to load.")
    
    try:
        # Convert Pydantic model to DataFrame
        user_df = pd.DataFrame([data.dict()])
        
        # Ensure correct column order as expected by model
        expected_columns = [
            'age', 'gender', 'Subscription_Type', 'Monthly_Fee', 
            'Usage_Hours_Per_Month', 'Plan_Type', 'Auto_Renew', 'User_Income'
        ]
        
        # We don't have the exact X_train.columns order saved in the notebook cell,
        # but Random Forest usually requires columns in the same order as training.
        # Let's hope the order matches how they were defined, or we can just use the dict order.
        # Actually in the notebook: categorical_cols = ['Subscription_Type', 'Plan_Type', 'Auto_Renew', 'gender']
        # The exact order from X_train was: the order of columns after merge and generation.
        # Let's read df columns from notebook logic:
        # User_ID (dropped), age, gender (from customer_info)
        # product (dropped), signup_date_time, cancel_date_time (dropped)
        # Subscription_Type, Plan_Type, Usage_Hours_Per_Month, Monthly_Fee, Auto_Renew, User_Income
        # So order: age, gender, Subscription_Type, Plan_Type, Usage_Hours_Per_Month, Monthly_Fee, Auto_Renew, User_Income
        # Let's ensure this order
        ordered_cols = ['age', 'gender', 'Subscription_Type', 'Plan_Type', 'Usage_Hours_Per_Month', 'Monthly_Fee', 'Auto_Renew', 'User_Income']
        
        # If the model complains about feature names, it might be using the names.
        user_df = user_df[ordered_cols]
        
        insights = get_ai_insights(user_df, model)
        return insights
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
async def health_check():
    return {"status": "ok", "model_loaded": model is not None}
