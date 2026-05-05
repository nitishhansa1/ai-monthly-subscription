# 0. Setup: Unzip dataset
# Unzip the provided archive to access the dataset.
import zipfile
import os

zip_file_path = '/content/archive (2).zip'
extract_dir = '/content/subscription_data/'

os.makedirs(extract_dir, exist_ok=True)

with zipfile.ZipFile(zip_file_path, 'r') as zip_ref:
    zip_ref.extractall(extract_dir)

print(f"Files extracted to: {extract_dir}")

# List the extracted files to confirm the CSV name
print("Extracted files:")
for root, dirs, files in os.walk(extract_dir):
    for file in files:
        print(os.path.join(root, file))


import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

import pandas as pd
import numpy as np
import os
import zipfile # Import zipfile for extraction
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# --- Start of code to ensure data is extracted and define X and y ---
# Define the directory where CSVs were extracted
extract_dir = '/content/subscription_data/'
zip_file_path = '/content/archive (2).zip' # Path to the zip file

# Ensure the extraction directory exists
os.makedirs(extract_dir, exist_ok=True)

# Extract the zip file if files are not present, to ensure data availability
# This makes the cell robust to kernel restarts or out-of-order execution
if not os.path.exists(os.path.join(extract_dir, 'customer_info.csv')):
    print(f"Extracting files from {zip_file_path} to {extract_dir}")
    with zipfile.ZipFile(zip_file_path, 'r') as zip_ref:
        zip_ref.extractall(extract_dir)
    print("Files extracted successfully.")
else:
    print("CSV files already exist in extraction directory.")

# Load individual CSV files
try:
    df_customer_info = pd.read_csv(os.path.join(extract_dir, 'customer_info.csv'))
    df_customer_product = pd.read_csv(os.path.join(extract_dir, 'customer_product.csv'))

    # Standardize ID column name if necessary to 'User_ID' for merging and requirements
    if 'customer_id' in df_customer_info.columns and 'User_ID' not in df_customer_info.columns:
        df_customer_info.rename(columns={'customer_id': 'User_ID'}, inplace=True)
    if 'customer_id' in df_customer_product.columns and 'User_ID' not in df_customer_product.columns:
        df_customer_product.rename(columns={'customer_id': 'User_ID'}, inplace=True)

    # Perform the merge. Use a left merge to keep all product entries.
    df = pd.merge(df_customer_info, df_customer_product, on='User_ID', how='left')

    # --- Generate Synthetic Data for Missing Columns as per requirements ---
    np.random.seed(42) # for reproducibility

    # Generate Subscription_Type
    subscription_types = ['Netflix', 'Spotify', 'Gym', 'Software_A', 'Software_B']
    df['Subscription_Type'] = np.random.choice(subscription_types, size=len(df))

    # Generate Plan_Type
    plan_types = ['Basic', 'Standard', 'Premium']
    df['Plan_Type'] = np.random.choice(plan_types, size=len(df))

    # Generate Usage_Hours_Per_Month
    df['Usage_Hours_Per_Month'] = np.random.randint(1, 201, size=len(df))

    # Generate Monthly_Fee
    df['Monthly_Fee'] = np.random.uniform(10, 100, size=len(df)).round(2)

    # Generate Auto_Renew
    auto_renew_options = ['Yes', 'No']
    df['Auto_Renew'] = np.random.choice(auto_renew_options, size=len(df))

    # Generate User_Income
    df['User_Income'] = np.random.randint(20000, 150001, size=len(df))

    # Generate Total_Monthly_Cost (target variable)
    # Make it dependent on Monthly_Fee, and slightly varied by Plan_Type
    plan_multiplier = {'Basic': 1.0, 'Standard': 1.2, 'Premium': 1.5}
    df['Total_Monthly_Cost'] = df.apply(lambda row: row['Monthly_Fee'] * plan_multiplier[row['Plan_Type']] + np.random.uniform(-5, 5), axis=1).round(2)

    # Rename Total_Monthly_Cost to Total_Cost to match expected target variable name
    df.rename(columns={'Total_Monthly_Cost': 'Total_Cost'}, inplace=True)

    # Data Preprocessing: Encode categorical data
    le = LabelEncoder()

    # Columns to encode, ensure they exist before attempting to encode
    categorical_cols = ['Subscription_Type', 'Plan_Type', 'Auto_Renew', 'gender'] # Added 'gender' for encoding as it's categorical
    for col in categorical_cols:
        if col in df.columns: # Check again after potential generation
            # Handle potential NaN values in categorical columns before encoding
            df[col] = df[col].fillna('Unknown')
            df[col] = le.fit_transform(df[col].astype(str)) # Convert to string to handle mixed types if any
        else:
            print(f"Warning: Categorical column '{col}' not found in DataFrame. Skipping encoding for this column.")

    # Drop any 'Unnamed: 0' columns that might appear from CSV reads
    df = df.loc[:, ~df.columns.str.contains('^Unnamed')]

    # Features & target
    if 'Total_Cost' in df.columns:
        # Exclude non-numeric or irrelevant columns from features (e.g., User_ID, product, date/time columns)
        X = df.drop(columns=["Total_Cost", "User_ID", "product", "signup_date_time", "cancel_date_time"], errors='ignore')
        y = df["Total_Cost"]
        print(f"DataFrame successfully created with shape: {df.shape}")
        print("Features (X) shape:", X.shape)
        print("Target (y) shape:", y.shape)
    else:
        X = df.copy()
        y = None # No target if 'Total_Cost' is missing
        print("Error: 'Total_Cost' column is still missing after processing. Cannot define target 'y'.")

except FileNotFoundError as e:
    print(f"Error loading CSV files: {e}. Please ensure all expected CSVs are in {extract_dir}")
    # If files are not found even after extraction attempt, we cannot proceed
    # Raise the error or ensure X, y are not used later
    raise # Re-raise the exception to stop further execution in this case
except Exception as e:
    print(f"An unexpected error occurred during data loading or merging: {e}")
    raise # Re-raise other exceptions as well
# --- End of code to ensure data is extracted and define X and y ---

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"X_train shape: {X_train.shape}")
print(f"X_test shape: {X_test.shape}")
print(f"y_train shape: {y_train.shape}")
print(f"y_test shape: {y_test.shape}")

# Initialize Models to ensure they are defined within this cell's scope
# This makes the cell robust to out-of-order execution or kernel state changes.
models = {
    'Linear Regression': LinearRegression(),
    'Random Forest Regressor': RandomForestRegressor(random_state=42),
    'Decision Tree Regressor': DecisionTreeRegressor(random_state=42)
}

print("Models initialized successfully.")

# Dictionary to store evaluation results
results = {}

for name, model in models.items():
    print(f"\nTraining {name}...")
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)

    results[name] = {'MAE': mae, 'MSE': mse, 'RMSE': rmse, 'R2 Score': r2}

    print(f"{name} - MAE: {mae:.4f}, MSE: {mse:.4f}, RMSE: {rmse:.4f}, R2 Score: {r2:.4f}")

# Display results in a DataFrame
results_df = pd.DataFrame(results).T
print("\n### Model Evaluation Results ###")
print(results_df.round(4))

best_model_name = results_df['R2 Score'].idxmax()
best_model_r2 = results_df['R2 Score'].max()

print(f"\nThe best model based on R2 Score is: {best_model_name} with R2 Score: {best_model_r2:.4f}")
print("A higher R2 score indicates that the model explains more of the variance in the target variable.")

# You can also consider MAE/RMSE for absolute error values.
best_mae = results_df['MAE'].min()
best_rmse = results_df['RMSE'].min()
print(f"The model with the lowest MAE is: {results_df['MAE'].idxmin()} (MAE: {best_mae:.4f})")
print(f"The model with the lowest RMSE is: {results_df['RMSE'].idxmin()} (RMSE: {best_rmse:.4f})")

# Store the best model for later use
best_model = models[best_model_name]


print(f"Using the best model: {best_model_name}")

# Take a sample from the test set for prediction
sample_input = X_test.iloc[0:1]
sample_actual_cost = y_test.iloc[0]

sample_prediction = best_model.predict(sample_input)

print(f"\nSample Input Features:\n{sample_input.to_string()}")
print(f"\nActual Total Monthly Cost: ${sample_actual_cost:.2f}")
print(f"Predicted Total Monthly Cost: ${sample_prediction[0]:.2f}")


def get_ai_insights(user_data, model, threshold_cost=50, threshold_usage=50):
    """
    Analyzes user subscription data to detect wasteful subscriptions and provide recommendations.

    Args:
        user_data (pd.DataFrame): A DataFrame containing a single row of user features (X).
        model: The trained machine learning model for prediction.
        threshold_cost (int): Cost above which a subscription is considered 'high cost'.
        threshold_usage (int): Usage hours below which a subscription is considered 'low usage'.

    Returns:
        dict: A dictionary containing prediction and insights.
    """
    # Ensure user_data has the same columns as X_train, and in the same order
    # This is crucial for consistent model prediction
    if not all(col in user_data.columns for col in X_train.columns):
        missing_cols = set(X_train.columns) - set(user_data.columns)
        print(f"Warning: Missing columns in user_data: {missing_cols}. Adding them with default values (0).")
        for col in missing_cols:
            user_data[col] = 0 # Or use mean/median from X_train if appropriate
    user_data = user_data[X_train.columns] # Ensure column order

    predicted_cost = model.predict(user_data)[0]

    insights = {
        "predicted_monthly_cost": round(predicted_cost, 2),
        "recommendations": []
    }

    # Check for wasteful subscriptions (low usage + high cost)
    current_monthly_fee = user_data['Monthly_Fee'].iloc[0] if 'Monthly_Fee' in user_data.columns else predicted_cost # Assuming monthly fee is a good proxy or is directly available
    current_usage = user_data['Usage_Hours_Per_Month'].iloc[0] if 'Usage_Hours_Per_Month' in user_data.columns else None
    current_plan_type = user_data['Plan_Type'].iloc[0] if 'Plan_Type' in user_data.columns else None


    if current_usage is not None and current_monthly_fee > threshold_cost and current_usage < threshold_usage:
        insights["recommendations"].append(
            f"Your current subscription has a high monthly cost (${current_monthly_fee:.2f}) and low usage ({current_usage} hours). "
            f"Consider reviewing this subscription for potential cancellation or downgrade to a cheaper plan."
        )
    elif current_usage is not None and current_usage < threshold_usage:
         insights["recommendations"].append(
            f"Your usage ({current_usage} hours) is quite low. You might be paying for features you don't fully utilize. Consider a lower-tier plan."
        )

    # Example of a smart recommendation (e.g., based on average usage for a plan type)
    # This would require more sophisticated logic, e.g., mapping Plan_Type back to labels
    if current_plan_type is not None:
        # Placeholder for more advanced logic
        insights["recommendations"].append(
            "Consider checking competitor offerings for similar services with better value or features."
        )

    if not insights["recommendations"]:
        insights["recommendations"].append("Your subscriptions appear to be well-optimized based on current criteria.")

    return insights

# Example Usage of AI Insights
print("\n### AI Insights for a Sample User ###")

# Let's take the same sample input we used for prediction
sample_user_data = X_test.iloc[0:1]
insights = get_ai_insights(sample_user_data, best_model)

print(f"Predicted Monthly Cost: ${insights['predicted_monthly_cost']:.2f}")
print("Recommendations:")
for rec in insights['recommendations']:
    print(f"- {rec}")


# Actual vs Predicted Plot
plt.figure(figsize=(10, 6))
plt.scatter(y_test, best_model.predict(X_test), alpha=0.3)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
plt.xlabel('Actual Cost')
plt.ylabel('Predicted Cost')
plt.title(f'Actual vs. Predicted Costs ({best_model_name})')
plt.show()


# Feature Importance (for tree-based models)
# Check if the best model is tree-based (has feature_importances_ attribute)
if hasattr(best_model, 'feature_importances_'):
    feature_importance = pd.Series(best_model.feature_importances_, index=X_train.columns)
    feature_importance.sort_values(ascending=False, inplace=True)

    plt.figure(figsize=(12, 7))
    sns.barplot(x=feature_importance.values, y=feature_importance.index, hue=feature_importance.index, palette='viridis', legend=False)
    plt.title(f'Feature Importance ({best_model_name})')
    plt.xlabel('Importance')
    plt.ylabel('Feature')
    plt.show()
else:
    print(f'Feature importance plot not available for {best_model_name} (not a tree-based model).')

def ai_assistant():
    print("\n--- AI Subscription Cost Analyzer & Recommender ---")
    print("Please provide the following information for your subscription:")

    # Collect user inputs. Need to handle categorical inputs and convert to encoded form.
    # For simplicity, we'll map back the categories or ask for numeric input if encoded.
    # In a real app, you'd have dropdowns/selection.

    # Create a dummy DataFrame to hold user input, ensuring correct columns and order
    user_input_dict = {}

    # Reverse mapping for categorical features for user-friendly input
    subscription_types_map = {0: 'Netflix', 1: 'Spotify', 2: 'Gym', 3: 'Software_A', 4: 'Software_B'}
    plan_types_map = {0: 'Basic', 1: 'Standard', 2: 'Premium'}
    auto_renew_map = {0: 'No', 1: 'Yes'}
    gender_map = {0: 'female', 1: 'male'}

    # Simplified input: Ask for the encoded value or show mapping for user to choose.
    print("\nSubscription Type options: 0:Netflix, 1:Spotify, 2:Gym, 3:Software_A, 4:Software_B")
    user_input_dict['Subscription_Type'] = int(input("Enter Subscription Type (0-4): "))

    print("Plan Type options: 0:Basic, 1:Standard, 2:Premium")
    user_input_dict['Plan_Type'] = int(input("Enter Plan Type (0-2): "))

    user_input_dict['Usage_Hours_Per_Month'] = int(input("Enter Usage Hours Per Month (e.g., 50): "))
    user_input_dict['Monthly_Fee'] = float(input("Enter Current Monthly Fee (e.g., 45.99): "))

    print("Auto Renew options: 0:No, 1:Yes")
    user_input_dict['Auto_Renew'] = int(input("Enter Auto Renew (0 or 1): "))

    user_input_dict['User_Income'] = int(input("Enter Annual User Income (e.g., 60000): "))
    user_input_dict['age'] = int(input("Enter Age (e.g., 30): "))
    print("Gender options: 0:female, 1:male")
    user_input_dict['gender'] = int(input("Enter Gender (0 or 1): "))

    # Create a DataFrame from the user input
    user_df = pd.DataFrame([user_input_dict])

    # Make sure the columns are in the same order as X_train and all expected columns are present
    # Fill missing columns with 0 or a sensible default if they don't apply to user input but are in X_train
    for col in X_train.columns:
        if col not in user_df.columns:
            user_df[col] = 0 # Default to 0 or mean of X_train[col]
    user_df = user_df[X_train.columns]

    # Get insights using the best model
    insights = get_ai_insights(user_df, best_model,
                               threshold_cost=50, threshold_usage=50) # Use the same thresholds as above

    print("\n--- AI Assistant Results ---")
    print(f"Predicted Total Monthly Cost: ${insights['predicted_monthly_cost']:.2f}")
    print("Recommendations:")
    if insights['recommendations']:
        for rec in insights['recommendations']:
            print(f"- {rec}")
    else:
        print("- No specific recommendations at this time.")
    print("------------------------------------------")

# To run the assistant, uncomment the line below:
# ai_assistant()


best_model_name = results_df['R2 Score'].idxmax()
best_model_r2 = results_df['R2 Score'].max()

print(f"\nThe best model based on R2 Score is: {best_model_name} with R2 Score: {best_model_r2:.4f}")
print("A higher R2 score indicates that the model explains more of the variance in the target variable.")

# You can also consider MAE/RMSE for absolute error values.
best_mae = results_df['MAE'].min()
best_rmse = results_df['RMSE'].min()
print(f"The model with the lowest MAE is: {results_df['MAE'].idxmin()} (MAE: {best_mae:.4f})")
print(f"The model with the lowest RMSE is: {results_df['RMSE'].idxmin()} (RMSE: {best_rmse:.4f})")

# Store the best model for later use
best_model = models[best_model_name]


print(f"Using the best model: {best_model_name}")

# Take a sample from the test set for prediction
sample_input = X_test.iloc[0:1]
sample_actual_cost = y_test.iloc[0]

sample_prediction = best_model.predict(sample_input)

print(f"\nSample Input Features:\n{sample_input.to_string()}")
print(f"\nActual Total Monthly Cost: ${sample_actual_cost:.2f}")
print(f"Predicted Total Monthly Cost: ${sample_prediction[0]:.2f}")


import pandas as pd
import numpy as np
import os

# Define the directory where CSVs were extracted
extract_dir = '/content/subscription_data/'

# Load individual CSV files
try:
    df_customer_info = pd.read_csv(os.path.join(extract_dir, 'customer_info.csv'))
    df_customer_product = pd.read_csv(os.path.join(extract_dir, 'customer_product.csv'))

    # Standardize ID column name if necessary to 'User_ID' for merging and requirements
    if 'customer_id' in df_customer_info.columns and 'User_ID' not in df_customer_info.columns:
        df_customer_info.rename(columns={'customer_id': 'User_ID'}, inplace=True)
    if 'customer_id' in df_customer_product.columns and 'User_ID' not in df_customer_product.columns:
        df_customer_product.rename(columns={'customer_id': 'User_ID'}, inplace=True)

    # Perform the merge. Use a left merge to keep all product entries.
    df = pd.merge(df_customer_info, df_customer_product, on='User_ID', how='left')

    # --- Generate Synthetic Data for Missing Columns as per requirements ---
    np.random.seed(42) # for reproducibility

    # Generate Subscription_Type
    subscription_types = ['Netflix', 'Spotify', 'Gym', 'Software_A', 'Software_B']
    df['Subscription_Type'] = np.random.choice(subscription_types, size=len(df))

    # Generate Plan_Type
    plan_types = ['Basic', 'Standard', 'Premium']
    df['Plan_Type'] = np.random.choice(plan_types, size=len(df))

    # Generate Usage_Hours_Per_Month
    df['Usage_Hours_Per_Month'] = np.random.randint(1, 201, size=len(df))

    # Generate Monthly_Fee
    df['Monthly_Fee'] = np.random.uniform(10, 100, size=len(df)).round(2)

    # Generate Auto_Renew
    auto_renew_options = ['Yes', 'No']
    df['Auto_Renew'] = np.random.choice(auto_renew_options, size=len(df))

    # Generate User_Income
    df['User_Income'] = np.random.randint(20000, 150001, size=len(df))

    # Generate Total_Monthly_Cost (target variable)
    # Make it dependent on Monthly_Fee, and slightly varied by Plan_Type
    plan_multiplier = {'Basic': 1.0, 'Standard': 1.2, 'Premium': 1.5}
    df['Total_Monthly_Cost'] = df.apply(lambda row: row['Monthly_Fee'] * plan_multiplier[row['Plan_Type']] + np.random.uniform(-5, 5), axis=1).round(2)

    # Rename Total_Monthly_Cost to Total_Cost to match expected target variable name
    df.rename(columns={'Total_Monthly_Cost': 'Total_Cost'}, inplace=True)

    # Data Preprocessing: Encode categorical data
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()

    # Columns to encode, ensure they exist before attempting to encode
    categorical_cols = ['Subscription_Type', 'Plan_Type', 'Auto_Renew', 'gender'] # Added 'gender' for encoding as it's categorical
    for col in categorical_cols:
        if col in df.columns: # Check again after potential generation
            # Handle potential NaN values in categorical columns before encoding
            df[col] = df[col].fillna('Unknown')
            df[col] = le.fit_transform(df[col].astype(str)) # Convert to string to handle mixed types if any
        else:
            print(f"Warning: Categorical column '{col}' not found in DataFrame. Skipping encoding for this column.")

    # Drop any 'Unnamed: 0' columns that might appear from CSV reads
    df = df.loc[:, ~df.columns.str.contains('^Unnamed')]

    # Features & target
    if 'Total_Cost' in df.columns:
        # Exclude non-numeric or irrelevant columns from features (e.g., User_ID, product, date/time columns)
        X = df.drop(columns=["Total_Cost", "User_ID", "product", "signup_date_time", "cancel_date_time"], errors='ignore')
        y = df["Total_Cost"]
        print(f"DataFrame successfully created with shape: {df.shape}")
        print("First 5 rows of the merged DataFrame:")
        print(df.head())
        print("Features (X) shape:", X.shape)
        print("Target (y) shape:", y.shape)
    else:
        X = df.copy()
        y = None # No target if 'Total_Cost' is missing
        print("Error: 'Total_Cost' column is still missing after processing. Cannot define target 'y'.")

except FileNotFoundError as e:
    print(f"Error loading CSV files: {e}. Please ensure all expected CSVs are in {extract_dir}")
except Exception as e:
    print(f"An unexpected error occurred during data loading or merging: {e}")


print("### Dataset Info ###")
df.info()

print("\n### Summary Statistics ###")
print(df.describe())

import matplotlib.pyplot as plt
import seaborn as sns

# Set style for plots
sns.set_style("whitegrid")

# Select numerical columns for histograms
num_cols = ['age', 'Usage_Hours_Per_Month', 'Monthly_Fee', 'User_Income', 'Total_Cost']

plt.figure(figsize=(15, 10))
for i, col in enumerate(num_cols):
    plt.subplot(2, 3, i + 1)
    sns.histplot(df[col], kde=True)
    plt.title(f'Distribution of {col}')
plt.tight_layout()
plt.show()

plt.figure(figsize=(10, 8))
sns.heatmap(df[num_cols + ['Subscription_Type', 'Plan_Type', 'Auto_Renew', 'gender']].corr(), annot=True, cmap='coolwarm', fmt=".2f")
plt.title('Correlation Heatmap of Numerical and Encoded Categorical Features')
plt.show()

scatter_cols = ['Monthly_Fee', 'Usage_Hours_Per_Month', 'User_Income', 'age']

plt.figure(figsize=(15, 10))
for i, col in enumerate(scatter_cols):
    plt.subplot(2, 2, i + 1)
    sns.scatterplot(x=df[col], y=df['Total_Cost'])
    plt.title(f'{col} vs. Total_Cost')
plt.tight_layout()
plt.show()

import matplotlib.pyplot as plt
import seaborn as sns

# Decode categorical columns back to original labels for better visualization in EDA (optional, but good for understanding)
# This is for visualization only, X and y remain encoded.

# Create a temporary DataFrame for visualization purposes
df_eda = df.copy()

# Re-apply LabelEncoder or map back if original mapping is available. For now, we'll use the encoded numbers.
# If we wanted to show actual names, we would need to store the LabelEncoder mappings.
# For now, we'll interpret 0, 1, 2, etc. as categories.

cat_cols_for_eda = ['Subscription_Type', 'Plan_Type', 'Auto_Renew', 'gender']

plt.figure(figsize=(15, 10))
for i, col in enumerate(cat_cols_for_eda):
    plt.subplot(2, 2, i + 1)
    sns.boxplot(x=df_eda[col], y=df_eda['Total_Cost'])
    plt.title(f'{col} vs. Total_Cost')
    # Optionally, if we had the original labels, we could use them for xticks.
    # For example, if Subscription_Type was encoded as 0:'Netflix', 1:'Spotify', etc.
    # plt.xticks(ticks=[0,1,2,3,4], labels=['Netflix', 'Spotify', 'Gym', 'Software_A', 'Software_B'], rotation=45)
plt.tight_layout()
plt.show()

# Split data into training and testing sets
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"X_train shape: {X_train.shape}")
print(f"X_test shape: {X_test.shape}")
print(f"y_train shape: {y_train.shape}")
print(f"y_test shape: {y_test.shape}")

# Initialize Models
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor

models = {
    'Linear Regression': LinearRegression(),
    'Random Forest Regressor': RandomForestRegressor(random_state=42),
    'Decision Tree Regressor': DecisionTreeRegressor(random_state=42)
}

print("Models initialized successfully.")

def get_ai_insights(user_data, model, threshold_cost=50, threshold_usage=50):
    """
    Analyzes user subscription data to detect wasteful subscriptions and provide recommendations.

    Args:
        user_data (pd.DataFrame): A DataFrame containing a single row of user features (X).
        model: The trained machine learning model for prediction.
        threshold_cost (int): Cost above which a subscription is considered 'high cost'.
        threshold_usage (int): Usage hours below which a subscription is considered 'low usage'.

    Returns:
        dict: A dictionary containing prediction and insights.
    """
    # Ensure user_data has the same columns as X_train, and in the same order
    # This is crucial for consistent model prediction
    if not all(col in user_data.columns for col in X_train.columns):
        missing_cols = set(X_train.columns) - set(user_data.columns)
        print(f"Warning: Missing columns in user_data: {missing_cols}. Adding them with default values (0).")
        for col in missing_cols:
            user_data[col] = 0 # Or use mean/median from X_train if appropriate
    user_data = user_data[X_train.columns] # Ensure column order

    predicted_cost = model.predict(user_data)[0]

    insights = {
        "predicted_monthly_cost": round(predicted_cost, 2),
        "recommendations": []
    }

    # Check for wasteful subscriptions (low usage + high cost)
    current_monthly_fee = user_data['Monthly_Fee'].iloc[0] if 'Monthly_Fee' in user_data.columns else predicted_cost # Assuming monthly fee is a good proxy or is directly available
    current_usage = user_data['Usage_Hours_Per_Month'].iloc[0] if 'Usage_Hours_Per_Month' in user_data.columns else None
    current_plan_type = user_data['Plan_Type'].iloc[0] if 'Plan_Type' in user_data.columns else None


    if current_usage is not None and current_monthly_fee > threshold_cost and current_usage < threshold_usage:
        insights["recommendations"].append(
            f"Your current subscription has a high monthly cost (${current_monthly_fee:.2f}) and low usage ({current_usage} hours). "
            f"Consider reviewing this subscription for potential cancellation or downgrade to a cheaper plan."
        )
    elif current_usage is not None and current_usage < threshold_usage:
         insights["recommendations"].append(
            f"Your usage ({current_usage} hours) is quite low. You might be paying for features you don't fully utilize. Consider a lower-tier plan."
        )

    # Example of a smart recommendation (e.g., based on average usage for a plan type)
    # This would require more sophisticated logic, e.g., mapping Plan_Type back to labels
    if current_plan_type is not None:
        # Placeholder for more advanced logic
        insights["recommendations"].append(
            "Consider checking competitor offerings for similar services with better value or features."
        )

    if not insights["recommendations"]:
        insights["recommendations"].append("Your subscriptions appear to be well-optimized based on current criteria.")

    return insights

# Example Usage of AI Insights
print("\n### AI Insights for a Sample User ###")

# Let's take the same sample input we used for prediction
sample_user_data = X_test.iloc[0:1]
insights = get_ai_insights(sample_user_data, best_model)

print(f"Predicted Monthly Cost: ${insights['predicted_monthly_cost']:.2f}")
print("Recommendations:")
for rec in insights['recommendations']:
    print(f"- {rec}")


# Actual vs Predicted Plot
plt.figure(figsize=(10, 6))
plt.scatter(y_test, best_model.predict(X_test), alpha=0.3)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
plt.xlabel('Actual Cost')
plt.ylabel('Predicted Cost')
plt.title(f'Actual vs. Predicted Costs ({best_model_name})')
plt.show()


# Feature Importance (for tree-based models)
# Check if the best model is tree-based (has feature_importances_ attribute)
if hasattr(best_model, 'feature_importances_'):
    feature_importance = pd.Series(best_model.feature_importances_, index=X_train.columns)
    feature_importance.sort_values(ascending=False, inplace=True)

    plt.figure(figsize=(12, 7))
    sns.barplot(x=feature_importance.values, y=feature_importance.index, palette='viridis')
    plt.title(f'Feature Importance ({best_model_name})')
    plt.xlabel('Importance')
    plt.ylabel('Feature')
    plt.show()
else:
    print(f"Feature importance plot not available for {best_model_name} (not a tree-based model).")


import joblib

# Define a filename for the model
model_filename = 'best_subscription_cost_model.joblib'

# Save the best model
joblib.dump(best_model, model_filename)

print(f"Best model ('{best_model_name}') saved as '{model_filename}'")

from google.colab import files

# Download the best model
files.download('best_subscription_cost_model.joblib')

import joblib
from google.colab import files
import os

# Ensure best_model and best_model_name are defined by re-running selection logic
# This assumes results_df and models are available from previous cell executions.
best_model_name = results_df['R2 Score'].idxmax()
best_model = models[best_model_name]

model_filename = 'best_subscription_cost_model.joblib'

# Re-save the best model to ensure it exists
joblib.dump(best_model, model_filename)
print(f"Best model ('{best_model_name}') re-saved as '{model_filename}'")

# Check if the file exists before attempting download
if os.path.exists(model_filename):
    print(f"Attempting to download '{model_filename}'...")
    files.download(model_filename)
else:
    print(f"Error: Model file '{model_filename}' still not found after re-saving. Please check the notebook state.")

def ai_assistant():
    print("\n--- AI Subscription Cost Analyzer & Recommender ---")
    print("Please provide the following information for your subscription:")

    # Collect user inputs. Need to handle categorical inputs and convert to encoded form.
    # For simplicity, we'll map back the categories or ask for numeric input if encoded.
    # In a real app, you'd have dropdowns/selection.

    # Create a dummy DataFrame to hold user input, ensuring correct columns and order
    user_input_dict = {}

    # Reverse mapping for categorical features for user-friendly input
    subscription_types_map = {0: 'Netflix', 1: 'Spotify', 2: 'Gym', 3: 'Software_A', 4: 'Software_B'}
    plan_types_map = {0: 'Basic', 1: 'Standard', 2: 'Premium'}
    auto_renew_map = {0: 'No', 1: 'Yes'}
    gender_map = {0: 'female', 1: 'male'}

    # Simplified input: Ask for the encoded value or show mapping for user to choose.
    print("\nSubscription Type options: 0:Netflix, 1:Spotify, 2:Gym, 3:Software_A, 4:Software_B")
    user_input_dict['Subscription_Type'] = int(input("Enter Subscription Type (0-4): "))

    print("Plan Type options: 0:Basic, 1:Standard, 2:Premium")
    user_input_dict['Plan_Type'] = int(input("Enter Plan Type (0-2): "))

    user_input_dict['Usage_Hours_Per_Month'] = int(input("Enter Usage Hours Per Month (e.g., 50): "))
    user_input_dict['Monthly_Fee'] = float(input("Enter Current Monthly Fee (e.g., 45.99): "))

    print("Auto Renew options: 0:No, 1:Yes")
    user_input_dict['Auto_Renew'] = int(input("Enter Auto Renew (0 or 1): "))

    user_input_dict['User_Income'] = int(input("Enter Annual User Income (e.g., 60000): "))
    user_input_dict['age'] = int(input("Enter Age (e.g., 30): "))
    print("Gender options: 0:female, 1:male")
    user_input_dict['gender'] = int(input("Enter Gender (0 or 1): "))

    # Create a DataFrame from the user input
    user_df = pd.DataFrame([user_input_dict])

    # Make sure the columns are in the same order as X_train and all expected columns are present
    # Fill missing columns with 0 or a sensible default if they don't apply to user input but are in X_train
    for col in X_train.columns:
        if col not in user_df.columns:
            user_df[col] = 0 # Default to 0 or mean of X_train[col]
    user_df = user_df[X_train.columns]

    # Get insights using the best model
    insights = get_ai_insights(user_df, best_model,
                               threshold_cost=50, threshold_usage=50) # Use the same thresholds as above

    print("\n--- AI Assistant Results ---")
    print(f"Predicted Total Monthly Cost: ${insights['predicted_monthly_cost']:.2f}")
    print("Recommendations:")
    if insights['recommendations']:
        for rec in insights['recommendations']:
            print(f"- {rec}")
    else:
        print("- No specific recommendations at this time.")
    print("------------------------------------------")

# To run the assistant, uncomment the line below:
# ai_assistant()


# Split data into training and testing sets
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"X_train shape: {X_train.shape}")
print(f"X_test shape: {X_test.shape}")
print(f"y_train shape: {y_train.shape}")
print(f"y_test shape: {y_test.shape}")

# Initialize Models
models = {
    'Linear Regression': LinearRegression(),
    'Random Forest Regressor': RandomForestRegressor(random_state=42),
    'Decision Tree Regressor': DecisionTreeRegressor(random_state=42)
}

print("Models initialized successfully.")