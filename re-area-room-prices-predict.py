# Import necessary libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import seaborn as sns

# Set style for better plots
plt.style.use('default')
sns.set_palette("husl")


# Load and explore the data
def load_data():
    # Read the data from file
    data = pd.read_csv('house-prices-data1.txt', header=None,
                       names=['Size', 'Bedrooms', 'Price'])

    # Display basic information about the data
    print("=== Data Overview ===")
    print(f"Data shape: {data.shape}")
    print(f"Number of samples: {data.shape[0]}")
    print(f"Number of features: {data.shape[1]}")

    print("\n=== First 5 rows ===")
    print(data.head())

    print("\n=== Data Information ===")
    print(data.info())

    print("\n=== Statistical Summary ===")
    print(data.describe())

    return data


# Load the data
house_data = load_data()


# Data Visualization
def visualize_data(data):
    print("\n=== Data Visualization ===")

    # Create subplots for different visualizations
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))

    # Plot 1: Price vs Size
    axes[0, 0].scatter(data['Size'], data['Price'], alpha=0.6, color='red')
    axes[0, 0].set_xlabel('House Size (sqft)')
    axes[0, 0].set_ylabel('Price ($)')
    axes[0, 0].set_title('House Price vs Size')
    axes[0, 0].grid(True, alpha=0.3)

    # Plot 2: Price vs Bedrooms
    axes[0, 1].scatter(data['Bedrooms'], data['Price'], alpha=0.6, color='green')
    axes[0, 1].set_xlabel('Number of Bedrooms')
    axes[0, 1].set_ylabel('Price ($)')
    axes[0, 1].set_title('House Price vs Bedrooms')
    axes[0, 1].grid(True, alpha=0.3)

    # Plot 3: Distribution of Prices
    axes[1, 0].hist(data['Price'], bins=15, color='orange', alpha=0.7, edgecolor='black')
    axes[1, 0].set_xlabel('Price ($)')
    axes[1, 0].set_ylabel('Frequency')
    axes[1, 0].set_title('Distribution of House Prices')
    axes[1, 0].grid(True, alpha=0.3)

    # Plot 4: Correlation Heatmap
    correlation = data.corr()
    sns.heatmap(correlation, annot=True, cmap='coolwarm', fmt='.3f', ax=axes[1, 1])
    axes[1, 1].set_title('Feature Correlation Heatmap')

    plt.tight_layout()
    plt.show()

    # Print correlation values
    print("\nCorrelation with Price:")
    print(f"Size: {data['Size'].corr(data['Price']):.3f}")
    print(f"Bedrooms: {data['Bedrooms'].corr(data['Price']):.3f}")


# Visualize the data
visualize_data(house_data)


# Prepare data for machine learning
def prepare_data(data):
    print("\n=== Data Preparation ===")

    # Separate features (X) and target variable (y)
    X = data[['Size', 'Bedrooms']]  # Features
    y = data['Price']  # Target variable

    print("Features (X) shape:", X.shape)
    print("Target (y) shape:", y.shape)
    print("\nFeature names:", X.columns.tolist())

    # Split data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    print(f"\nTraining set size: {X_train.shape[0]} samples")
    print(f"Testing set size: {X_test.shape[0]} samples")
    print(f"Train/Test split: {X_train.shape[0] / len(data) * 100:.1f}% / {X_test.shape[0] / len(data) * 100:.1f}%")

    return X_train, X_test, y_train, y_test


# Prepare the data
X_train, X_test, y_train, y_test = prepare_data(house_data)


# Create and train the linear regression model
def train_linear_regression(X_train, y_train):
    print("\n=== Model Training ===")

    # Create Linear Regression model
    model = LinearRegression()

    # Train the model on training data
    model.fit(X_train, y_train)

    # Display model parameters
    print("Model trained successfully!")
    print(f"Intercept (bias): ${model.intercept_:.2f}")
    print("Feature coefficients:")
    for feature, coef in zip(X_train.columns, model.coef_):
        print(f"  {feature}: {coef:.2f}")

    # Interpret the coefficients
    print("\n=== Coefficient Interpretation ===")
    print(f"- Each additional square foot increases price by ${model.coef_[0]:.2f}")
    print(f"- Each additional bedroom changes price by ${model.coef_[1]:.2f}")
    print(f"- Base price (when Size=0 and Bedrooms=0): ${model.intercept_:.2f}")

    return model


# Train the model
price_model = train_linear_regression(X_train, y_train)


# Evaluate the model performance
def evaluate_model(model, X_test, y_test):
    print("\n=== Model Evaluation ===")

    # Make predictions on test set
    y_pred = model.predict(X_test)

    # Calculate evaluation metrics
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)

    # Display evaluation results
    print("Model Performance Metrics:")
    print(f"Mean Squared Error (MSE): ${mse:,.2f}")
    print(f"Root Mean Squared Error (RMSE): ${rmse:,.2f}")
    print(f"R-squared (R²) Score: {r2:.4f}")

    # Interpret R-squared
    print(f"\nR² Interpretation:")
    print(f"The model explains {r2 * 100:.1f}% of the variance in house prices")

    # Compare predictions with actual values
    comparison_df = pd.DataFrame({
        'Actual_Price': y_test.values,
        'Predicted_Price': y_pred,
        'Difference': y_test.values - y_pred
    })

    print(f"\nPrediction vs Actual (first 5 test samples):")
    print(comparison_df.head().round(2))

    print(f"\nAverage prediction error: ${comparison_df['Difference'].abs().mean():.2f}")

    return y_pred, rmse, r2


# Evaluate the model
y_pred, rmse, r2 = evaluate_model(price_model, X_test, y_test)


# Visualize the prediction results
def plot_predictions(y_test, y_pred, r2, rmse):
    print("\n=== Prediction Visualization ===")

    # Create figure with subplots
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    # Plot 1: Actual vs Predicted prices
    axes[0].scatter(y_test, y_pred, alpha=0.7, color='blue')
    axes[0].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()],
                 'r--', lw=2, label='Perfect Prediction')
    axes[0].set_xlabel('Actual Price ($)')
    axes[0].set_ylabel('Predicted Price ($)')
    axes[0].set_title('Actual vs Predicted House Prices')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Add performance metrics to the plot
    axes[0].text(0.05, 0.95, f'R² = {r2:.4f}\nRMSE = ${rmse:,.0f}',
                 transform=axes[0].transAxes, fontsize=12,
                 verticalalignment='top',
                 bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    # Plot 2: Prediction errors
    errors = y_test - y_pred
    axes[1].hist(errors, bins=15, color='orange', alpha=0.7, edgecolor='black')
    axes[1].axvline(x=0, color='red', linestyle='--', linewidth=2, label='Zero Error')
    axes[1].set_xlabel('Prediction Error ($)')
    axes[1].set_ylabel('Frequency')
    axes[1].set_title('Distribution of Prediction Errors')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    # Add error statistics to the plot
    mean_error = errors.mean()
    std_error = errors.std()
    axes[1].text(0.05, 0.95, f'Mean Error: ${mean_error:,.0f}\nStd Error: ${std_error:,.0f}',
                 transform=axes[1].transAxes, fontsize=12,
                 verticalalignment='top',
                 bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    plt.tight_layout()
    plt.show()

    # Print error analysis
    print("Error Analysis:")
    print(f"Mean Prediction Error: ${mean_error:,.2f}")
    print(f"Standard Deviation of Errors: ${std_error:,.2f}")
    print(f"Maximum Overestimation: ${errors.min():,.2f}")
    print(f"Maximum Underestimation: ${errors.max():,.2f}")


# Create visualization plots
plot_predictions(y_test, y_pred, r2, rmse)


# Make predictions on new houses
def predict_new_houses(model):
    print("\n=== New House Price Predictions ===")

    # Create sample new houses for prediction
    new_houses = pd.DataFrame({
        'Size': [1200, 1800, 2400, 3000, 3500],
        'Bedrooms': [2, 3, 3, 4, 4]
    })

    # Make predictions
    predictions = model.predict(new_houses)
    new_houses['Predicted_Price'] = predictions

    # Display results in a formatted table
    print("Price predictions for new houses:")
    print("=" * 50)
    for i, (_, house) in enumerate(new_houses.iterrows(), 1):
        print(f"House {i}: {house['Size']} sqft, {house['Bedrooms']} bedrooms")
        print(f"  → Predicted Price: ${house['Predicted_Price']:,.2f}")
        print("-" * 30)

    return new_houses


# Create visualization for new predictions
def plot_new_predictions(new_houses):
    plt.figure(figsize=(12, 6))

    # Plot 1: Price vs Size for new houses
    plt.subplot(1, 2, 1)
    colors = ['green', 'blue', 'orange', 'red', 'purple']
    for i, (_, house) in enumerate(new_houses.iterrows()):
        plt.scatter(house['Size'], house['Predicted_Price'],
                    color=colors[i], s=100, label=f'{house["Bedrooms"]} bed')
        plt.text(house['Size'], house['Predicted_Price'] + 10000,
                 f'${house["Predicted_Price"]:,.0f}',
                 ha='center', fontsize=9)

    plt.xlabel('House Size (sqft)')
    plt.ylabel('Predicted Price ($)')
    plt.title('Predicted Prices for New Houses')
    plt.legend(title='Bedrooms')
    plt.grid(True, alpha=0.3)

    # Plot 2: Bar chart of predicted prices
    plt.subplot(1, 2, 2)
    bars = plt.bar(range(len(new_houses)), new_houses['Predicted_Price'],
                   color=colors, alpha=0.7)
    plt.xlabel('House Number')
    plt.ylabel('Predicted Price ($)')
    plt.title('Predicted Prices Comparison')
    plt.xticks(range(len(new_houses)), [f'House {i + 1}' for i in range(len(new_houses))])

    # Add price labels on bars
    for bar, price in zip(bars, new_houses['Predicted_Price']):
        plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 5000,
                 f'${price:,.0f}', ha='center', va='bottom', fontsize=10)

    plt.tight_layout()
    plt.show()


# Make predictions and visualize
new_houses_df = predict_new_houses(price_model)
plot_new_predictions(new_houses_df)


# Model Summary and Insights
def model_summary(model, X_train, r2, rmse, house_data):
    print("\n" + "=" * 60)
    print("HOUSE PRICE PREDICTION MODEL - FINAL SUMMARY")
    print("=" * 60)

    # Model performance summary
    print("\n📊 MODEL PERFORMANCE:")
    print(f"   • R-squared (R²): {r2:.4f} → Model explains {r2 * 100:.1f}% of price variance")
    print(f"   • Root Mean Squared Error: ${rmse:,.0f}")
    print(f"   • Training samples: {X_train.shape[0]} houses")
    print(f"   • Features used: {list(X_train.columns)}")

    # Model equation
    print(f"\n🧮 PREDICTION EQUATION:")
    print(f"   Price = {model.intercept_:.2f} + ({model.coef_[0]:.2f} × Size) + ({model.coef_[1]:.2f} × Bedrooms)")

    # Key insights
    print(f"\n💡 KEY INSIGHTS:")
    print(
        f"   • House size has {'strong' if house_data['Size'].corr(house_data['Price']) > 0.7 else 'moderate'} correlation with price")
    print(f"   • Each additional square foot adds ${model.coef_[0]:.2f} to home value")
    print(
        f"   • Bedroom count has {'strong' if house_data['Bedrooms'].corr(house_data['Price']) > 0.7 else 'moderate'} impact on price")
    print(f"   • Average house price in dataset: ${house_data['Price'].mean():,.0f}")

    # Recommendations for improvement
    print(f"\n🚀 POTENTIAL IMPROVEMENTS:")
    print("   • Add more features (location, age, bathrooms, etc.)")
    print("   • Collect more training data")
    print("   • Try polynomial features for non-linear relationships")
    print("   • Consider other algorithms (Random Forest, Gradient Boosting)")

    print(f"\n✅ MODEL READY FOR USE!")
    print("=" * 60)


# Display final summary
model_summary(price_model, X_train, r2, rmse, house_data)


# Save the model for future use (optional)
def save_model(model, filename='house_price_predictor.pkl'):
    import joblib
    joblib.dump(model, filename)
    print(f"\n💾 Model saved as '{filename}' for future predictions!")

# Uncomment the line below to save the model
# save_model(price_model)