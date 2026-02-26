"""
Quick start script to run the complete house price prediction analysis
"""
import subprocess
import sys

def main():
    print("=" * 60)
    print("HOUSE PRICE PREDICTION - COMPLETE ANALYSIS")
    print("=" * 60)
    
    print("\n[1/2] Training models and generating visualizations...")
    print("-" * 60)
    
    try:
        result = subprocess.run([sys.executable, "house_price_prediction.py"], 
                              capture_output=False, text=True)
        if result.returncode == 0:
            print("\n✓ Model training completed successfully!")
            print("✓ Visualizations saved: model_evaluation.png, feature_importance.png")
        else:
            print("\n✗ Model training failed!")
            return
    except Exception as e:
        print(f"\n✗ Error during model training: {e}")
        return
    
    print("\n" + "=" * 60)
    print("[2/2] Launching interactive dashboard...")
    print("-" * 60)
    print("\nDashboard will open at: http://localhost:8050")
    print("Press Ctrl+C to stop the dashboard\n")
    
    try:
        subprocess.run([sys.executable, "dashboard.py"])
    except KeyboardInterrupt:
        print("\n\nDashboard stopped. Goodbye!")
    except Exception as e:
        print(f"\n✗ Error launching dashboard: {e}")

if __name__ == "__main__":
    main()
