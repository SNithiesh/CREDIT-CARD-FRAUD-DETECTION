"""
main.py — CLI runner for the Credit Card Fraud Detection pipeline.

Usage:
    python main.py
    python main.py --train fraudTrain.csv --test fraudTest.csv
"""

import argparse
import matplotlib
matplotlib.use('Agg')  # non-interactive backend for CLI
import os
import joblib

from modules.data_loader import load_data
from modules.preprocessor import clean
from modules.feature_engineer import engineer_features, get_X_y, scale_features
from modules.model_trainer import get_models, train_all
from modules.evaluator import evaluate_model, compare_models, plot_roc_curves, plot_feature_importance


def main(train_path: str, test_path: str) -> None:
    # 1. Load
    print("\n[1/5] Loading data...")
    train_df, test_df = load_data(train_path, test_path)

    # 2. Preprocess
    print("\n[2/5] Preprocessing...")
    train_clean = clean(train_df)
    test_clean  = clean(test_df)

    # 3. Feature engineering
    print("\n[3/5] Engineering features...")
    train_fe = engineer_features(train_clean)
    test_fe  = engineer_features(test_clean)

    X_train, y_train = get_X_y(train_fe)
    X_test,  y_test  = get_X_y(test_fe)
    X_train_scaled, X_test_scaled, scaler = scale_features(X_train, X_test)

    # 4. Train
    print("\n[4/5] Training models...")
    fitted_models = train_all(get_models(), X_train_scaled, X_train, y_train)

    # 5. Evaluate
    print("\n[5/5] Evaluating models...")
    X_tests = {
        'Logistic Regression': X_test_scaled,
        'Decision Tree':       X_test,
        'Random Forest':       X_test,
    }

    results = {}
    for name, model in fitted_models.items():
        results[name] = evaluate_model(name, model, X_tests[name], y_test)

    # Summary table
    print("\n" + "="*55)
    print(f"{'Model':<22} {'Precision':>9} {'Recall':>7} {'F1':>7} {'ROC-AUC':>9}")
    print("-"*55)
    for name, m in results.items():
        print(f"{name:<22} {m['precision']:>9.4f} {m['recall']:>7.4f} {m['f1']:>7.4f} {m['roc_auc']:>9.4f}")
    print("="*55)

    best = max(results, key=lambda n: results[n]['roc_auc'])
    print(f"\nBest model: {best} (ROC-AUC = {results[best]['roc_auc']:.4f})")

    # 6. Save Artifacts for Dashboard
    print("\n[6/5] Saving artifacts for dashboard...")
    if not os.path.exists('models'):
        os.makedirs('models')
    
    artifact_data = {
        'models': fitted_models,
        'results': results,
        'scaler': scaler,
        'feature_names': list(X_train.columns),
        'train_stats': {
            'n_train': len(train_df),
            'n_test': len(test_df),
            'fraud_rate_train': train_df['is_fraud'].mean(),
            'fraud_rate_test': test_df['is_fraud'].mean()
        }
    }
    joblib.dump(artifact_data, 'models/artifacts.joblib')
    print("Done! Artifacts saved to 'models/artifacts.joblib'")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Credit Card Fraud Detection Pipeline')
    parser.add_argument('--train', default='fraudTrain.csv', help='Path to training CSV')
    parser.add_argument('--test',  default='fraudTest.csv',  help='Path to test CSV')
    args = parser.parse_args()
    main(args.train, args.test)
