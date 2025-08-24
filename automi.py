import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.feature_selection import SelectKBest, f_classif, RFE
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report
from sklearn.datasets import load_iris, load_wine, load_breast_cancer
import optuna
from optuna.samplers import TPESampler
import warnings
warnings.filterwarnings("ignore")


class AutoMLPipeline:
    def __init__(self, task_type='classification'): 
        
        self.task_type = task_type
        self.scaler = StandardScaler()
        self.best_model = None
        self.best_params = None
        self.best_score = 0
        self.selected_features = None
        self.feature_names = None
        self.label_encoder = LabelEncoder()
        self.models = {
            'RandomForest': RandomForestClassifier,
            'LogisticRegression': LogisticRegression,
            'SVM': SVC
        }
        self.model_params = {
            'RandomForest': {
                'n_estimators': (10, 200),
                'max_depth': (1, 20),
                'min_samples_split': (2, 20),
                'min_samples_leaf': (1, 10)
            },
            'LogisticRegression': {
                'C': (0.01, 100),
                'penalty': ['l1', 'l2'],
                'solver': ['liblinear', 'saga']
            },
            'SVM': {
                'C': (0.1, 100),
                'kernel': ['linear', 'rbf'],
                'gamma': (0.001, 1)
            }
        }

    def load_sample_data(self, dataset_name='iris'):
        if dataset_name == 'iris':
            data = load_iris()
        elif dataset_name == 'wine':
            data = load_wine()
        elif dataset_name == 'breast_cancer':
            data = load_breast_cancer()
        else:
            raise ValueError("Dataset not supported")

        X = pd.DataFrame(data.data, columns=data.feature_names)
        y = pd.Series(data.target, name='target')
        return X, y

    def preprocess_data(self, X, y):
        X_processed = X.fillna(X.mean())
        for col in X_processed.columns:
            if X_processed[col].dtype == 'object':
                le = LabelEncoder()
                X_processed[col] = le.fit_transform(X_processed[col])

        if y.dtype == 'object':
            y_processed = self.label_encoder.fit_transform(y)
        else:
            y_processed = y

        self.feature_names = X_processed.columns.tolist()
        return X_processed, y_processed

    def feature_selection(self, X, y, method='k_best', k=10):
        if method == 'k_best':
            selector = SelectKBest(score_func=f_classif, k=min(k, X.shape[1]))
        elif method == 'rfe':
            estimator = RandomForestClassifier(n_estimators=50, random_state=42)
            selector = RFE(estimator, n_features_to_select=min(k, X.shape[1]))
        else:
            raise ValueError("Feature selection method not supported")

        X_selected = selector.fit_transform(X, y)
        self.selected_features = selector.get_support(indices=True)
        return pd.DataFrame(X_selected, columns=[self.feature_names[i] for i in self.selected_features])

    def optimize_model(self, model_name, X_train, y_train, n_trials=50):
        def objective(trial):
            model_class = self.models[model_name]
            params = self.model_params[model_name]

            if model_name == 'RandomForest':
                model = model_class(
                    n_estimators=trial.suggest_int('n_estimators', *params['n_estimators']),
                    max_depth=trial.suggest_int('max_depth', *params['max_depth']),
                    min_samples_split=trial.suggest_int('min_samples_split', *params['min_samples_split']),
                    min_samples_leaf=trial.suggest_int('min_samples_leaf', *params['min_samples_leaf']),
                    random_state=42
                )

            elif model_name == 'LogisticRegression':
                penalty = trial.suggest_categorical('penalty', params['penalty'])
                solver = trial.suggest_categorical('solver', params['solver'])

                if penalty == 'l1' and solver not in ['liblinear', 'saga']:
                    raise optuna.TrialPruned()
                if penalty == 'l2' and solver not in ['liblinear', 'saga']:
                    raise optuna.TrialPruned()

                model = model_class(
                    C=trial.suggest_float('C', *params['C']),
                    penalty=penalty,
                    solver=solver,
                    random_state=42,
                    max_iter=500
                )

            elif model_name == 'SVM':
                model = model_class(
                    C=trial.suggest_float('C', *params['C']),
                    kernel=trial.suggest_categorical('kernel', params['kernel']),
                    gamma=trial.suggest_float('gamma', *params['gamma'])
                )

            score = cross_val_score(model, X_train, y_train, cv=3, scoring='accuracy').mean()
            return score

        study = optuna.create_study(direction='maximize', sampler=TPESampler(seed=42))
        study.optimize(objective, n_trials=n_trials)

        return study.best_params, study.best_value

    def run_pipeline(self, X, y, feature_selection_method='k_best', n_features=10, n_trials=50):
        X_processed, y_processed = self.preprocess_data(X, y)
        X_selected = self.feature_selection(X_processed, y_processed, method=feature_selection_method, k=n_features)

        X_train, X_test, y_train, y_test = train_test_split(
            X_selected, y_processed, test_size=0.2, random_state=42, stratify=y_processed
        )

        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)

        results = {}
        for model_name in self.models.keys():
            print(f"Optimizing {model_name}...")
            params, score = self.optimize_model(model_name, X_train_scaled, y_train, n_trials)
            results[model_name] = {'params': params, 'score': score}

            if score > self.best_score:
                self.best_score = score
                self.best_params = params
                if model_name == 'SVM':
                    self.best_model = self.models[model_name](**params)
                else:
                    self.best_model = self.models[model_name](**params, random_state=42)

        self.best_model.fit(X_train_scaled, y_train)
        y_pred = self.best_model.predict(X_test_scaled)
        test_score = accuracy_score(y_test, y_pred)

        print("\n" + "="*50)
        print("AutoML Pipeline Results")
        print("="*50)
        for model, result in results.items():
            print(f"{model}: {result['score']:.4f}")
        print("-"*50)
        print(f"Best Model: {type(self.best_model).__name__}") 
        print(f"Best CV Score: {self.best_score:.4f}")
        print(f"Test Accuracy: {test_score:.4f}")
        print(f"Best Parameters: {self.best_params}")
        print(f"Selected Features: {[self.feature_names[i] for i in self.selected_features]}")

        return self.best_model, self.best_params, self.best_score



if __name__ == "__main__": 
    automl = AutoMLPipeline(task_type='classification')
    X, y = automl.load_sample_data('wine')

    best_model, best_params, best_score = automl.run_pipeline(
        X, y,
        feature_selection_method='k_best',
        n_features=8,
        n_trials=30
    )
    X_processed, y_processed = automl.preprocess_data(X, y)
    X_selected = automl.feature_selection(X_processed, y_processed, method='k_best', k=8)
    X_train, X_test, y_train, y_test = train_test_split(
        X_selected, y_processed, test_size=0.2, random_state=42, stratify=y_processed
    )
    X_test_scaled = automl.scaler.transform(X_test)
    y_pred = best_model.predict(X_test_scaled)

    print("\nDetailed Classification Report:")
    print(classification_report(y_test, y_pred))
