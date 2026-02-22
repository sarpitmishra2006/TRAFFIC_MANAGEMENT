import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import warnings
warnings.filterwarnings("ignore")

class FlowGuardianX:

    def __init__(self, dataset_path):
        self.df = pd.read_excel(dataset_path)
        self.prepare_features()
        self.train_models()

    # ---------------------------------------------------------
    # FEATURE VALIDATION & ADVANCED FORMULATIONS
    # ---------------------------------------------------------
    def prepare_features(self):

        self.df["vehicle_density"] = self.df["vehicle_count"] / self.df["road_capacity"]
        self.df["speed_drop_index"] = 80 - self.df["avg_speed_kmph"]
        self.df["violation_rate"] = self.df["violation_vehicle_count"] / (self.df["vehicle_count"] + 1)
        self.df["emission_load"] = self.df["vehicle_count"] * self.df["vehicle_emission_rate_g_per_km"]

        # Critical density (95th percentile)
        self.critical_density = self.df["vehicle_density"].quantile(0.95)

        # Nonlinear delay model
        self.df["nonlinear_delay"] = (
            self.df["vehicle_density"] /
            (1 - (self.df["vehicle_density"] / self.critical_density + 1e-5))
        )

    # ---------------------------------------------------------
    # TRAIN REGRESSION & CLASSIFICATION MODELS
    # ---------------------------------------------------------
    def train_models(self):

        features = [
            "vehicle_density",
            "speed_drop_index",
            "violation_rate",
            "emission_load",
            "rainfall_intensity",
            "signal_cycle_time_sec"
        ]

        X = self.df[features]
        y_reg = self.df["delay_minutes"]
        y_cls = self.df["congestion_level"]

        X_train, X_test, y_train_reg, y_test_reg = train_test_split(X, y_reg, test_size=0.2, random_state=42)
        _, _, y_train_cls, y_test_cls = train_test_split(X, y_cls, test_size=0.2, random_state=42)

        # Linear Regression
        self.lin_model = LinearRegression()
        self.lin_model.fit(X_train, y_train_reg)

        # Random Forest Regression
        self.rf_reg = RandomForestRegressor(n_estimators=100)
        self.rf_reg.fit(X_train, y_train_reg)

        # Random Forest Classification
        self.rf_cls = RandomForestClassifier(n_estimators=100)
        self.rf_cls.fit(X_train, y_train_cls)

        # Store evaluation
        pred = self.rf_reg.predict(X_test)
        self.reg_metrics = {
            "MAE": mean_absolute_error(y_test_reg, pred),
            "RMSE": np.sqrt(mean_squared_error(y_test_reg, pred)),
            "R2": r2_score(y_test_reg, pred)
        }

        pred_cls = self.rf_cls.predict(X_test)
        self.cls_metrics = {
            "Accuracy": accuracy_score(y_test_cls, pred_cls),
            "Precision": precision_score(y_test_cls, pred_cls, average="weighted"),
            "Recall": recall_score(y_test_cls, pred_cls, average="weighted"),
            "F1": f1_score(y_test_cls, pred_cls, average="weighted")
        }

    # ---------------------------------------------------------
    # PREDICTION ENGINE
    # ---------------------------------------------------------
    def predict(self, input_data):

        df_input = pd.DataFrame([input_data])

        df_input["vehicle_density"] = df_input["vehicle_count"] / df_input["road_capacity"]
        df_input["speed_drop_index"] = 80 - df_input["avg_speed_kmph"]
        df_input["violation_rate"] = df_input["violation_vehicle_count"] / (df_input["vehicle_count"] + 1)
        df_input["emission_load"] = df_input["vehicle_count"] * df_input["vehicle_emission_rate_g_per_km"]

        features = [
            "vehicle_density",
            "speed_drop_index",
            "violation_rate",
            "emission_load",
            "rainfall_intensity",
            "signal_cycle_time_sec"
        ]

        delay = float(self.rf_reg.predict(df_input[features])[0])
        congestion = self.rf_cls.predict(df_input[features])[0]

        bottleneck_risk = (
            df_input["speed_drop_index"].values[0] > 20 and
            (df_input["rainfall_intensity"].values[0] > 5)
        )

        return {
            "Predicted_Delay": round(delay, 2),
            "Congestion_Regime": congestion,
            "Bottleneck_Risk": bool(bottleneck_risk),
            "Emission_Load": round(df_input["emission_load"].values[0], 2)
        }

    # ---------------------------------------------------------
    # MULTI OBJECTIVE OPTIMIZER
    # ---------------------------------------------------------
    def optimize_route(self, routes, alpha=0.5, beta=0.3, gamma=0.2):

        scores = []

        for route in routes:
            prediction = self.predict(route)

            objective = (
                alpha * prediction["Predicted_Delay"] +
                beta * prediction["Emission_Load"] +
                gamma * int(prediction["Bottleneck_Risk"])
            )

            scores.append(objective)

        best_index = np.argmin(scores)
        return best_index, scores

    # ---------------------------------------------------------
    # SENSITIVITY ANALYSIS
    # ---------------------------------------------------------
    def sensitivity_analysis(self, base_input):

        base_delay = self.predict(base_input)["Predicted_Delay"]

        modified = base_input.copy()
        modified["vehicle_count"] += 10

        new_delay = self.predict(modified)["Predicted_Delay"]

        return {
            "Base_Delay": base_delay,
            "After_10_More_Vehicles": new_delay,
            "Delay_Change": round(new_delay - base_delay, 2)
        }