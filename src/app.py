import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LinearRegression, Lasso
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.preprocessing import StandardScaler
import pickle
import os

DATA_PATH = "data/raw/demographic_health_data.csv"
MODEL_PATH = "models/lasso_heart_disease.pkl"
TARGET_COLUMN = "Heart disease_prevalence"
TEST_SIZE = 0.2
RANDOM_STATE = 42


def loadAndCleanData(dataPath):
    healthData = pd.read_csv(dataPath)

    identifierColumns = ["fips", "COUNTY_NAME", "STATE_NAME", "STATE_FIPS", "CNTY_FIPS"]
    confidenceIntervalColumns = [
        col for col in healthData.columns
        if "CI" in col or "Lower" in col or "Upper" in col
    ]
    targetLeakageColumns = [
        "Heart disease_number",
        "anycondition_prevalence", "anycondition_number",
    ]
    redundantColumns = [
        "0-9", "19-Oct", "20-29", "30-39", "40-49", "50-59", "60-69", "70-79", "80+",
        "White-alone pop", "Black-alone pop",
        "Native American/American Indian-alone pop", "Asian-alone pop",
        "Hawaiian/Pacific Islander-alone pop", "Two or more races pop",
        "Less than a high school diploma 2014-18",
        "High school diploma only 2014-18",
        "Some college or associate's degree 2014-18",
        "Bachelor's degree or higher 2014-18",
        "POVALL_2018",
        "Civilian_labor_force_2018", "Employed_2018", "Unemployed_2018",
        "Obesity_number", "COPD_number", "diabetes_number", "CKD_number",
        "POP_ESTIMATE_2018", "Total Population", "Population Aged 60+",
        "county_pop2018_18 and older",
        "Median_Household_Income_2018",
    ]

    columnsToDrop = list(set(
        identifierColumns + confidenceIntervalColumns +
        targetLeakageColumns + redundantColumns
    ))
    columnsToDropExisting = [col for col in columnsToDrop if col in healthData.columns]

    return healthData.drop(columns=columnsToDropExisting)


def trainModels(cleanedData):
    target = cleanedData[TARGET_COLUMN]
    features = cleanedData.drop(columns=[TARGET_COLUMN])

    featuresTrain, featuresTest, targetTrain, targetTest = train_test_split(
        features, target, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )

    scaler = StandardScaler()
    featuresTrainScaled = scaler.fit_transform(featuresTrain)
    featuresTestScaled = scaler.transform(featuresTest)

    baselineModel = LinearRegression()
    baselineModel.fit(featuresTrainScaled, targetTrain)
    baselineTestR2 = r2_score(targetTest, baselineModel.predict(featuresTestScaled))
    baselineTestRmse = np.sqrt(mean_squared_error(targetTest, baselineModel.predict(featuresTestScaled)))

    print(f"Baseline OLS — Test R²: {baselineTestR2:.4f}, RMSE: {baselineTestRmse:.4f}")

    alphaGrid = np.concatenate([
        np.arange(0.001, 0.05, 0.001),
        np.arange(0.05, 0.5, 0.01),
        np.arange(0.5, 2.0, 0.1)
    ])

    gridSearch = GridSearchCV(
        Lasso(random_state=RANDOM_STATE, max_iter=10000),
        param_grid={"alpha": alphaGrid},
        cv=5,
        scoring="r2",
        n_jobs=-1
    )
    gridSearch.fit(featuresTrainScaled, targetTrain)

    optimizedModel = gridSearch.best_estimator_
    optimizedTestPredictions = optimizedModel.predict(featuresTestScaled)
    optimizedTestR2 = r2_score(targetTest, optimizedTestPredictions)
    optimizedTestRmse = np.sqrt(mean_squared_error(targetTest, optimizedTestPredictions))

    print(f"Lasso (alpha={gridSearch.best_params_['alpha']:.4f}) — Test R²: {optimizedTestR2:.4f}, RMSE: {optimizedTestRmse:.4f}")
    print(f"Features selected: {np.sum(optimizedModel.coef_ != 0)} / {len(optimizedModel.coef_)}")

    return optimizedModel, scaler, features.columns.tolist(), gridSearch, optimizedTestR2, optimizedTestRmse


def saveModel(model, scaler, featureNames, gridSearch, testR2, testRmse):
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)

    modelPackage = {
        "model": model,
        "scaler": scaler,
        "featureNames": featureNames,
        "bestAlpha": gridSearch.best_params_["alpha"],
        "testR2": testR2,
        "testRmse": testRmse,
    }

    with open(MODEL_PATH, "wb") as file:
        pickle.dump(modelPackage, file)

    print(f"Model saved to {MODEL_PATH}")


if __name__ == "__main__":
    print("Loading and cleaning data...")
    cleanedData = loadAndCleanData(DATA_PATH)
    print(f"Dataset: {cleanedData.shape[0]} rows, {cleanedData.shape[1]} columns\n")

    print("Training models...")
    model, scaler, featureNames, gridSearch, testR2, testRmse = trainModels(cleanedData)

    print("\nSaving model...")
    saveModel(model, scaler, featureNames, gridSearch, testR2, testRmse)
