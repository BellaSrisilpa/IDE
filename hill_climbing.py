import os
import random
import pandas as pd

file_path = "self_report_flood_reports_500_20_locations_same_format.xlsx"

def preprocess_data(df):
    processed = pd.DataFrame()
    
    # HIGHER IS BETTER 
    # 1.0 is best
    # 0.0 is worst
    # calculation is just done by VALUE * WEIGHT
    
    # processed['Location'] = df['Location'] Have no way to process this
    processed['Time'] = 1.0 / (1.0 + (df['TimeSinceSubmitted_min'] / 10.0)) 
    processed['Photo'] = df['PhotoReliability_0_100'] / 100.0 # 0 - 100 = 0 - 1.0
    processed['Flood'] = (df['FloodLevel_1_5'] - 1.0) / 4.0 # 1 2 3 4 5 = 0 0.25 0.5 0.75 1.0
    processed['Nearby'] = df['NearbyUserReportsSimilar'] / df['NearbyUserReportsSimilar'].max() # Normalize by max value
    processed['Sensor'] = df['NearbySensorData'].map({'Yes': 1.0, 'No': 0.0}) # Yes is better
    processed['Contradiction'] = df['ContradictionCheck'].map({'No': 1.0, 'Yes': 0.0}) # No is better
    
    return processed

def calc_validity_score(features, w):
    score = 0.0
    for col in features.columns:
        score += features[col] * w[col]
    return score


def calc_acc(features, ground_truth, w, threshold):
    scores = calc_validity_score(features, w)
    predictions = scores >= threshold
    acc = (predictions == ground_truth).sum() / len(ground_truth)
    return acc


def random_hill_climbing(features, ground_truth, iterations=10000):
    num_features = features.shape[1]
    best_weights = {'Time': 1/num_features, 'Photo': 1/num_features, 'Flood': 1/num_features, 'Nearby': 1/num_features, 'Sensor': 1/num_features, 'Contradiction': 1/num_features} # Normalize to 1
    # print(best_weights['Time'])
    best_threshold = 0.5 #  if higher = True, if lower = False
    best_acc = calc_acc(features, ground_truth, best_weights, best_threshold)

    random.seed(67)  # 67
    
    weight_step_size = 0.13
    threshold_step_size = 0.06


    for _ in range(iterations):
        new_weights = {}
        for k, v in best_weights.items():
            new_weights[k] = max(0, min(1, v + random.uniform(-weight_step_size, weight_step_size)))
        
        total_w = sum(new_weights.values())
        for k, v in new_weights.items():
            new_weights[k] = v / total_w

        new_threshold = max(0.1, min(0.9, best_threshold + random.uniform(-threshold_step_size, threshold_step_size)))

        acc = calc_acc(features, ground_truth, new_weights, new_threshold)
        if acc > best_acc:
            best_weights = new_weights
            best_threshold = new_threshold
            best_acc = acc

    return best_weights, best_threshold, best_acc


df = pd.read_excel(file_path)
df.drop(columns=['ScenarioNotes', 'Location'], inplace=True, errors='ignore')
ground_truth = df['GroundTruth']

features_df = preprocess_data(df)

weights, threshold, accuracy = random_hill_climbing(features_df, ground_truth)

df['Validity_Score'] = calc_validity_score(features_df, weights)
df['prediction'] = df['Validity_Score'] >= threshold

output_cols = ['ReportID', 'PhotoReliability_0_100', 'FloodLevel_1_5', 'Validity_Score', 'prediction', 'GroundTruth']
print(df[output_cols].to_string(index=False))

num_correct = (df['prediction'] == df['GroundTruth']).sum()
tp = ((df['prediction'] == True) & (df['GroundTruth'] == True)).sum()
tn = ((df['prediction'] == False) & (df['GroundTruth'] == False)).sum()
fp = ((df['prediction'] == True) & (df['GroundTruth'] == False)).sum()
fn = ((df['prediction'] == False) & (df['GroundTruth'] == True)).sum()

print(f"\nNumber of correct predictions: {num_correct} / {len(df)}")
print(f"Threshold: {threshold:.4f}")
print(f"Accuracy: {accuracy*100:.2f}%")
print(f"True Positives (TP):  {tp}")
print(f"True Negatives (TN):  {tn}")
print(f"False Positives (FP): {fp}")
# print(fp) if not (fp := df[(df['prediction'] == True) & (df['GroundTruth'] == False)].drop(columns=['ReportID', 'UserID'], errors='ignore')).empty else print("", end="")
print(f"False Negatives (FN): {fn}")
# print(fn) if not (fn := df[(df['prediction'] == False) & (df['GroundTruth'] == True)].drop(columns=['ReportID', 'UserID'], errors='ignore')).empty else print("", end="")


