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
    processed['Photo'] = df['PhotoReliability_0_100'].apply(lambda x: 1.0 if x >= 50 else 0.0) # 0 - 100 = 0 - 1.0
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

def calc_acc_1(features, ground_truth, w, threshold):
    scores = calc_validity_score(features, w)
    predictions = scores >= threshold
    correct = (predictions == ground_truth).sum()
    return correct / len(ground_truth)

def calc_acc_2(features, ground_truth, w, lower_threshold, upper_threshold):
    scores = calc_validity_score(features, w)
    
    predictions = pd.Series('Uncertain', index=features.index)
    predictions[scores >= upper_threshold] = True
    predictions[scores < lower_threshold] = False
    
    tp = ((predictions == True) & (ground_truth == True)).sum() 
    tn = ((predictions == False) & (ground_truth == False)).sum() 
    uncertain = (predictions == 'Uncertain').sum() 
    
    utility = (tp + tn + 0.5 * uncertain) / len(ground_truth)
    return utility


def random_hill_climbing(features, ground_truth, iterations=10000):
    feature_names = features.columns.tolist()
    num_features = len(feature_names)
    
    random.seed(67)
    
    weight_step_size = 0.15
    threshold_step_size = 0.1
    
    stage1_iters = int(iterations * 0.8)
    stage2_iters = iterations - stage1_iters

    best_weights = {col: 1/num_features for col in feature_names}
    best_threshold = 0.9
    
    best_acc = calc_acc_1(features, ground_truth, best_weights, best_threshold)

    # Find the best weights saeme algo
    for i in range(stage1_iters):
        decay = 1.0 - (i / stage1_iters)
        curr_weight_step = weight_step_size * decay
        curr_threshold_step = threshold_step_size * decay

        new_weights = {}
        for k, v in best_weights.items():
            new_weights[k] = max(0.0, min(1.0, v + random.uniform(-curr_weight_step, curr_weight_step)))
        
        total_w = sum(new_weights.values())
        for k, v in new_weights.items():
            new_weights[k] = v / total_w
            
        new_threshold = max(0.05, min(0.95, best_threshold + random.uniform(-curr_threshold_step, curr_threshold_step)))

        acc = calc_acc_1(features, ground_truth, new_weights, new_threshold)
        if acc > best_acc:
            best_weights = new_weights
            best_threshold = new_threshold
            best_acc = acc
            
    print(best_threshold)
    # Find best thresholds for upper and lower
    # Usualy best_threshold is at 0.6 7?
    best_lower_threshold = best_threshold - 0.1 # initial starting, tends to end at 0.6
    best_upper_threshold = best_threshold + 0.2 # Usually around, 0.9
    
    best_utility = calc_acc_2(features, ground_truth, best_weights, best_lower_threshold, best_upper_threshold)

    for i in range(stage2_iters):
        decay = 1 - (i / stage2_iters)
        curr_threshold_step = threshold_step_size * decay
        
        # Need a lot of min max cause it keeps going to narnia
        # you can change this if you wanna guide the thresholds
        new_lower_threshold = max(0.05, min(0.7, best_lower_threshold + random.uniform(-curr_threshold_step, curr_threshold_step)))
        new_upper_threshold = max(new_lower_threshold + 0.1, min(0.95, best_upper_threshold + random.uniform(-curr_threshold_step, curr_threshold_step)))

        utility = calc_acc_2(features, ground_truth, best_weights, new_lower_threshold, new_upper_threshold)
        if utility > best_utility:
            best_lower_threshold = new_lower_threshold
            best_upper_threshold = new_upper_threshold
            best_utility = utility

    return best_weights, best_lower_threshold, best_upper_threshold, best_utility

df = pd.read_excel(file_path)
df.drop(columns=['ScenarioNotes', 'Location'], inplace=True, errors='ignore')
ground_truth = df['GroundTruth']

features_df = preprocess_data(df)

weights, threshold_lower, threshold_upper, accuracy = random_hill_climbing(features_df, ground_truth)

df['Validity_Score'] = calc_validity_score(features_df, weights)
df['prediction'] = 'Uncertain'
df.loc[df['Validity_Score'] >= threshold_upper, 'prediction'] = True
df.loc[df['Validity_Score'] < threshold_lower, 'prediction'] = False

output_cols = ['ReportID', 'PhotoReliability_0_100', 'FloodLevel_1_5', 'Validity_Score', 'prediction', 'GroundTruth']
# print(df[output_cols].to_string(index=False))

num_correct = (df['prediction'] == df['GroundTruth']).sum()
num_uncertain = (df['prediction'] == 'Uncertain').sum()

tp = ((df['prediction'] == True) & (df['GroundTruth'] == True)).sum()
tn = ((df['prediction'] == False) & (df['GroundTruth'] == False)).sum()
fp = ((df['prediction'] == True) & (df['GroundTruth'] == False)).sum()
fn = ((df['prediction'] == False) & (df['GroundTruth'] == True)).sum()

num_incorrect = fp + fn
total_certain = num_correct + num_incorrect
certain_accuracy = (num_correct / total_certain * 100)
certain_per = (total_certain / len(df) * 100)

print(f"\nAccuracy: {certain_accuracy:.2f}%")
print(f"Certain Percentage: {certain_per:.2f}%")
print(f"Lower Threshold: {threshold_lower:.4f}")
print(f"Upper Threshold: {threshold_upper:.4f}")

print(f"\nNum Correct: {num_correct} / {len(df)}")
print(f"Num Uncertain: {num_uncertain} / {len(df)}")
print(f"Num Incorrect: {num_incorrect} / {len(df)}")

print(f"True Positives (TP): {tp}")
print(f"True Negatives (TN): {tn}")
print(f"False Positives (FP): {fp}")
print(f"False Negatives (FN): {fn}")