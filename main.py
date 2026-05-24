import os
import pandas as pd


file_path = "self_report_flood_reports_500_20_locations_same_format.xlsx"


def evaluate(row):
    time_since_submitted = row['TimeSinceSubmitted_min']
    photo_reliability = row['PhotoReliability_0_100']
    flood_level = row['FloodLevel_1_5']
    nearby_user_reports = row['NearbyUserReportsSimilar']
    sensor_data = row['NearbySensorData']
    contradiction = row['ContradictionCheck']

    if photo_reliability < 50:
        return False

    if contradiction == 'Yes':
        if sensor_data == 'No':
            return False
    
    if time_since_submitted >= 60:
        return False
        

    return True

df = pd.read_excel(file_path)
df.drop(columns=['ScenarioNotes', 'Location'], inplace=True, errors='ignore')
new_df = df.drop(columns=['GroundTruth'], errors='ignore')

df['prediction'] = new_df.apply(evaluate, axis=1) # 1 = apply to each row

output_cols = [
    'ReportID', 'PhotoReliability_0_100', 'FloodLevel_1_5', 
    'NearbySensorData', 'prediction'
]

output_cols.append('GroundTruth')

print(df[output_cols].to_string(index=False))

num_correct = (df['prediction'] == df['GroundTruth']).sum()
num_total = len(df)
accuracy = (num_correct / num_total) * 100

tp = ((df['prediction'] == True) & (df['GroundTruth'] == True)).sum()
tn = ((df['prediction'] == False) & (df['GroundTruth'] == False)).sum()
fp = ((df['prediction'] == True) & (df['GroundTruth'] == False)).sum()
fn = ((df['prediction'] == False) & (df['GroundTruth'] == True)).sum()

print(f"\nNumber of correct predictions: {num_correct} / {num_total}")
print(f"Accuracy: {accuracy:.2f}%")

print(f"\nTrue Positives (Pred: T, Correct: T): {tp}")
print(f"True Negatives (Pred: F, Correct: F): {tn}")
print(f"False Positives (Pred: T, Correct: F): {fp} = More rules / stricter constraints")
# print(fp) if not (fp := df[(df['prediction'] == True) & (df['GroundTruth'] == False)].drop(columns=['ReportID', 'UserID'], errors='ignore')).empty else print("", end="")
print(f"False Negatives (Pred: F, Correct: T): {fn} = Fewer rules / looser constraints")
# print(fn) if not (fn := df[(df['prediction'] == False) & (df['GroundTruth'] == True)].drop(columns=['ReportID', 'UserID'], errors='ignore')).empty else print("", end="")
