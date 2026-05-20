import pandas as pd 
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE

file_path = r"C:\Users\user\OneDrive\Desktop\Fraud_Detection_project\creditcard.csv"

def load_and_prepare_data(test_size=0.2, smote_strategy=0.3, random_state=42):
    print("📥 Loading local dataset...")
    df = pd.read_csv(file_path)
    
    print("📊 Preparing data slice...")
    df = df.sample(n=20000, random_state=random_state).reset_index(drop=True)
    
    x = df.drop(columns=["Class", "Time"])
    y = df["Class"]
    
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, 
        test_size=test_size, 
        random_state=random_state,
        stratify=y
    )
    
    print(f"   ↳ Training split data shape: {x_train.shape} | Testing split shape: {x_test.shape}")
    print(f"   ↳ Raw training class counts -> Legitimate: {sum(y_train==0)}, Fraud: {sum(y_train==1)}")
    
    smote = SMOTE(sampling_strategy=smote_strategy, random_state=random_state)
    x_train_resampled, y_train_resampled = smote.fit_resample(x_train, y_train)
    
    print(f"   ↳ Balanced SMOTE counts -> Legitimate: {sum(y_train_resampled==0)}, Fraud: {sum(y_train_resampled==1)}")
    
    return x_train_resampled, x_test, y_train_resampled, y_test

if __name__ == "__main__":
    load_and_prepare_data()