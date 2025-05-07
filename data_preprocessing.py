import pandas as pd
import os
import pickle
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

def preprocess(input_csv, output_dir, test_size=0.2, random_state=42):
    # 1) Load & filter
    df = pd.read_csv(input_csv, header=None,
                     names=['user_id','item_id','category_id','behavior_type','timestamp'])
    df = df[df['behavior_type'].isin(['pv','buy','cart','fav'])]

    # 2) Binary label: buy vs everything else
    df['label'] = (df['behavior_type']=='buy').astype(int)

    # 3) Encode IDs
    user_enc = LabelEncoder().fit(df['user_id'])
    item_enc = LabelEncoder().fit(df['item_id'])
    cat_enc  = LabelEncoder().fit(df['category_id'])

    df['user']     = user_enc.transform(df['user_id'])
    df['item']     = item_enc.transform(df['item_id'])
    df['category'] = cat_enc.transform(df['category_id'])

    # 4) Split
    train_df, test_df = train_test_split(df,
                                         test_size=test_size,
                                         random_state=random_state,
                                         stratify=df['label'])

    os.makedirs(output_dir, exist_ok=True)
    # 5) Save encoders
    pickle.dump(user_enc, open(os.path.join(output_dir,'user_encoder.pkl'),'wb'))
    pickle.dump(item_enc, open(os.path.join(output_dir,'item_encoder.pkl'),'wb'))
    pickle.dump(cat_enc,  open(os.path.join(output_dir,'category_encoder.pkl'),'wb'))
    # 6) Dump CSVs
    train_df.to_csv(os.path.join(output_dir,'train.csv'), index=False)
    test_df.to_csv(os.path.join(output_dir,'test.csv'),   index=False)

    print(f"Preprocessing done. Train shape: {train_df.shape}, Test shape: {test_df.shape}")

if __name__=="__main__":
    import argparse
    p = argparse.ArgumentParser("Preprocess UserBehavior data")
    p.add_argument('--input_csv',    type=str, required=True)
    p.add_argument('--output_dir',   type=str, required=True)
    p.add_argument('--test_size',    type=float, default=0.2)
    p.add_argument('--random_state', type=int,   default=42)
    args = p.parse_args()
    preprocess(args.input_csv, args.output_dir, args.test_size, args.random_state)
