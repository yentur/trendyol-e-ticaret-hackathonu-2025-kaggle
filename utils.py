
import polars as pl
import pandas as pd
import numpy as np
from catboost import CatBoostRanker, Pool
from typing import List



def create_submission(
    test_df: pl.DataFrame,
    model: CatBoostRanker,
    feature_cols: List[str],
    cat_features: List[str]
) -> pd.DataFrame:
    
    print("\nSubmission oluşturuluyor...")
    
    test_pd = test_df.to_pandas()
    
    X_test = test_pd[feature_cols].fillna(0)
    
    cat_feature_indices = [X_test.columns.get_loc(col) for col in cat_features if col in X_test.columns]
    
    test_groups = test_pd.groupby('session_id', sort=False).size().values
    
    test_pool = Pool(
        data=X_test,
        group_id=np.repeat(range(len(test_groups)), test_groups),
        cat_features=cat_feature_indices
    )
    
    predictions = model.predict(test_pool)
    
    test_pd['prediction'] = predictions
    
    submission_data = []
    for session_id, group in test_pd.groupby('session_id'):
        sorted_group = group.sort_values('prediction', ascending=False)
        prediction = ' '.join(sorted_group['content_id_hashed'].tolist())
        submission_data.append({
            'session_id': session_id,
            'prediction': prediction
        })
    
    submission_df = pd.DataFrame(submission_data)
    print(f"Submission shape: {submission_df.shape}")
    
    return submission_df


def create_submission_polars(val_df: pd.DataFrame):
    val_pl = pl.from_pandas(val_df)
    
    submission_pl = (
        val_pl
        .sort(['session_id', 'prediction'], descending=[False, True])
        .group_by('session_id')
        .agg(pl.col('content_id_hashed').str.concat(' '))
        .rename({'content_id_hashed': 'prediction'})
        .sort('session_id')
    )
    
    return submission_pl.to_pandas()


def create_solution_from_val(val_df: pd.DataFrame):
    grouped = val_df.groupby('session_id')
    
    all_items = grouped['content_id_hashed'].apply(lambda x: ' '.join(x))
    ordered_items = grouped.apply(lambda x: ' '.join(x[x['ordered'] == 1]['content_id_hashed']))
    clicked_items = grouped.apply(lambda x: ' '.join(x[x['clicked'] == 1]['content_id_hashed']))
    
    solution_df = pd.DataFrame({
        'session_id': all_items.index,
        'all_items': all_items.values,
        'ordered_items': ordered_items.values,
        'clicked_items': clicked_items.values
    })
    
    return solution_df




def create_ranking_target(row):
    score = 0
    if row['clicked'] == 1:
        score = max(score, 1)
    if row['added_to_fav'] == 1:
        score = max(score, 2)
    if row['added_to_cart'] == 1:
        score = max(score, 3)
    if row['ordered'] == 1:
        score = max(score, 12)
    return score
