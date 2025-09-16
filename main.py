import polars as pl
import pandas as pd
import numpy as np
from catboost import CatBoostRanker, Pool
from feature import *
from utils import *
from load_data import load_data_lazy
from score import score
import time
import warnings
import gc

warnings.filterwarnings('ignore')


def model_validation(
    train_df: pl.DataFrame, 
    feature_cols: List[str],
    cat_features: List[str],
    params: Dict
) -> Tuple[CatBoostRanker, float]:
    
    print("\nmodeli eğitimi başlatılıyor...")
    
    train_pd = train_df.to_pandas()
    
    validation_timestamp = pd.Timestamp('2025-07-10 17:00:00+00:00')
    
    print(f'Validation timestamp: {validation_timestamp}')
    
    final_params = {
        'od_type': 'Iter',
        'od_wait': 100,
        'verbose': 100,
        'thread_count': -1,
        'task_type': 'CPU',
        **params
    }
    
    train_mask = train_pd['ts_hour'] != validation_timestamp
    val_mask = train_pd['ts_hour'] == validation_timestamp
    
    train_data = train_pd[train_mask]
    val_data = train_pd[val_mask]
    
    print(f'Train size: {len(train_data)}, Validation size: {len(val_data)}')
    
    if len(val_data) == 0:
        print("Validation verisi bulunamadı!")
        return None, 0.5
    
    X_train = train_data[feature_cols].fillna(0)
    y_train = train_data['ranking_target'].values
    X_val = val_data[feature_cols].fillna(0)
    y_val = val_data['ranking_target'].values
    
    train_groups = train_data.groupby('session_id', sort=False).size().values
    val_groups = val_data.groupby('session_id', sort=False).size().values
    
    cat_feature_indices = [X_train.columns.get_loc(col) for col in cat_features if col in X_train.columns]
    
    train_pool = Pool(
        data=X_train,
        label=y_train,
        group_id=np.repeat(range(len(train_groups)), train_groups),
        cat_features=cat_feature_indices
    )
    
    val_pool = Pool(
        data=X_val,
        label=y_val,
        group_id=np.repeat(range(len(val_groups)), val_groups),
        cat_features=cat_feature_indices
    )
    
    model = CatBoostRanker(**final_params)
    model.fit(
        train_pool,
        eval_set=val_pool,
        use_best_model=True,
        plot=False
    )
    
    start_time = time.time()
    val_preds = model.predict(val_pool)
    
    val_minimal = pd.DataFrame({
        'session_id': val_data['session_id'].values,
        'content_id_hashed': val_data['content_id_hashed'].values,
        'prediction': val_preds,
        'ordered': val_data['ordered'].values,
        'clicked': val_data['clicked'].values
    })
    
    submission_df = create_submission_polars(val_minimal)
    solution_df = create_solution_from_val(val_minimal)
    
    try:
        validation_score = score(solution_df, submission_df, "session_id")
    except Exception as e:
        print(f"Error calculating score: {e}")
        validation_score = 0.5
    
    print(f'Validation processing time: {time.time() - start_time:.2f} seconds')
    print(f'Validation score: {validation_score:.4f}')
    
    del val_minimal, submission_df, solution_df, X_val, y_val, train_pool, val_pool
    gc.collect()
    
    return validation_score


def train_final_model(
    train_df: pl.DataFrame, 
    feature_cols: List[str],
    cat_features: List[str],
    params: Dict
) -> Tuple[CatBoostRanker, List[float]]:
    
    final_params = {
        'od_type': 'Iter',
        'od_wait': 100,
        'verbose': False,
        'thread_count': 24,
        'task_type': 'CPU',
        **params
    }
    
    train_pd = train_df.to_pandas()
    
    print("\nFinal model eğitiliyor...")
    all_groups = train_pd.groupby('session_id', sort=False).size().values
    X_all = train_pd[feature_cols].fillna(0)
    y_all = train_pd['ranking_target'].values
    
    cat_feature_indices = [X_all.columns.get_loc(col) for col in cat_features if col in X_all.columns]
    
    final_pool = Pool(
        data=X_all,
        label=y_all,
        group_id=np.repeat(range(len(all_groups)), all_groups),
        cat_features=cat_feature_indices
    )
    
    final_model = CatBoostRanker(**final_params)
    final_model.fit(final_pool, plot=False)
    
    return final_model

def get_feature_columns_and_categorical(df: pl.DataFrame) -> Tuple[List[str], List[str]]:
    exclude_cols = [
        'clicked', 'ranking_target', 'ranking_score', 'ordered', 'added_to_cart', 'added_to_fav'
    ]
    
    categorical_features = [
        'level1_category_name', 'level2_category_name', 
        'leaf_category_name', 'user_gender','tenure_group', 'day_period', 
        'cv_tags', 'category_path', 'age_group'
    ]
    
    feature_numeric_cols = df.select(pl.col(pl.NUMERIC_DTYPES)).columns
    
    feature_cols = [col for col in feature_numeric_cols if col not in exclude_cols]
    
    return feature_cols, categorical_features


if __name__ == "__main__":
    data = load_data_lazy()
    train_df, test_df = get_features(data)
    
    train_df = train_df.to_pandas()
    train_df['ranking_target'] = train_df.apply(create_ranking_target, axis=1)
    train_df = pl.from_pandas(train_df)
    
    feature_cols, cat_features=get_feature_columns_and_categorical(train_df)
    

    
    best_params={'iterations': 750, 
                 'learning_rate': 0.030038218939289875, 
                 'depth': 7, 
                 'l2_leaf_reg': 2.962700559185838, 
                 'border_count': 200, 
                 'bagging_temperature': 0.3200680211778108, 
                 'random_strength': 0.00029315870423117155}
    
    
    validation_score= model_validation(
        train_df, feature_cols, cat_features, best_params
    )
    
    model= train_final_model(
        train_df, feature_cols, cat_features, best_params
    )
    
    submission_df = create_submission(
        test_df, model, feature_cols, cat_features
    )
    
    submission_df.to_csv('submission.csv', index=False)