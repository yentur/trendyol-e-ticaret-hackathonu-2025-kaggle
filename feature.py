import polars as pl
from typing import Dict, Tuple



def create_session_context_features(sessions: pl.LazyFrame) -> pl.LazyFrame:
    return sessions.with_columns([
        pl.col('ts_hour').dt.hour().alias('hour_of_day'),
        pl.col('ts_hour').dt.weekday().alias('day_of_week'),
        pl.col('ts_hour').dt.month().alias('month'),
        pl.col('ts_hour').dt.day().alias('day_of_month'),
        
        (pl.col('ts_hour').dt.weekday() >= 5).cast(pl.Int8).alias('is_weekend'),
        
        pl.when(pl.col('ts_hour').dt.hour() < 6).then(pl.lit('late_night'))
        .when(pl.col('ts_hour').dt.hour() < 12).then(pl.lit('morning'))
        .when(pl.col('ts_hour').dt.hour() < 18).then(pl.lit('afternoon'))
        .when(pl.col('ts_hour').dt.hour() < 22).then(pl.lit('evening'))
        .otherwise(pl.lit('night')).alias('day_period')
    ])

def create_content_features_time_aware(data: Dict, reference_time_col: str = 'ts_hour') -> pl.LazyFrame:
    content_features = data['content_metadata'].select([
        'content_id_hashed',
        'level1_category_name',
        'level2_category_name', 
        'leaf_category_name',
        'attribute_type_count',
        'total_attribute_option_count',
        'merchant_count',
        'filterable_label_count',
        'content_creation_date',
        'cv_tags'
    ]).with_columns([
        pl.concat_str([
            pl.col('level1_category_name'),
            pl.col('level2_category_name'),
            pl.col('leaf_category_name')
        ], separator=' > ').alias('category_path'),
        
        pl.when(pl.col('cv_tags').is_not_null())
        .then(pl.col('cv_tags').str.count_matches(r'\w+'))
        .otherwise(0).alias('cv_tags_word_count')
    ])
    
    price_features = (
        data['content_price_data']
        .sort(['content_id_hashed', 'update_date'], descending=[False, True])
        .group_by('content_id_hashed')
        .agg([
            pl.col('original_price').first().alias('price_original'),
            pl.col('selling_price').first().alias('price_selling'),
            pl.col('discounted_price').first().alias('price_discounted'),
            pl.col('content_review_count').first().alias('review_count'),
            pl.col('content_review_wth_media_count').first().alias('review_media_count'),
            pl.col('content_rate_count').first().alias('rating_count'),
            pl.col('content_rate_avg').first().alias('rating_avg'),
            
            ((pl.col('original_price').first() - pl.col('discounted_price').first()) / 
             (pl.col('original_price').first() + 1e-6)).alias('discount_rate'),
            (pl.col('content_review_wth_media_count').first() / 
             (pl.col('content_review_count').first() + 1)).alias('media_review_ratio'),
            
            pl.col('selling_price').head(3).std().alias('price_volatility'),
            
            ((pl.col('original_price') - pl.col('discounted_price')) / 
             (pl.col('original_price') + 1e-6)).head(3).mean().alias('avg_historical_discount')
        ])
    )
    
    sitewide_1d = aggregate_sitewide_features(data['content_sitewide_log'], days=1, suffix='1d')
    sitewide_7d = aggregate_sitewide_features(data['content_sitewide_log'], days=7, suffix='7d')
    sitewide_30d = aggregate_sitewide_features(data['content_sitewide_log'], days=30, suffix='30d')
    
    search_1d = aggregate_search_features(data['content_search_log'], days=1, suffix='1d')
    search_7d = aggregate_search_features(data['content_search_log'], days=7, suffix='7d')
    search_30d = aggregate_search_features(data['content_search_log'], days=30, suffix='30d')
    
    content_features = (
        content_features
        .join(price_features, on='content_id_hashed', how='left')
        .join(sitewide_1d, on='content_id_hashed', how='left')
        .join(sitewide_7d, on='content_id_hashed', how='left')
        .join(sitewide_30d, on='content_id_hashed', how='left')
        .join(search_1d, on='content_id_hashed', how='left')
        .join(search_7d, on='content_id_hashed', how='left')
        .join(search_30d, on='content_id_hashed', how='left')
    )
    
    content_features = content_features.with_columns([
        (pl.col('content_clicks_1d') / (pl.col('content_clicks_7d') + 1e-6)).alias('click_trend_1d_7d'),
        (pl.col('content_clicks_7d') / (pl.col('content_clicks_30d') + 1e-6)).alias('click_trend_7d_30d'),
        
        (pl.col('content_orders_1d') / (pl.col('content_orders_7d') + 1e-6)).alias('order_trend_1d_7d'),
        (pl.col('content_orders_7d') / (pl.col('content_orders_30d') + 1e-6)).alias('order_trend_7d_30d'),
        
        (pl.col('content_search_ctr_1d') - pl.col('content_search_ctr_7d')).alias('ctr_momentum_1d_7d'),
        (pl.col('content_search_ctr_7d') - pl.col('content_search_ctr_30d')).alias('ctr_momentum_7d_30d')
    ])
    
    return content_features

def aggregate_sitewide_features(sitewide_log: pl.LazyFrame, days: int, suffix: str) -> pl.LazyFrame:
    return (
        sitewide_log
        .sort(['content_id_hashed', 'date'], descending=[False, True])
        .group_by('content_id_hashed')
        .agg([
            pl.col('total_click').head(days).mean().alias(f'content_clicks_{suffix}'),
            pl.col('total_cart').head(days).mean().alias(f'content_carts_{suffix}'),
            pl.col('total_fav').head(days).mean().alias(f'content_favs_{suffix}'),
            pl.col('total_order').head(days).mean().alias(f'content_orders_{suffix}'),
            
            (pl.col('total_order').head(days).mean() / 
             (pl.col('total_click').head(days).mean() + 1e-6)).alias(f'content_order_rate_{suffix}'),
            (pl.col('total_cart').head(days).mean() / 
             (pl.col('total_click').head(days).mean() + 1e-6)).alias(f'content_cart_rate_{suffix}'),
            
            pl.col('total_click').head(days).std().alias(f'content_click_std_{suffix}')
        ])
    )

def aggregate_search_features(search_log: pl.LazyFrame, days: int, suffix: str) -> pl.LazyFrame:
    return (
        search_log
        .sort(['content_id_hashed', 'date'], descending=[False, True])
        .group_by('content_id_hashed')
        .agg([
            pl.col('total_search_impression').head(days).mean().alias(f'content_search_imp_{suffix}'),
            pl.col('total_search_click').head(days).mean().alias(f'content_search_clicks_{suffix}'),
            (pl.col('total_search_click').head(days).sum() / 
             (pl.col('total_search_impression').head(days).sum() + 1e-6)).alias(f'content_search_ctr_{suffix}'),
            
            pl.col('total_search_impression').head(days).is_not_null().sum().alias(f'content_search_days_{suffix}')
        ])
    )

def create_user_features_time_aware(data: Dict) -> pl.LazyFrame:
    
    user_features = data['user_metadata'].with_columns([
        (2025 - pl.col('user_birth_year')).alias('user_age'),
        
        pl.when(2025 - pl.col('user_birth_year') < 25).then(pl.lit('gen_z'))
        .when(2025 - pl.col('user_birth_year') < 35).then(pl.lit('millennial'))
        .when(2025 - pl.col('user_birth_year') < 50).then(pl.lit('gen_x'))
        .otherwise(pl.lit('boomer')).alias('age_group'),
        
        pl.when(pl.col('user_tenure_in_days') < 30).then(pl.lit('new'))
        .when(pl.col('user_tenure_in_days') < 180).then(pl.lit('regular'))
        .when(pl.col('user_tenure_in_days') < 365).then(pl.lit('loyal'))
        .otherwise(pl.lit('veteran')).alias('tenure_group'),
        
        (pl.col('user_tenure_in_days') < 7).cast(pl.Int8).alias('is_new_user')
    ])
    
    user_sitewide_1d = aggregate_user_sitewide(data['user_sitewide_log'], hours=24, suffix='1d')
    user_sitewide_7d = aggregate_user_sitewide(data['user_sitewide_log'], hours=168, suffix='7d')
    user_sitewide_30d = aggregate_user_sitewide(data['user_sitewide_log'], hours=720, suffix='30d')
    
    fashion_search = (
        data['user_fashion_search_log']
        .sort(['user_id_hashed', 'ts_hour'], descending=[False, True])
        .group_by('user_id_hashed')
        .agg([
            pl.col('total_search_impression').head(168).mean().alias('user_fashion_imp_7d'),
            pl.col('total_search_click').head(168).mean().alias('user_fashion_clicks_7d'),
            (pl.col('total_search_click').head(168).sum() / 
             (pl.col('total_search_impression').head(168).sum() + 1e-6)).alias('user_fashion_ctr_7d'),
            
            pl.col('ts_hour').n_unique().alias('user_search_active_hours'),
            pl.col('ts_hour').max().alias('user_last_search_time')
        ])
    )
    
    fashion_sitewide = (
        data['user_fashion_sitewide_log']
        .sort(['user_id_hashed', 'ts_hour'], descending=[False, True])
        .group_by('user_id_hashed')
        .agg([
            pl.col('total_click').head(168).mean().alias('user_fashion_clicks_7d'),
            pl.col('total_cart').head(168).mean().alias('user_fashion_carts_7d'),
            pl.col('total_fav').head(168).mean().alias('user_fashion_favs_7d'),
            pl.col('total_order').head(168).mean().alias('user_fashion_orders_7d'),
            
            (pl.col('total_order').head(168).sum() / 
             (pl.col('total_click').head(168).sum() + 1e-6)).alias('user_fashion_order_rate'),
            
            pl.col('content_id_hashed').n_unique().alias('user_unique_fashion_products')
        ])
    )
    
    user_features = (
        user_features
        .join(user_sitewide_1d, on='user_id_hashed', how='left')
        .join(user_sitewide_7d, on='user_id_hashed', how='left')
        .join(user_sitewide_30d, on='user_id_hashed', how='left')
        .join(fashion_search, on='user_id_hashed', how='left')
        .join(fashion_sitewide, on='user_id_hashed', how='left')
    )
    
    user_features = user_features.with_columns([
        (pl.col('user_clicks_1d') / (pl.col('user_clicks_7d') + 1e-6)).alias('user_activity_trend_1d_7d'),
        (pl.col('user_orders_1d') / (pl.col('user_orders_7d') + 1e-6)).alias('user_order_trend_1d_7d'),
        
        (pl.col('user_fashion_clicks_7d') / (pl.col('user_clicks_7d') + 1e-6)).alias('user_fashion_focus')
    ])
    
    return user_features

def aggregate_user_sitewide(sitewide_log: pl.LazyFrame, hours: int, suffix: str) -> pl.LazyFrame:
    return (
        sitewide_log
        .sort(['user_id_hashed', 'ts_hour'], descending=[False, True])
        .group_by('user_id_hashed')
        .agg([
            pl.col('total_click').head(hours).mean().alias(f'user_clicks_{suffix}'),
            pl.col('total_cart').head(hours).mean().alias(f'user_carts_{suffix}'),
            pl.col('total_fav').head(hours).mean().alias(f'user_favs_{suffix}'),
            pl.col('total_order').head(hours).mean().alias(f'user_orders_{suffix}'),
            
            (pl.col('total_order').head(hours).sum() / 
             (pl.col('total_click').head(hours).sum() + 1e-6)).alias(f'user_order_rate_{suffix}'),
            (pl.col('total_cart').head(hours).sum() / 
             (pl.col('total_click').head(hours).sum() + 1e-6)).alias(f'user_cart_rate_{suffix}'),
            
            pl.col('ts_hour').head(hours).n_unique().alias(f'user_active_hours_{suffix}')
        ])
    )

def create_term_features_time_aware(data: Dict) -> pl.LazyFrame:    
    term_features = (
        data['term_search_log']
        .sort(['search_term_normalized', 'ts_hour'], descending=[False, True])
        .group_by('search_term_normalized')
        .agg([
            pl.col('total_search_impression').head(24).mean().alias('term_imp_1d'),
            pl.col('total_search_click').head(24).mean().alias('term_clicks_1d'),
            (pl.col('total_search_click').head(24).sum() / 
             (pl.col('total_search_impression').head(24).sum() + 1e-6)).alias('term_ctr_1d'),
            
            pl.col('total_search_impression').head(168).mean().alias('term_imp_7d'),
            pl.col('total_search_click').head(168).mean().alias('term_clicks_7d'),
            (pl.col('total_search_click').head(168).sum() / 
             (pl.col('total_search_impression').head(168).sum() + 1e-6)).alias('term_ctr_7d'),
            
            pl.col('total_search_impression').head(720).mean().alias('term_imp_30d'),
            pl.col('total_search_click').head(720).mean().alias('term_clicks_30d'),
            (pl.col('total_search_click').head(720).sum() / 
             (pl.col('total_search_impression').head(720).sum() + 1e-6)).alias('term_ctr_30d'),
            
            pl.count().alias('term_search_frequency'),
            pl.col('ts_hour').max().alias('term_last_search_time'),
            pl.col('ts_hour').min().alias('term_first_search_time'),
            
            pl.col('total_search_click').head(168).std().alias('term_click_volatility')
        ])
    )
    
    term_features = term_features.with_columns([
        (pl.col('term_ctr_1d') / (pl.col('term_ctr_7d') + 1e-6)).alias('term_ctr_trend_1d_7d'),
        (pl.col('term_ctr_7d') / (pl.col('term_ctr_30d') + 1e-6)).alias('term_ctr_trend_7d_30d'),
        
        (pl.col('term_ctr_1d') - pl.col('term_ctr_7d')).alias('term_ctr_momentum_1d_7d'),
        
        (pl.col('term_search_frequency') < 10).cast(pl.Int8).alias('is_rare_term')
    ])
    
    return term_features

def create_interaction_features(data: Dict) -> Dict[str, pl.LazyFrame]:    
    interactions = {}
    
    interactions['user_content'] = (
        data['user_fashion_sitewide_log']
        .sort(['user_id_hashed', 'content_id_hashed', 'ts_hour'], descending=[False, False, True])
        .group_by(['user_id_hashed', 'content_id_hashed'])
        .agg([
            pl.col('total_click').sum().alias('uc_total_clicks'),
            pl.col('total_cart').sum().alias('uc_total_carts'),
            pl.col('total_fav').sum().alias('uc_total_favs'),
            pl.col('total_order').sum().alias('uc_total_orders'),
            pl.count().alias('uc_interaction_count'),
            pl.col('ts_hour').max().alias('uc_last_interaction'),
            
            (pl.col('total_order').sum() * 10 + 
             pl.col('total_cart').sum() * 3 + 
             pl.col('total_fav').sum() * 2 + 
             pl.col('total_click').sum()).alias('uc_engagement_score')
        ])
    )
    
    interactions['content_term'] = (
        data['content_top_terms_log']
        .sort(['content_id_hashed', 'search_term_normalized', 'date'], descending=[False, False, True])
        .group_by(['content_id_hashed', 'search_term_normalized'])
        .agg([
            pl.col('total_search_impression').head(7).mean().alias('ct_imp_7d'),
            pl.col('total_search_click').head(7).mean().alias('ct_clicks_7d'),
            (pl.col('total_search_click').head(7).sum() / 
             (pl.col('total_search_impression').head(7).sum() + 1e-6)).alias('ct_ctr_7d'),
            
            pl.col('total_search_impression').head(30).mean().alias('ct_imp_30d'),
            pl.col('total_search_click').head(30).mean().alias('ct_clicks_30d'),
            (pl.col('total_search_click').head(30).sum() / 
             (pl.col('total_search_impression').head(30).sum() + 1e-6)).alias('ct_ctr_30d'),
            
            pl.col('date').max().alias('ct_last_seen'),
            pl.count().alias('ct_days_seen')
        ])
    )
    
    interactions['user_term'] = (
        data['user_top_terms_log']
        .sort(['user_id_hashed', 'search_term_normalized', 'ts_hour'], descending=[False, False, True])
        .group_by(['user_id_hashed', 'search_term_normalized'])
        .agg([
            pl.col('total_search_impression').sum().alias('ut_total_imp'),
            pl.col('total_search_click').sum().alias('ut_total_clicks'),
            (pl.col('total_search_click').sum() / 
             (pl.col('total_search_impression').sum() + 1e-6)).alias('ut_ctr'),
            pl.count().alias('ut_search_count'),
            pl.col('ts_hour').max().alias('ut_last_search'),
            
        ])
    )
    
    return interactions

def create_relevance_features(sessions: pl.LazyFrame) -> pl.LazyFrame:
    
    return sessions.with_columns([
        pl.struct(['search_term_normalized', 'leaf_category_name']).map_elements(
            lambda x: calculate_token_overlap(x['search_term_normalized'], x['leaf_category_name']),
            return_dtype=pl.Float32
        ).alias('term_leaf_overlap'),
        
        pl.struct(['search_term_normalized', 'level2_category_name']).map_elements(
            lambda x: calculate_token_overlap(x['search_term_normalized'], x['level2_category_name']),
            return_dtype=pl.Float32
        ).alias('term_l2_overlap'),
        
        pl.struct(['search_term_normalized', 'cv_tags']).map_elements(
            lambda x: calculate_token_overlap(x['search_term_normalized'], x['cv_tags']) if x['cv_tags'] else 0,
            return_dtype=pl.Float32
        ).alias('term_cv_overlap'),
        
        pl.col('search_term_normalized').str.count_matches(r'\w+').alias('term_word_count'),
        
        pl.col('search_term_normalized').str.contains(r'\b(xs|s|m|l|xl|xxl|xxxl|\d{2})\b', literal=False).cast(pl.Int8).alias('has_size_info'),
        pl.col('search_term_normalized').str.contains(r'\b(erkek|kadın|unisex|bayan|bay)\b', literal=False).cast(pl.Int8).alias('has_gender_info'),
        pl.col('search_term_normalized').str.contains(r'\b(indirim|kampanya|ucuz|outlet)\b', literal=False).cast(pl.Int8).alias('has_discount_intent')
    ])

def calculate_token_overlap(text1: str, text2: str) -> float:
    if not text1 or not text2:
        return 0.0
    
    tokens1 = set(str(text1).lower().split())
    tokens2 = set(str(text2).lower().split())
    
    if not tokens1 or not tokens2:
        return 0.0
    
    intersection = len(tokens1 & tokens2)
    union = len(tokens1 | tokens2)
    
    return intersection / union if union > 0 else 0.0

def create_session_relative_features(sessions: pl.LazyFrame) -> pl.LazyFrame:
    
    session_stats = sessions.group_by('session_id').agg([
        pl.col('price_selling').mean().alias('session_avg_price'),
        pl.col('price_selling').std().alias('session_std_price'),
        pl.col('price_selling').min().alias('session_min_price'),
        pl.col('price_selling').max().alias('session_max_price'),
        
        pl.col('discount_rate').mean().alias('session_avg_discount'),
        pl.col('rating_avg').mean().alias('session_avg_rating'),
        pl.col('review_count').mean().alias('session_avg_reviews'),
        
        pl.count().alias('session_product_count'),
        pl.col('leaf_category_name').n_unique().alias('session_category_diversity'),
        pl.col('merchant_count').mean().alias('session_avg_merchants')
    ])
    
    sessions = sessions.join(session_stats, on='session_id', how='left')
    
    sessions = sessions.with_columns([
        ((pl.col('price_selling') - pl.col('session_min_price')) / 
         (pl.col('session_max_price') - pl.col('session_min_price') + 1e-6)).alias('price_percentile'),
        (pl.col('price_selling') / (pl.col('session_avg_price') + 1e-6)).alias('price_relative'),
        ((pl.col('price_selling') - pl.col('session_avg_price')) / 
         (pl.col('session_std_price') + 1e-6)).alias('price_zscore'),
        
        (pl.col('discount_rate') / (pl.col('session_avg_discount') + 1e-6)).alias('discount_relative'),
        
        (pl.col('rating_avg') / (pl.col('session_avg_rating') + 1e-6)).alias('rating_relative'),
        
        (pl.col('review_count') / (pl.col('session_avg_reviews') + 1)).alias('review_relative'),
        
        (pl.col('rating_avg') * pl.col('discount_rate')).alias('rating_discount_score'),
        (pl.col('rating_avg') / (pl.col('price_selling') + 1)).alias('value_score'),
        
        (1 / pl.col('session_category_diversity')).alias('category_focus')
    ])
    
    return sessions

def create_cold_start_features(sessions: pl.LazyFrame) -> pl.LazyFrame:
    
    return sessions.with_columns([
        pl.col('is_new_user').fill_null(0),
        (pl.col('user_tenure_in_days') < 7).cast(pl.Int8).alias('is_very_new_user'),
        pl.col('is_rare_term').fill_null(0),
        
        pl.col('content_creation_date').is_not_null().cast(pl.Int8).alias('has_creation_date'),
        
        pl.col('price_selling').is_null().cast(pl.Int8).alias('price_missing'),
        pl.col('rating_avg').is_null().cast(pl.Int8).alias('rating_missing'),
        pl.col('review_count').is_null().cast(pl.Int8).alias('review_missing'),
        pl.col('cv_tags').is_null().cast(pl.Int8).alias('cv_tags_missing'),
        
        (pl.col('price_original') < pl.col('price_discounted')).cast(pl.Int8).alias('price_inconsistent'),
        (pl.col('discount_rate') > 0.9).cast(pl.Int8).alias('extreme_discount'),
        (pl.col('discount_rate') < 0).cast(pl.Int8).alias('negative_discount'),
        
        pl.col('rating_avg').fill_null(0).alias('rating_avg_filled'),
        pl.col('review_count').fill_null(0).alias('review_count_filled'),
        pl.col('discount_rate').fill_null(0).alias('discount_rate_filled')
    ])

def get_features(data: Dict) -> Tuple[pl.DataFrame, pl.DataFrame]:
    
    print("Feature engineering başlıyor...")
    
    print("  - Session context features...")
    train_sessions = create_session_context_features(data['train_sessions'])
    test_sessions = create_session_context_features(data['test_sessions'])
    
    print("  - Content features...")
    content_features = create_content_features_time_aware(data)
    
    print("  - User features...")
    user_features = create_user_features_time_aware(data)
    
    print("  - Term features...")
    term_features = create_term_features_time_aware(data)
    
    print("  - Interaction features...")
    interactions = create_interaction_features(data)
    
    print("  - Joining features...")
    
    train_data = (
        train_sessions
        .join(content_features, on='content_id_hashed', how='left')
        .join(user_features, on='user_id_hashed', how='left')
        .join(term_features, on='search_term_normalized', how='left')
        .join(interactions['user_content'], on=['user_id_hashed', 'content_id_hashed'], how='left')
        .join(interactions['content_term'], on=['content_id_hashed', 'search_term_normalized'], how='left')
        .join(interactions['user_term'], on=['user_id_hashed', 'search_term_normalized'], how='left')
    )
    
    test_data = (
        test_sessions
        .join(content_features, on='content_id_hashed', how='left')
        .join(user_features, on='user_id_hashed', how='left')
        .join(term_features, on='search_term_normalized', how='left')
        .join(interactions['user_content'], on=['user_id_hashed', 'content_id_hashed'], how='left')
        .join(interactions['content_term'], on=['content_id_hashed', 'search_term_normalized'], how='left')
        .join(interactions['user_term'], on=['user_id_hashed', 'search_term_normalized'], how='left')
    )
    
    print("  - Relevance features...")
    train_data = create_relevance_features(train_data)
    test_data = create_relevance_features(test_data)
    
    print("  - Session relative features...")
    train_data = create_session_relative_features(train_data)
    test_data = create_session_relative_features(test_data)
    
    print("  - Cold start features...")
    train_data = create_cold_start_features(train_data)
    test_data = create_cold_start_features(test_data)
    

    
    print("  - Collecting data...")
    train_df = train_data.collect()
    test_df = test_data.collect()
    
    print(f"\nFinal shapes:")
    print(f"  Train: {train_df.shape}")
    print(f"  Test: {test_df.shape}")
    print(f"  Features: {len(train_df.columns)}")
    
    feature_cols = [col for col in train_df.columns 
                   if col not in ['session_id', 'user_id_hashed', 'content_id_hashed', 
                                  'search_term_normalized', 'ts_hour', 'clicked', 'ordered', 
                                  'added_to_cart', 'added_to_fav', 'ranking_score']]
    
    print(f"  Usable features: {len(feature_cols)}")
    
    return train_df, test_df



