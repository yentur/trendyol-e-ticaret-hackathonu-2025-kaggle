
import polars as pl

def load_data_lazy(data_path: str = "data"):
    print("Veri dosyaları lazy loading ile yükleniyor...")
    
    data = {
        'train_sessions': pl.scan_parquet(f'{data_path}/train_sessions.parquet'),
        'test_sessions': pl.scan_parquet(f'{data_path}/test_sessions.parquet'),
        'content_metadata': pl.scan_parquet(f'{data_path}/content/metadata.parquet'),
        'content_price_data': pl.scan_parquet(f'{data_path}/content/price_rate_review_data.parquet'),
        'content_search_log': pl.scan_parquet(f'{data_path}/content/search_log.parquet'),
        'content_sitewide_log': pl.scan_parquet(f'{data_path}/content/sitewide_log.parquet'),
        'content_top_terms_log': pl.scan_parquet(f'{data_path}/content/top_terms_log.parquet'),
        'user_metadata': pl.scan_parquet(f'{data_path}/user/metadata.parquet'),
        'user_search_log': pl.scan_parquet(f'{data_path}/user/search_log.parquet'),
        'user_sitewide_log': pl.scan_parquet(f'{data_path}/user/sitewide_log.parquet'),
        'user_fashion_search_log': pl.scan_parquet(f'{data_path}/user/fashion_search_log.parquet'),
        'user_fashion_sitewide_log': pl.scan_parquet(f'{data_path}/user/fashion_sitewide_log.parquet'),
        'user_top_terms_log': pl.scan_parquet(f'{data_path}/user/top_terms_log.parquet'),
        'term_search_log': pl.scan_parquet(f'{data_path}/term/search_log.parquet')
    }
    extra_cols = ['clicked', 'ordered', 'added_to_cart', 'added_to_fav']
    test_aligned = data['test_sessions'].with_columns([
        pl.lit(None).cast(pl.Int64).alias(col) for col in extra_cols
    ])
    train_cols = data['train_sessions'].columns
    test_aligned = test_aligned.select(train_cols)
    data['sessions'] = pl.concat([data['train_sessions'], test_aligned], how="vertical")
    
    return data