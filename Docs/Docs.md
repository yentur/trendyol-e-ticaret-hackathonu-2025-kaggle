# Trendyol Arama Sıralama Projesi - Geliştirme Süreci Dokümantasyonu

## Proje Genel Bakış

Bu proje, Trendyol'un e-ticaret platformunda kullanıcı arama sonuçlarının sıralamasını optimize etmek için geliştirilmiş bir Machine Learning çözümüdür. Proje, kullanıcı davranışlarını, ürün özelliklerini ve arama terimlerini analiz ederek en alakalı ürünleri üst sıralara çıkarmayı hedeflemektedir.

## Proje Mimarisi

```
trendyol/
├── feature.py          # Özellik mühendisliği fonksiyonları
├── load_data.py        # Veri yükleme ve ön işleme
├── main.py            # Ana pipeline ve model eğitimi
├── optuna.ipynb       # Hiperparametre optimizasyonu
├── solution.ipynb     # Çözüm geliştirme notebook'u
├── utils.py           # Yardımcı fonksiyonlar
├── score.py           # Performans değerlendirme metrikleri
└── requirements.txt   # Proje bağımlılıkları
```

## Geliştirme Süreci Pipeline'ı

![](img.png)

## 1. Validation Stratejisi

### Problem: Data Leakage Riski
Zaman serisi verilerinde en kritik risk, modelin gelecekten bilgi öğrenmesidir. Bu durum, gerçek dünya performansının olduğundan yüksek görünmesine neden olur.

### Çözüm: Zaman Bazlı Validation
- **Validation Timestamp:** `2025-07-10 17:00:00+00:00`
- **Strategi:** Bu zaman damgasından önceki tüm veriler eğitim için, bu zaman damgasındaki veriler ise validation için kullanıldı
- **Avantaj:** Model, geçmiş verilerle eğitilip gelecekteki bir anı tahmin ederek gerçek dünya senaryosunu simüle etti

### Doğrulama Metrikleri
- **Local Validation Score:** Yerel ortamda hesaplanan AUC skoru
- **Leaderboard Score:** Yarışma platformundaki gerçek performans
- **Tutarlılık Kontrolü:** İki skor arasındaki korelasyonun takip edilmesi

## 2. Model Seçimi Süreci

### Denenen Modeller
| Model | Avantajlar | Dezavantajlar | Final Skor |
|-------|------------|---------------|------------|
| **LightGBM** | Hızlı eğitim, düşük bellek kullanımı | Kategorik özellik desteği zayıf | Düşük |
| **XGBoost** | İyi genel performans, esnek | Kategorik encoding manuel gerekli | Düşük |
| **CatBoost** | Üstün kategorik özellik desteği | Yavaş eğitim süresi | **En Yüksek** |

### CatBoost Seçim Nedenleri
- **Kategorik Özellik Avantajı:** Veri setinde yüksek kardinaliteye sahip kategorik özellikler (user_id_hashed, content_id_hashed, kategori isimleri)
- **Otomatik Encoding:** Target Encoding ve Ordered Boosting gibi gelişmiş teknikleri otomatik uygular
- **Performans Üstünlüğü:** Diğer modellere kıyasla %5-10 daha yüksek validation skoru

### Model Parametreleri
```python
best_params = {
    'iterations': 550,
    'learning_rate': 0.032038218939289875,
    'depth': 7,
    'l2_leaf_reg': 3.962700559185838,
    'border_count': 200,
    'bagging_temperature': 0.3200680211778108,
    'random_strength': 0.00029315870423117155
}
```

## 3. Özellik Mühendisliği (Feature Engineering)

### 3.1 Session Context Features
Oturumun gerçekleştiği zaman dilimine ait özellikler:
- `hour_of_day`: Günün saati
- `day_of_week`: Haftanın günü
- `is_weekend`: Hafta sonu olup olmadığı
- `day_period`: Gün periyodu (sabah, öğleden sonra, akşam, gece)

### 3.2 Content Features
Ürünlerin statik ve dinamik özellikleri:

#### Statik Özellikler
- `category_path`: Kategori hiyerarşisi
- `attribute_type_count`: Özellik tipi sayısı
- `merchant_count`: Satıcı sayısı
- `cv_tags_word_count`: CV etiket kelime sayısı

#### Dinamik Özellikler (1d/7d/30d)
- `content_clicks_*`: Tıklanma sayıları
- `content_orders_*`: Sipariş sayıları
- `content_order_rate_*`: Sipariş oranları
- `content_search_ctr_*`: Arama CTR değerleri

#### Trend Özellikleri
- `click_trend_1d_7d`: Kısa vadeli tıklanma trendi
- `order_trend_7d_30d`: Uzun vadeli sipariş trendi
- `ctr_momentum_*`: CTR momentum değerleri

### 3.3 User Features
Kullanıcıların demografik ve davranışsal özellikleri:

#### Demografik Özellikler
- `user_age`: Kullanıcı yaşı
- `age_group`: Yaş grubu (gen_z, millennial, gen_x, boomer)
- `tenure_group`: Üyelik süresi grubu (new, regular, loyal, veteran)

#### Davranışsal Özellikler
- `user_clicks_*`: Kullanıcı tıklanma aktivitesi
- `user_orders_*`: Kullanıcı sipariş geçmişi
- `user_fashion_focus`: Moda kategorisine odaklanma oranı

### 3.4 Search Term Features
Arama terimlerinin popülerlik ve performans metrikleri:
- `term_imp_*`: Gösterim sayıları
- `term_clicks_*`: Tıklanma sayıları
- `term_ctr_*`: Tıklanma oranları
- `term_ctr_trend_*`: CTR trend değerleri
- `is_rare_term`: Nadir terim olup olmadığı

### 3.5 Interaction Features
Farklı varlıklar arası etkileşim özellikleri:

#### User-Content Interactions
- `uc_total_clicks`: Kullanıcı-içerik toplam tıklanma
- `uc_engagement_score`: Etkileşim skoru
- `uc_last_interaction`: Son etkileşim zamanı

#### Content-Term Interactions
- `ct_ctr_7d`: İçerik-terim 7 günlük CTR
- `ct_days_seen`: Görülme gün sayısı

#### User-Term Interactions
- `ut_total_imp`: Kullanıcı-terim toplam gösterim
- `ut_ctr`: Kullanıcı-terim CTR

### 3.6 Relevance Features
Arama terimi ile ürün arasındaki anlamsal yakınlık:
- `term_leaf_overlap`: Terim-kategori örtüşme oranı
- `term_cv_overlap`: Terim-CV etiket örtüşme oranı
- `has_size_info`: Beden bilgisi içerme
- `has_gender_info`: Cinsiyet bilgisi içerme
- `has_discount_intent`: İndirim niyeti içerme

### 3.7 Session-Relative Features
Ürünün oturum içindeki göreceli konumu:
- `price_percentile`: Fiyat yüzdesi
- `price_zscore`: Fiyat Z-skoru
- `rating_relative`: Göreceli puan
- `value_score`: Değer skoru

### 3.8 Cold-Start Features
Veri azlığı durumlarını yönetme:
- `is_new_user`: Yeni kullanıcı
- `is_rare_term`: Nadir terim
- `price_missing`: Fiyat bilgisi eksikliği
- `rating_missing`: Puan bilgisi eksikliği

## 4. Ranking Target Stratejisi

### Kullanıcı Satın Alma Yolculuğu
```
Tıklama → Favorilere Ekleme → Sepete Ekleme → Sipariş Verme
```

### Ağırlıklı Puanlama Sistemi
```python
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
```

### Puanlama Mantığı
- **Sipariş (12 puan):** En yüksek ticari değer
- **Sepete Ekleme (3 puan):** Güçlü satın alma niyeti
- **Favorilere Ekleme (2 puan):** Orta düzey ilgi
- **Tıklama (1 puan):** Temel etkileşim

Bu hiyerarşik yapı, modelin ticari değeri yüksek eylemleri önceliklendirmesini sağlar.

## 5. Hiperparametre Optimizasyonu

### Optuna Kullanımı
- **Arama Uzayı:** 7 farklı hiperparametre
- **Optimizasyon Metriği:** Cross-validation AUC skoru
- **Deneme Sayısı:** 50+ iterasyon
- **Sampling Stratejisi:** TPE (Tree-structured Parzen Estimator)

### Optimizasyon Parametreleri
```python
params = {
    'iterations': trial.suggest_int('iterations', 1000, 3000),
    'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
    'depth': trial.suggest_int('depth', 4, 10),
    'l2_leaf_reg': trial.suggest_float('l2_leaf_reg', 1, 10),
    'border_count': trial.suggest_int('border_count', 32, 255),
    'bagging_temperature': trial.suggest_float('bagging_temperature', 0.0, 1.0),
    'random_strength': trial.suggest_float('random_strength', 1e-9, 10, log=True)
}
```

### Manuel Fine-tuning
Optuna'nın bulduğu parametreler üzerinde domain bilgisi kullanılarak küçük ayarlamalar yapıldı.










