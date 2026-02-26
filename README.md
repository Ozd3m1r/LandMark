# Landmark Recognition System

Görüntü tabanlı yer tanıma ve geri getirme sistemi. ResNet-50 embedding'leri kullanarak cosine similarity ile konum eşleştirmesi yapan production-ready sistem.

## Özellikler

- **Deep Learning Model**: ResNet-50 (ImageNet pretrained)
- **Similarity Search**: Cosine similarity ile hızlı arama
- **Confidence Strategies**: 3 farklı güven stratejisi (Fixed, Adaptive, Margin)
- **Open-Set Recognition**: Bilinmeyen konumlar için UNKNOWN döndürme
- **Batch Processing**: Toplu işlem desteği
- **Comprehensive Testing**: 19 kapsamlı test + 2 temel test

## Gereksinimler

- Python 3.10+
- PyTorch
- OpenCV (cv2)
- NumPy
- PIL (Pillow)
- matplotlib
- pytest (test için)

## Kurulum

### 1. Bağımlılıkları Yükleyin

```bash
pip install torch torchvision opencv-python numpy pillow matplotlib pytest
```

### 2. Kurulum Kontrolü

```bash
python -c "import torch, cv2, numpy as np; print('All dependencies installed successfully')"
```

### 3. Proje Yapısını Kontrol Edin

```
Dataset/
├── extract_embeddings.py     # Embedding çıkarma
├── build_index.py           # Index oluşturma
├── search.py               # Arama sistemi
├── evaluate.py            # Değerlendirme
├── Anitkabir/
│   ├── Gallery/           # Referans görüntüler
│   └── Query/            # Test görüntüleri
├── BuckinghamPalace/
├── EiffelTower/
└── ... (diğer landmark'lar)
```

## Index Oluşturma

### 1. Embedding Çıkarma

Tüm görüntülerin embedding'lerini çıkarın:

```bash
python extract_embeddings.py
```

**Bu script:**
- Gallery ve Query klasörlerini otomatik tarar
- ResNet-50 ile 2048-boyutlu feature vector'ler çıkarır
- Sonuçları `embeddings/` klasörüne kaydeder
- Cache sistemi ile hızlandırma sağlar

**Çıktı dosyaları:**
- `embeddings/gallery_embeddings.npy`
- `embeddings/gallery_landmark_ids.npy` 
- `embeddings/query_embeddings.npy`
- `embeddings/query_landmark_ids.npy`

### 2. Index Validasyonu

Gallery dosyalarını kontrol edin:

```bash
python build_index.py
```

**Bu script:**
- Gallery klasörlerindeki görüntüleri validate eder
- Bozuk dosyaları tespit eder
- Index hazırlık durumunu rapor eder

## Arama

### Temel Kullanım

#### Tek Görüntü Arama

```bash
python search.py --query "Anitkabir/Query/image.jpg"
```

#### Klasör Arama (Batch)

```bash
python search.py --query "Anitkabir/Query/" --topk 5
```

### Confidence Strategies

#### Fixed Strategy (Sabit Eşik)

```bash
python search.py --query image.jpg --strategy fixed --threshold 0.75
```

#### Adaptive Strategy (Veri Seti İstatistikleri)

```bash
python search.py --query image.jpg --strategy adaptive
```

#### Margin Strategy (Top1-Top2 Farkı)

```bash
python search.py --query image.jpg --strategy margin
```

### Çıktı Formatları

#### JSON Çıktı

```bash
python search.py --query image.jpg --output results.json
```

#### Verbose Mode

```bash
python search.py --query image.jpg --verbose --benchmark
```

### Konfigürasyon Yönetimi

```bash
# Mevcut ayarları göster
python search.py --config-show

# Eşik değerini değiştir
python search.py --config-set similarity_threshold 0.8

# Ayarları sıfırla
python search.py --config-reset
```

### Örnek Çıktılar

```
Query: Anitkabir/Query/test_image.jpg
Status: KNOWN
Confidence: 0.833
Top 3 Results:
1. Anitkabir (similarity: 0.833)
2. PalaceOfWestminster (similarity: 0.654)
3. BuckinghamPalace (similarity: 0.432)
```

```
Query: unknown_landmark.jpg
Status: UNKNOWN
Confidence: 0.234
Reason: Low confidence (threshold: 0.5)
```

## Değerlendirme

### Temel Performans Metrikleri

```bash
python evaluate.py
```

**Hesaplanan metrikler:**
- Recall@1, Recall@5, Recall@10
- mAP (mean Average Precision)
- Multiple true matches desteği

### Kapsamlı Test Paketi

```bash
python extended_tests.py
```

**19 test içerir:**
- Recall@K hesaplama testleri
- mAP hesaplama testleri
- Edge case testleri
- Confidence estimation testleri
- Performance benchmark'ları

### Temel Unit Testler

```bash
python -m pytest test/test.py -v
```

**2 temel test:**
- Basic functionality test
- Multiple matches test

### Senaryo Bazlı Analiz

```bash
python scenario_analysis.py
```

**Analiz kategorileri:**
- Brightness analysis (bright/medium/dark)
- Contrast analysis (high/medium/low)
- Color variance analysis
- Görsel özellik tabanlı kategorization

### Veri Sızıntısı Kontrolü

```bash
python check_data_leakage.py
```

**Kontroller:**
- Perceptual hash similarity
- Histogram correlation
- Gallery/Query set overlap detection

## Performans Sonuçları

```
Recall@1:  93.8%
Recall@5:  100%
Recall@10: 100%
mAP:       75.9%

Memory Usage: ~150MB
Average Search Time: ~2.3ms
Test Success Rate: 89.5% (17/19 tests passed)
Data Leakage: 0 detected
```

### Senaryo Performansı

| Kategori | Recall@1 | Özellik |
|----------|----------|---------|
| High color variance | 100% | En iyi performans |
| High contrast | 100% | Çok iyi |
| Medium brightness | 92.3% | İyi |
| Medium color variance | 80% | Orta |

## Gelişmiş Özellikler

### Confidence Strategies Detayı

- **FIXED**: Absolute similarity threshold (varsayılan: 0.5)
- **ADAPTIVE**: Gallery ortalaması + std_dev * multiplier
- **MARGIN**: Top1 ve Top2 arasındaki fark eşiği

### Cache Sistemi

- Base64 encoding ile görüntü cache
- Embedding cache ile hızlandırma
- `cache/` klasöründe saklanır

### GPU Desteği

- CUDA otomatik detection
- Batch processing ile GPU optimizasyonu
- CPU fallback desteği

## Sorun Giderme

### Yaygın Hatalar

1. **"No embeddings found"**: Önce `extract_embeddings.py` çalıştırın
2. **"CUDA out of memory"**: BATCH_SIZE'ı küçültün
3. **"Image load error"**: Görüntü formatını kontrol edin

### Debug Modu

```bash
python search.py --query image.jpg --verbose --benchmark
```

### Test ile Doğrulama

```bash
# Hızlı sistem testi
python -m pytest test/test.py

# Kapsamlı test
python extended_tests.py
```

## Dosya Yapısı

```
Dataset/
├── extract_embeddings.py      # Ana embedding çıkarma sistemi
├── build_index.py             # Gallery validation
├── search.py                  # CLI arama arayüzü
├── evaluate.py                # Temel performans metrikleri
├── extended_tests.py          # 19 kapsamlı test
├── check_data_leakage.py      # Veri sızıntısı kontrolü
├── scenario_analysis.py       # Senaryo hata analizi
├── embeddings/                # Çıktı embedding'leri
├── cache/                     # Cache dosyaları
├── test/                      # Unit testler
└── [Landmark folders]/        # Veri seti
```

## Kullanım Senaryoları

### 1. Hızlı Test

```bash
# Sistem hızlı test
python extract_embeddings.py
python search.py --query "Anitkabir/Query/" --topk 3
```

### 2. Production Deployment

```bash
# Full pipeline
python extract_embeddings.py
python build_index.py
python evaluate.py
python search.py --query your_image.jpg --strategy adaptive
```

### 3. Performance Analysis

```bash
# Kapsamlı analiz
python extended_tests.py
python scenario_analysis.py
python check_data_leakage.py
```

## Destek

Herhangi bir sorun yaşarsanız:
1. [extended_tests.py](extended_tests.py) ile sistem testini çalıştırın
2. [check_data_leakage.py](check_data_leakage.py) ile veri kontrolü yapın
3. Verbose mode ile debug bilgilerini inceleyin

---
**© 2026 Landmark Recognition System - Production Ready**
