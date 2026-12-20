# CHURN ANALYTICS

## Müşteri Kaybı Tahmin ve Karar Destek Sistemi

### Projenin Amacı
Bu projenin amacı, makine öğrenmesi algoritmaları
kullanarak müşterilerin aboneliklerini iptal etme
riskini analiz etmek ve işletmelere karar desteği
sağlamaktır.

### Kullanılan Teknolojiler
- Python
- PostgreSQL
- Pandas
- Scikit-learn
- SQLAlchemy
- Psycopg2
- Streamlit
- Plotly

### Veri Seti
Telco Customer Churn veri seti kullanılmıştır.
Veri seti 7043 müşteri kaydı içermektedir.

[Kaggle Dataset](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)

### Makine Öğrenmesi Modelleri
- Logistic Regression
- Random Forest Classifier

Veriler eğitim ve test kümelerine ayrılarak modeller
eğitilmiş ve performansları karşılaştırılmıştır.

### Uygulama Özellikleri
- Genel müşteri analizi
- İnteraktif veri görselleştirme
- Model performans karşılaştırması
- Müşteri kaybı risk analizi
- Müşteri ID ile arama
- CSV sonuç indirme

### Proje Dosyaları

| Dosya | Açıklama |
|---|---|
| app.py | Streamlit kullanıcı arayüzü |
| train_model.py | Model eğitimi ve değerlendirme |
| data_preprocessing.py | Veri temizleme ve ön işleme |
| test_connection.py | PostgreSQL bağlantı testi |
| requirements.txt | Gerekli Python kütüphaneleri |

### Kurulum ve Çalıştırma

Öncelikle gerekli Python kütüphaneleri yüklenmelidir.

    pip install -r requirements.txt

PostgreSQL üzerinde customer_churn_db veritabanı
ve gerekli tablolar oluşturulmalı, veri seti
customers tablosuna aktarılmalıdır.

    python test_connection.py
    python data_preprocessing.py
    python train_model.py
    streamlit run app.py

Uygulama yerel olarak localhost:8501 adresinde çalışır.

### Güvenlik
Veritabanı şifresi kaynak kod içerisinde saklanmaz.
Kullanıcı tarafından çalışma sırasında girilir.

### Geliştirici
Lana Kasha

Üniversite veri tabanı yönetimi dersi projesi.

### Proje Demo Videosu
[YouTube Demo](https://youtu.be/czVLzeVFGmM)

### Medium Yazısı
[CHURN ANALYTICS - Proje Makalesi](https://medium.com/@240404963/python-ve-postgresql-ile-m%C3%BC%C5%9Fteri-kayb%C4%B1-tahmini-churn-analytics-542c9598a8b0)
