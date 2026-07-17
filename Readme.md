# Kamu Evrak ve Yazışma Süreçleri - Akıllı Agent Destek Sistemi

Bu proje, kamu kurumlarındaki evrak kayıt, sınıflandırma ve yanıt oluşturma süreçlerini otomatize etmek için geliştirilmiş yapay zeka destekli bir karar destek sistemidir. Sistem, gelen evrakları OCR ile okur, yapay zeka modelleriyle analiz eder ve ilgili mevzuata uygun taslak metinler oluşturur.

## Özellikler

* **Akıllı Metin Çıkarımı (OCR):** Tesseract / EasyOCR kullanılarak taranmış evraklardaki (PDF/PNG/JPG) metinler dijitalleştirilir.
* **Otomatik Sınıflandırma (Classifier Agent):** Gelen evrakın türü, kategorisi, gönderen bilgisi ve tarihi yapay zeka tarafından otomatik belirlenir.
* **Öncelik Ataması:** Belgenin içeriğine göre (Acil, Yüksek, Orta, Düşük) öncelik durumları atanır.
* **Akıllı Yönlendirme (Router Agent):** Eksiksiz evraklar, ilgili departmana (İnsan Kaynakları, Mali İşler vb.) yönlendirilir.
* **Taslak Oluşturucu (Drafter Agent):** Qwen2.5 ve DeBERTa dil modelleri kullanılarak resmi yazışma kurallarına uygun taslak cevaplar üretilir.
* **Kullanıcı Dostu Arayüz:** TailwindCSS ile geliştirilmiş, anlık takip sağlayan modern web arayüzü.

## Kullanılan Teknolojiler

* **Yapay Zeka & NLP:** Qwen2.5, DeBERTa, Prompt Engineering
* **Görüntü İşleme:** EasyOCR, Tesseract
* **Geliştirme Ortamı:** Python, Jupyter Notebook
* **Arayüz:** HTML5, TailwindCSS, Vanilla JavaScript

## Proje Yapısı

\`\`\`text
├── assets/                  # Mimari şemalar ve arayüz ekran görüntüleri
├── data/
│   └── sonuclar/            # JSON formatında sınıflandırma ve yanıt çıktıları
├── frontend/                # TailwindCSS tabanlı web arayüzü
├── notebooks/
│   └── evrak_pipeline.ipynb # Veri işleme ve OCR adımları
├── src/
│   ├── model_pipeline.py    # LLM ve Agent entegrasyon kodları
│   └── prompts.py           # Sistem için özel tasarlanmış prompt şablonları
├── requirements.txt         # Proje bağımlılıkları
└── README.md
\`\`\`
