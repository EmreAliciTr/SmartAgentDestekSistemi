"""
Prompt 1: Sınıflandırma (classification)
Prompt 2: Üretken yanıt (generative response)
"""

# PROMPT 1 — SINIFLANDIRMA
PROMPT_1_SYSTEM = """Sen bir kamu kurumunun deneyimli evrak yönetim uzmanısın.
Sana verilen resmi kurum evrak metnini dikkatlice analiz edecek ve
aşağıdaki kurallara göre sınıflandıracaksın."""

PROMPT_1_USER_TEMPLATE = """Aşağıdaki kurumsal evrak metnini analiz et ve JSON formatında yanıt ver.

EVRAK METNİ
{evrak_metni}

Yanıtını SADECE şu JSON formatında ver, başka hiçbir açıklama ekleme:
{{
  "evrak_turu": "<evrak türü, örn: Mazeret İzni Dilekçesi>",
  "kategori": "<HR | FIN | ADM>",
  "hedef_birim": "<hedef birim adı>",
  "gonderen": "<gönderen kişi veya birim>",
  "oncelik": "<DÜŞÜK | ORTA | YÜKSEK | ACİL>",
  "eksiklik_var_mi": <true | false>,
  "eksiklik_aciklama": "<varsa eksiklik açıklaması, yoksa null>",
  "ilgili_mevzuat": "<ilgili kanun/yönetmelik>"
}}

Kategori kuralları:
- HR: İnsan kaynakları, izin, istifa, terfi, sağlık raporu, eğitim, sendika gibi personel işleri
- FIN: Satın alma, fatura, bütçe, ödeme, teminat, hak ediş, avans, tazminat gibi mali işler
- ADM: Bilgi edinme, itiraz, protokol, KVKK, arşiv, ruhsat, meclis kararı gibi idari işler

Öncelik kuralları:
- ACİL: Hukuki süre baskısı, KVKK ihlali, güvenlik sorunu
- YÜKSEK: Mali ödemeler, işe iade, hasar tazminat
- ORTA: İzin talepleri, form bildirimleri
- DÜŞÜK: Rutin bildirimler, adres değişikliği"""


# PROMPT 2 — ÜRETİCİ YANIT
PROMPT_2_SYSTEM = """Sen bir Türk kamu kurumunun deneyimli yazı işleri uzmanısın.
Resmi yazışma kurallarına, Türk Dil Kurumu imla kılavuzuna ve ilgili mevzuata
uygun, profesyonel ve saygılı kurumsal yazılar kaleme alıyorsun.
Yanıtların her zaman resmi yazışma formatında olmalı."""

PROMPT_2_USER_TEMPLATE = """Aşağıdaki evraka kurumsal bir yanıt yazısı hazırla.

GELEN EVRAK BİLGİLERİ
Evrak Türü    : {evrak_turu}
Gönderen      : {gonderen}
Hedef Birim   : {hedef_birim}
Tarih         : {tarih}
Kategori      : {kategori}
Öncelik       : {oncelik}
Eksiklik      : {eksiklik}
İlgili Mevzuat: {mevzuat}

Evrak İçeriği:
{evrak_metni}

Yukarıdaki evraka resmi bir kurumsal yanıt yazısı hazırla.
Yanıt şu bölümleri içermeli:
1. Başlık (kurumun adı ve birimi)
2. Sayı/Tarih/Konu satırları
3. Gönderilen makam (hitap)
4. İçerik (talebi değerlendiren, eksiklikleri belirten veya onaylayan/reddeden paragraf)
5. Eğer eksiklik varsa: talep edilen belgeler/düzeltmeler listesi
6. İlgili yasal dayanak
7. Kapanış (saygıyla/bilgilerinize) ve imza bloğu

Yazı resmi, kısa ve net olmalı. Gereksiz tekrarlardan kaçın."""


# Zero-shot sınıflandırma için etiketler

ZERO_SHOT_LABELS = [
    "insan kaynakları ve personel işleri",
    "mali işler ve satın alma",
    "idari işler ve hukuki başvurular",
    "izin ve rapor talepleri",
    "ödeme ve fatura işlemleri",
    "bilgi edinme ve vatandaş başvuruları",
    "hukuki itiraz ve dava",
    "arşiv ve dokümantasyon",
    "kurum içi yazışma ve iş birliği",
    "KVKK ve veri koruma"
]

EVRAK_TURU_LABELS = [
    "Mazeret İzni Dilekçesi",
    "Yıllık İzin Talep Formu",
    "Sağlık Raporu Bildirimi",
    "İstifa Dilekçesi",
    "Masraf Beyan Formu",
    "Adres Değişikliği Bildirimi",
    "Eğitim Katılım Talebi",
    "Doğum İzni Talebi",
    "Fazla Mesai Onay Formu",
    "Terfi/Unvan Değişikliği Talebi",
    "Ücretsiz İzin Dilekçesi",
    "Evlilik İzni Talebi",
    "Yan Hak Değişiklik Formu",
    "Referans Mektubu Talebi",
    "Refakat İzni Talebi",
    "İşe İade Dilekçesi",
    "Kıyafet Yönetmeliği İtirazı",
    "Sendika Üyelik Bildirimi",
    "Satın Alma Talep Formu",
    "Fatura İtiraz Dilekçesi",
    "Teklif Mektubu",
    "Avans Talep Formu",
    "Hak Ediş Raporu",
    "Bütçe Aktarım Talebi",
    "Hizmet Alım Sözleşmesi Taslağı",
    "Ödeme Emri Belgesi",
    "Teminat Mektubu İadesi",
    "Demirbaş Kayıt Formu",
    "Ek Bütçe Talebi",
    "Doğrudan Temin Onay Belgesi",
    "Promosyon Ödemesi İtirazı",
    "Kıdem Tazminatı Hesabı",
    "Vergi Muafiyet Belgesi",
    "Yazılım Lisansı Yenileme Talebi",
    "Taşeron Ödeme Talebi",
    "Bilgi Edinme Başvurusu",
    "Kurum İçi İş Birliği Yazısı",
    "İdari Para Cezası İtirazı",
    "Protokol Taslağı",
    "KVKK İhlal Bildirim Formu",
    "Arşiv İmha Talebi",
    "Görevlendirme Onayı",
    "Tebligat Cevap Dilekçesi",
    "Meclis Kararı İlanı",
    "Hasar Tespit ve Tazminat Talebi",
    "KVKK İlgili Kişi Başvurusu",
    "İş Yeri Açma Ruhsat Başvurusu",
    "Arşiv Devir Teslim Tutanağı"
]
