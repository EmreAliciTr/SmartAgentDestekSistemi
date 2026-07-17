import json
import os
import re
import argparse
import time
from pathlib import Path
from typing import Optional

#Çıktı klasörü 
OUTPUT_DIR = Path("sonuclar")
OUTPUT_DIR.mkdir(exist_ok=True)

DATA_PATH = Path("tum_evraklar.json")


#Veri Yükleme
def load_evraklar(path: Path = DATA_PATH) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    evraklar = [
        e for e in data
        if e.get("durum") == "basarili"
        and e.get("karakter_sayisi", 0) < 5000
        and e.get("temizlenmis_metin", "").strip()
    ]
    print(f"[✓] {len(evraklar)} evrak yüklendi.")
    return evraklar


# MODEL 1: Zero-Shot Sınıflandırma
def load_classifier():
    print("[*] Sınıflandırma modeli yükleniyor...")
    try:
        from transformers import pipeline
        classifier = pipeline(
            "zero-shot-classification",
            model="cross-encoder/nli-deberta-v3-small",
            device=-1  # CPU
        )
        print("[✓] Sınıflandırma modeli hazır: cross-encoder/nli-deberta-v3-small")
        return classifier
    except Exception as e:
        print(f"[!] Model yüklenemedi: {e}")
        print("[*] Kural tabanlı sınıflandırmaya geçiliyor...")
        return None


def rule_based_classify(metin: str) -> dict:
    metin_lower = metin.lower()

    # Kategori tespiti
    hr_keywords = ["izin", "istifa", "sağlık raporu", "mazeret", "doğum", "fazla mesai",
                   "terfi", "sendika", "eğitim", "adres değişikliği", "yan hak",
                   "referans mektubu", "refakat", "işe iade", "kıyafet", "ücretsiz izin"]
    fin_keywords = ["satın alma", "fatura", "bütçe", "ödeme", "teminat", "hak ediş",
                    "avans", "tazminat", "promosyon", "demirbaş", "yazılım lisans",
                    "taşeron", "doğrudan temin", "vergi muafiyet", "kıdem"]
    adm_keywords = ["bilgi edinme", "itiraz", "protokol", "kvkk", "arşiv", "ruhsat",
                    "meclis kararı", "görevlendirme", "tebligat", "imha"]

    hr_score = sum(1 for k in hr_keywords if k in metin_lower)
    fin_score = sum(1 for k in fin_keywords if k in metin_lower)
    adm_score = sum(1 for k in adm_keywords if k in metin_lower)

    if hr_score >= fin_score and hr_score >= adm_score:
        kategori = "HR"
    elif fin_score >= adm_score:
        kategori = "FIN"
    else:
        kategori = "ADM"

    # Evrak türü tespiti (Konu satırından)
    evrak_turu = "Bilinmiyor"
    konu_match = re.search(r"Konu[:\s]+(.+?)(?:\n|$)", metin, re.IGNORECASE)
    if konu_match:
        evrak_turu = konu_match.group(1).strip()

    # Hedef birim tespiti (ilk satır genellikle birim adı)
    satirlar = [s.strip() for s in metin.strip().split("\n") if s.strip()]
    hedef_birim = satirlar[0] if satirlar else "Belirtilmemiş"

    # Gönderen tespiti
    gonderen = "Belirtilmemiş"
    gonderen_match = re.search(r"GÖNDEREN.*?:\s*\n(.+?)(?:\n|$)", metin, re.IGNORECASE | re.DOTALL)
    if gonderen_match:
        gonderen = gonderen_match.group(1).strip()

    # Tarih tespiti
    tarih = "Belirtilmemiş"
    tarih_match = re.search(r"Tarih[:\s]+(\d{2}\.\d{2}\.\d{4})", metin, re.IGNORECASE)
    if tarih_match:
        tarih = tarih_match.group(1)

    # Öncelik tespiti
    acil_keywords = ["kvkk ihlal", "siber saldırı", "acil", "hukuki süre", "72 saat", "ihlal"]
    yuksek_keywords = ["işe iade", "tazminat", "ödeme", "hasar", "fatura itiraz"]
    oncelik = "DÜŞÜK"
    if any(k in metin_lower for k in acil_keywords):
        oncelik = "ACİL"
    elif any(k in metin_lower for k in yuksek_keywords):
        oncelik = "YÜKSEK"
    elif kategori == "FIN":
        oncelik = "ORTA"

    # Eksiklik tespiti
    eksiklik_var = False
    eksiklik_aciklama = None
    eksiklik_keywords = ["eksik", "imza", "ek belge", "belirtilmemiş", "rapor eksik", "onay eksik"]
    for k in eksiklik_keywords:
        if k in metin_lower:
            eksiklik_var = True
            eksiklik_aciklama = f"Metinde '{k}' ifadesine rastlandı"
            break

    return {
        "evrak_turu": evrak_turu,
        "kategori": kategori,
        "hedef_birim": hedef_birim,
        "gonderen": gonderen,
        "tarih": tarih,
        "oncelik": oncelik,
        "eksiklik_var_mi": eksiklik_var,
        "eksiklik_aciklama": eksiklik_aciklama,
        "ilgili_mevzuat": "Belirtilmemiş",
        "yontem": "kural_tabanlı"
    }


def classify_with_model(classifier, metin: str, evrak_id: str) -> dict:
    """Zero-shot model ile sınıflandırma (Prompt 1)."""
    from prompts import ZERO_SHOT_LABELS, EVRAK_TURU_LABELS

    # Önce kural tabanlı temel bilgileri al
    base = rule_based_classify(metin)

    # Kategori için zero-shot
    kategori_map = {
        "insan kaynakları ve personel işleri": "HR",
        "izin ve rapor talepleri": "HR",
        "mali işler ve satın alma": "FIN",
        "ödeme ve fatura işlemleri": "FIN",
        "bilgi edinme ve vatandaş başvuruları": "ADM",
        "hukuki itiraz ve dava": "ADM",
        "idari işler ve hukuki başvurular": "ADM",
        "arşiv ve dokümantasyon": "ADM",
        "kurum içi yazışma ve iş birliği": "ADM",
        "KVKK ve veri koruma": "ADM"
    }

    # Metin çok uzunsa kırpar
    metin_kisaltilmis = metin[:512] if len(metin) > 512 else metin

    try:
        # Kategori sınıflandırması
        kat_result = classifier(
            metin_kisaltilmis,
            ZERO_SHOT_LABELS[:6],  # CPU için ilk 6 etiket
            multi_label=False
        )
        en_iyi_etiket = kat_result["labels"][0]
        kategori = kategori_map.get(en_iyi_etiket, base["kategori"])

        # Evrak türü sınıflandırması
        tur_result = classifier(
            metin_kisaltilmis,
            EVRAK_TURU_LABELS[:10],  # CPU için ilk 10
            multi_label=False
        )
        evrak_turu = tur_result["labels"][0]

        base["kategori"] = kategori
        base["evrak_turu"] = evrak_turu
        base["yontem"] = "zero_shot_nli"
        base["kategori_skor"] = round(kat_result["scores"][0], 3)

    except Exception as e:
        print(f"  [!] Evrak {evrak_id} model hatası: {e} → kural tabanlı kullanılıyor")
        base["yontem"] = "kural_tabanlı_fallback"

    return base


# MODEL 2: Üretken Yanıt (Qwen)
def load_generator(model_name: str = "Qwen/Qwen2.5-0.5B-Instruct"):
    print(f"[*] Üretken model yükleniyor: {model_name}")
    try:
        from transformers import AutoTokenizer, AutoModelForCausalLM
        import torch

        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float32,  # CPU için float32
            device_map="cpu",
            trust_remote_code=True
        )
        model.eval()
        print(f"[✓] Üretken model hazır: {model_name}")
        return tokenizer, model
    except Exception as e:
        print(f"[!] Üretken model yüklenemedi: {e}")
        return None, None


def generate_response(tokenizer, model, sinif_sonucu: dict, evrak_metni: str) -> str:
    from prompts import PROMPT_2_SYSTEM, PROMPT_2_USER_TEMPLATE
    import torch

    user_prompt = PROMPT_2_USER_TEMPLATE.format(
        evrak_turu=sinif_sonucu.get("evrak_turu", "Bilinmiyor"),
        gonderen=sinif_sonucu.get("gonderen", "Bilinmiyor"),
        hedef_birim=sinif_sonucu.get("hedef_birim", "İlgili Birim"),
        tarih=sinif_sonucu.get("tarih", "Belirtilmemiş"),
        kategori=sinif_sonucu.get("kategori", "ADM"),
        oncelik=sinif_sonucu.get("oncelik", "ORTA"),
        eksiklik=sinif_sonucu.get("eksiklik_aciklama") or "Yok",
        mevzuat=sinif_sonucu.get("ilgili_mevzuat", "Belirtilmemiş"),
        evrak_metni=evrak_metni[:600]  # Token limiti için kırp
    )

    messages = [
        {"role": "system", "content": PROMPT_2_SYSTEM},
        {"role": "user", "content": user_prompt}
    ]

    # Chat template uygular
    try:
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        model_inputs = tokenizer([text], return_tensors="pt")

        with torch.no_grad():
            generated_ids = model.generate(
                **model_inputs,
                max_new_tokens=400,
                temperature=0.7,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id
            )

        # Sadece yeni tokenleri decode et
        generated_ids = [
            output_ids[len(input_ids):]
            for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
        ]
        response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
        return response.strip()

    except Exception as e:
        return f"[Yanıt üretme hatası: {e}]"


def template_response(sinif_sonucu: dict, evrak_metni: str) -> str:
    evrak_turu = sinif_sonucu.get("evrak_turu", "Evrak")
    gonderen = sinif_sonucu.get("gonderen", "İlgili Kişi/Birim")
    hedef_birim = sinif_sonucu.get("hedef_birim", "İlgili Birim")
    tarih = sinif_sonucu.get("tarih", "—")
    oncelik = sinif_sonucu.get("oncelik", "ORTA")
    eksiklik = sinif_sonucu.get("eksiklik_aciklama")
    mevzuat = sinif_sonucu.get("ilgili_mevzuat", "İlgili mevzuat")

    eksiklik_blok = ""
    if sinif_sonucu.get("eksiklik_var_mi") and eksiklik:
        eksiklik_blok = f"""
Ancak talebinizin değerlendirilebilmesi için aşağıdaki eksik bilgi/belgenin
tamamlanması gerekmektedir:
  • {eksiklik}

Söz konusu eksikliğin tamamlanarak yeniden başvuruda bulunulması hususunu
bilgilerinize sunarız."""
    else:
        eksiklik_blok = f"""
Talebiniz ilgili mevzuat ({mevzuat}) kapsamında değerlendirilerek
gerekli işlemler başlatılacaktır. Süreç hakkında tarafınıza bilgi verilecektir."""

    oncelik_not = ""
    if oncelik in ("ACİL", "YÜKSEK"):
        oncelik_not = f"\n\nNOT: Bu evrak {oncelik} öncelikli olarak işleme alınmıştır."

    yanit = f"""KURUM ÜNVANI
İlgili Birim: {hedef_birim}

Sayı  : —
Konu  : {evrak_turu} Hk.
Tarih : {tarih}

                                        {gonderen.upper()}'A

İlgi  : {tarih} tarihli {evrak_turu}.

Kurumumuza iletmiş olduğunuz {evrak_turu.lower()} incelenmiştir.{eksiklik_blok}{oncelik_not}

                                        Saygılarımızla,

                                        {hedef_birim}
                                        [Yetkili İmza / Mühür]"""

    return yanit

def run_siniflandirma(evraklar: list[dict], use_model: bool = True) -> list[dict]:
    """Prompt 1 — Tüm evrakları sınıflandır."""
    print("\n" + "="*60)
    print("AŞAMA 1: SINIFLANDIRMA (Prompt 1)")
    print("="*60)

    classifier = None
    if use_model:
        classifier = load_classifier()

    sonuclar = []
    for i, evrak in enumerate(evraklar, 1):
        evrak_id = evrak.get("evrak_id", f"#{i}")
        metin = evrak.get("temizlenmis_metin", "")

        print(f"\n[{i}/{len(evraklar)}] Evrak ID: {evrak_id}")

        if classifier:
            sinif = classify_with_model(classifier, metin, evrak_id)
        else:
            sinif = rule_based_classify(metin)

        sonuc = {
            "evrak_id": evrak_id,
            "orijinal_dosya": evrak.get("orijinal_dosya_yolu", ""),
            "siniflandirma": sinif,
            "islendi": True
        }
        sonuclar.append(sonuc)

        print(f"  Tür     : {sinif['evrak_turu']}")
        print(f"  Kategori: {sinif['kategori']} | Öncelik: {sinif['oncelik']}")
        print(f"  Yöntem  : {sinif.get('yontem', 'bilinmiyor')}")

    cikti_yolu = OUTPUT_DIR / "siniflandirma.json"
    with open(cikti_yolu, "w", encoding="utf-8") as f:
        json.dump(sonuclar, f, ensure_ascii=False, indent=2)
    print(f"\n[✓] Sınıflandırma sonuçları kaydedildi: {cikti_yolu}")

    return sonuclar


def run_yanit_uretimi(
    evraklar: list[dict],
    sinif_sonuclari: list[dict],
    model_name: str = "Qwen/Qwen2.5-0.5B-Instruct",
    use_model: bool = True,
    max_evrak: Optional[int] = None
) -> list[dict]:
    """Prompt 2 — Sınıflandırılmış evraklar için yanıt üret."""
    print("\n" + "="*60)
    print("AŞAMA 2: YANIT ÜRETİMİ (Prompt 2)")
    print("="*60)

    tokenizer, gen_model = None, None
    if use_model:
        tokenizer, gen_model = load_generator(model_name)

    evrak_map = {str(e["evrak_id"]): e for e in evraklar}

    sonuclar = []
    islenecekler = sinif_sonuclari[:max_evrak] if max_evrak else sinif_sonuclari

    for i, sinif_sonuc in enumerate(islenecekler, 1):
        evrak_id = sinif_sonuc["evrak_id"]
        evrak = evrak_map.get(str(evrak_id), {})
        metin = evrak.get("temizlenmis_metin", "")
        sinif = sinif_sonuc.get("siniflandirma", {})

        print(f"\n[{i}/{len(islenecekler)}] Evrak ID: {evrak_id} | {sinif.get('evrak_turu', '?')}")

        t0 = time.time()
        if gen_model and tokenizer:
            yanit = generate_response(tokenizer, gen_model, sinif, metin)
            yontem = f"model:{model_name}"
        else:
            yanit = template_response(sinif, metin)
            yontem = "sablon_tabanlı"

        sure = round(time.time() - t0, 2)
        print(f"  Yanıt üretildi ({sure}s, yöntem: {yontem})")
        print(f"  İlk satır: {yanit.split(chr(10))[0][:60]}...")

        sonuc = {
            "evrak_id": evrak_id,
            "evrak_turu": sinif.get("evrak_turu", "?"),
            "kategori": sinif.get("kategori", "?"),
            "oncelik": sinif.get("oncelik", "?"),
            "gonderen": sinif.get("gonderen", "?"),
            "yanit_metni": yanit,
            "yanit_yontemi": yontem,
            "sure_saniye": sure
        }
        sonuclar.append(sonuc)

    cikti_yolu = OUTPUT_DIR / "yanitlar.json"
    with open(cikti_yolu, "w", encoding="utf-8") as f:
        json.dump(sonuclar, f, ensure_ascii=False, indent=2)
    print(f"\n[✓] Yanıtlar kaydedildi: {cikti_yolu}")

    return sonuclar


def ozet_rapor(sinif_sonuclari: list[dict], yanit_sonuclari: list[dict]):
    """İşlem özeti."""
    print("\n" + "="*60)
    print("ÖZET RAPOR")
    print("="*60)

    kategori_sayim = {"HR": 0, "FIN": 0, "ADM": 0}
    oncelik_sayim = {"ACİL": 0, "YÜKSEK": 0, "ORTA": 0, "DÜŞÜK": 0}

    for s in sinif_sonuclari:
        kat = s["siniflandirma"].get("kategori", "?")
        onc = s["siniflandirma"].get("oncelik", "?")
        if kat in kategori_sayim:
            kategori_sayim[kat] += 1
        if onc in oncelik_sayim:
            oncelik_sayim[onc] += 1

    print(f"\nToplam Evrak  : {len(sinif_sonuclari)}")
    print(f"Yanıt Üretilen: {len(yanit_sonuclari)}")
    print("\nKategori Dağılımı:")
    for k, v in kategori_sayim.items():
        bar = "█" * v
        print(f"  {k:5}: {v:3} {bar}")
    print("\nÖncelik Dağılımı:")
    for k, v in oncelik_sayim.items():
        print(f"  {k:8}: {v}")

    print(f"\n[✓] Sonuçlar 'sonuclar/' klasöründe.")


def main():
    parser = argparse.ArgumentParser(description="Evrak Sınıflandırma + Yanıt Üretme")
    parser.add_argument(
        "--mode",
        choices=["siniflandir", "yanit", "hepsi", "test"],
        default="hepsi",
        help="Çalıştırma modu"
    )
    parser.add_argument(
        "--model",
        default="Qwen/Qwen2.5-0.5B-Instruct",
        help="Yanıt üretme modeli (HuggingFace model adı)"
    )
    parser.add_argument(
        "--no-model",
        action="store_true",
        help="Model indirmeden kural/şablon tabanlı çalış"
    )
    parser.add_argument(
        "--max",
        type=int,
        default=None,
        help="İşlenecek maksimum evrak sayısı"
    )
    parser.add_argument(
        "--id",
        type=str,
        default=None,
        help="Test modunda: belirli bir evrak ID'si"
    )
    args = parser.parse_args()

    use_model = not args.no_model
    evraklar = load_evraklar()

    if args.max:
        evraklar = evraklar[:args.max]

    if args.mode == "test":
        # Tek evrak test
        if args.id:
            evraklar = [e for e in evraklar if str(e["evrak_id"]) == str(args.id)]
            if not evraklar:
                print(f"[!] Evrak ID '{args.id}' bulunamadı.")
                return
        else:
            evraklar = evraklar[:3]

        print(f"[TEST MODU] {len(evraklar)} evrak işlenecek\n")
        sinif_sonuclari = run_siniflandirma(evraklar, use_model=use_model)
        yanit_sonuclari = run_yanit_uretimi(
            evraklar, sinif_sonuclari,
            model_name=args.model,
            use_model=use_model,
            max_evrak=len(evraklar)
        )
        
        print("\n" + "="*60)
        print("TEST SONUÇLARI")
        print("="*60)
        for y in yanit_sonuclari:
            print(f"\n── Evrak {y['evrak_id']} [{y['kategori']} | {y['oncelik']}] ──")
            print(y["yanit_metni"][:500])
            print("...")

    elif args.mode == "siniflandir":
        run_siniflandirma(evraklar, use_model=use_model)

    elif args.mode == "yanit":
        # Önceden sınıflandırılmış sonuçları yükle
        sinif_dosya = OUTPUT_DIR / "siniflandirma.json"
        if not sinif_dosya.exists():
            print("[!] Önce '--mode siniflandir' çalıştırın.")
            return
        with open(sinif_dosya, "r", encoding="utf-8") as f:
            sinif_sonuclari = json.load(f)
        run_yanit_uretimi(
            evraklar, sinif_sonuclari,
            model_name=args.model,
            use_model=use_model,
            max_evrak=args.max
        )

    elif args.mode == "hepsi":
        sinif_sonuclari = run_siniflandirma(evraklar, use_model=use_model)
        yanit_sonuclari = run_yanit_uretimi(
            evraklar, sinif_sonuclari,
            model_name=args.model,
            use_model=use_model,
            max_evrak=args.max
        )
        ozet_rapor(sinif_sonuclari, yanit_sonuclari)


if __name__ == "__main__":
    main()
