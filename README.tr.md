# Akıllı Geri Dönüşüm Kutusu (P02)

[English](README.md) | **Türkçe**

XXX497 Mühendislik Tasarımı, İstanbul Okan Üniversitesi. Atıkları **kâğıt / plastik / metal**
olarak ayıran bir kutu: bir webcam her eşyanın fotoğrafını çeker, laptop'taki sınıflandırıcı
(classifier) onu etiketler, endüktif sensör metali ikinci kez kontrol eder, Arduino Uno servo
kapakları açar ve bir dashboard her ayrıştırmayı ve doluluk seviyelerini gösterir.
SKA 12 (SDG 12, hedef 12.5).

## Görüntü işleme (`computer_vision/`)

Kutu bölmesini izler, atılan her eşyayı bulur ve kâğıt, plastik veya metal olarak etiketler
(MobileNetV3-Large, ONNX Runtime). Eşya görünür -> yaklaşık 0,2 sn'de tek bir JSON mesajı;
görüntüde yüz varsa o kare hiç işlenmez (KVKK). Kurulum, model dosyaları, veri toplama ve
eğitim: [`computer_vision/README.tr.md`](computer_vision/README.tr.md).

**Backend nasıl kullanır:** `backend/main.py` canlı vision pipeline'ını aynı programda
çalıştırır (kamera, yüz koruması, eşya algılama, sınıflandırıcı) ve her eşya için bir sonuç alır:
```python
import computer_vision.classifier  # model / ayar yollarını ayarlar
from smartbin_vision import CallbackSink, build_pipeline

pipe = build_pipeline(sink=CallbackSink(handle_result))   # her eşyada handle_result(result)
pipe.run()
# result.label: "paper" / "plastic" / "metal" / "uncertain", ayrıca confidence, probs, latency_ms ...
```
Repo kökünden çalıştırın: `python -m backend.main` (kamera) ya da kamerasız test için
`python -m backend.main --folder <görüntüler>`. `uncertain`, vision'ın emin olmadığı
anlamına gelir; backend o zaman metal sensörüne / varsayılan kurala göre karar verir.
Mesaj formatı ve kurallar:
[`computer_vision/docs/backend_contract.md`](computer_vision/docs/backend_contract.md).

Kamera yok, tek bir fotoğraf mı var? `from computer_vision.classifier import classify` ->
`classify("foto.jpg")` ham en yüksek sınıfı verir (eşik yok, yüz koruması yok).

Kurulum: `pip install -r computer_vision/requirements.txt`; takım Drive'ındaki
`classifier.onnx` dosyasını `computer_vision/models/` içine koyun (git için büyük;
`classifier.json` zaten orada).

## Gömülü yazılım (`firmware/`)

Arduino Uno sketch'leri: dört masa üstü test sketch'i (buzzer, ultrasonik, servo, metal
sensörü) ve backend'in beklediği seri protokolü konuşan asıl yazılım `smartbin/smartbin.ino`
(`SENSOR,METAL`, yüzde olarak `DOLULUK,<m>,<p>,<k>`; komutlar `P` / `K`).
İş sırası, yükleme adımları ve protokol tablosu: [`firmware/README.tr.md`](firmware/README.tr.md).
