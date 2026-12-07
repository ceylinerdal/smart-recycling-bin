# Akıllı Geri Dönüşüm Kutusu (P02)

[English](README.md) | **Türkçe**

XXX497 Mühendislik Tasarımı, İstanbul Okan Üniversitesi. Atıkları **kâğıt / plastik / metal**
olarak ayıran bir kutu: bir webcam her eşyanın fotoğrafını çeker, laptop'taki sınıflandırıcı
(classifier) onu etiketler, endüktif sensör metali ikinci kez kontrol eder, Arduino Uno servo
kapakları açar ve bir dashboard her ayrıştırmayı ve doluluk seviyelerini gösterir.
SKA 12 (SDG 12, hedef 12.5).

## Görüntü işleme (`computer_vision/`)

Kutu bölmesinin bir görüntüsünü kâğıt, plastik veya metal olarak sınıflandırır
(MobileNetV3-Large, ONNX Runtime, laptop CPU'sunda ~5 ms). Kurulum, model dosyaları, veri
toplama ve eğitim: [`computer_vision/README.tr.md`](computer_vision/README.tr.md).

Backend nasıl çağırır (repo kökünden çalıştırın, ör. `python -m backend.main`):
```python
import cv2
from computer_vision.classifier import classify

result = classify(cv2.imread("chamber.jpg"))   # bölmenin BGR görüntüsü ya da dosya yolu
# {"label": "plastic", "confidence": 0.91, "scores": {"paper": 0.06, "plastic": 0.91, "metal": 0.03}}
```
Sonuç ham haldedir (eşik / threshold yok); ayrıştırma kararını backend verir.
Kurulum: `pip install -r computer_vision/requirements.txt`; takım Drive'ındaki
`classifier.onnx` ve `classifier.json` dosyalarını `computer_vision/models/` içine koyun.

## Gömülü yazılım (`firmware/`)

Arduino Uno sketch'leri: dört masa üstü test sketch'i (buzzer, ultrasonik, servo, metal
sensörü) ve backend'in beklediği seri protokolü konuşan asıl yazılım `smartbin/smartbin.ino`
(`SENSOR,METAL`, yüzde olarak `DOLULUK,<m>,<p>,<k>`; komutlar `P` / `K`).
İş sırası, yükleme adımları ve protokol tablosu: [`firmware/README.tr.md`](firmware/README.tr.md).
