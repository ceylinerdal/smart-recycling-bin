# Gömülü yazılım (Arduino) — sunum notları, 29 Aralık 2026

Sunan: Ceylin. Bu bölüm 3–4 slayt ve ~3 dakika içindir; her slaydın altında konuşma metni var.

## Slayt 1 — Arduino'nun sistemdeki yeri

```
  kamera ──> laptop: görüntü işleme ──> backend (karar) ──┐
                                                          │  USB seri, 9600 baud
  metal sensörü ──┐                                       ▼
  3 × HC-SR04 ────┼──> Arduino UNO ──> 2 × MG996R servo (metal / plastik kapağı)
  buzzer <────────┘                 ──> DOLULUK %  ──> backend ──> dashboard
```

Konuşma: Laptop *ne olduğuna* karar verir, Arduino *fiziksel işi* yapar: sensörleri okur,
kapakları açar, bip çalar ve her 2 saniyede kutu doluluk yüzdelerini laptop'a yollar.
Metal için laptop'u beklemez: endüktif sensör metali görünce Arduino kapağı kendisi açar ve
laptop'a sadece haber verir. Bu yüzden laptop kapansa bile metal ayrıştırma çalışmaya devam
eder.

## Slayt 2 — Seri protokol (backend ile sözleşme)

| Yön | Satır | Anlamı |
|---|---|---|
| Arduino → laptop | `READY` | kart açıldı |
| Arduino → laptop | `SENSOR,METAL` | metal görüldü, metal kapağı açıldı |
| Arduino → laptop | `DOLULUK,m,p,k` | üç kutunun doluluğu, % 0–100, her 2 s |
| laptop → Arduino | `P` | plastik kapağını aç |
| laptop → Arduino | `K` | kağıt: sadece bip, ürün rampanın sonuna kayar |

Konuşma: Metin tabanlı, tek satırlık mesajlar. Backend'in `arduino_link.py` dosyası bu
satırları ayrıştırır; biz de firmware'i o dosyaya göre yazdık ve **backend'in kendi seri
sınıfıyla gerçek kartta doğruladık** (READY, DOLULUK, P/K → OK). Doluluk yüzdeleri
backend'in SQLite veritabanına yazılır, oradan dashboard'da canlı görünür.

## Slayt 3 — Tasarım kararları

- **Beklemesiz (non-blocking) döngü.** `delay()` yok; kapak süresi, bip süresi ve ölçüm
  zamanı `millis()` ile takip edilir. Üç ultrasonik sensör tek seferde değil, döngü başına
  bir tane okunur; böylece bir kapak komutu en fazla 30 ms bekler.
- **Metal sensörü kesme (interrupt) ile.** D2 düşen kenar kesmesi; sensör sinyali, kart
  başka iş yaparken bile kaçmaz. 1,5 s "cooldown": bir ürün = bir sinyal.
- **Kapak kuyruğu.** Bir kapak açıkken gelen komut bekletilir, kapak kapanınca çalışır;
  iki servo asla aynı anda hareket etmez (güç hattı çökmesin).
- **Pasif buzzer, kutuya göre ton.** Metal tiz (2500 Hz), plastik orta (1800 Hz), kağıt
  kalın (1200 Hz): hangi kapağın açıldığı bakmadan duyulur.
- **cm → % dönüşümü kartta.** Backend tam sayı yüzde bekler; boş kutu mesafesi = %0,
  dolu mesafesi = %100, kutu başına ayrı kalibrasyon sabiti.
- **Güç ayrımı.** Servolar 12 V adaptör + LM2596 5 V hattından, Arduino ve sensörler
  USB'den; tek ortak GND. Endüktif sensörün 12 V çıkışı diyotla D2'ye (pull-up ile LOW =
  metal).

## Slayt 4 — Test sonuçları ve durum

| Adım | Donanımda sonuç |
|---|---|
| Arduino + yükleme | ✅ |
| Buzzer (D8) | ✅ pasif modül olduğu anlaşıldı, `tone()` ile çözüldü |
| 3 × HC-SR04 | ✅ boşta ~299 cm, el 10 cm'de 6–11 cm, üç pin çifti doğru |
| Firmware + backend seri sınıfı | ✅ gerçek kartta, el 10 cm → `DOLULUK,0,0,90` |
| Güç (LM2596 sabit 5 V) | 🟡 parçalar geldi, bağlantı bekliyor |
| Servolar, kapak açıları | ⏳ |
| Metal sensör (diyotlu) | ⏳ |
| Gerçek kutuda kalibrasyon (`EMPTY_CM`, `FULL_CM`, açılar) | ⏳ |

Konuşma: Her parça planın "tek tek bağla, tek tek test et" kuralıyla ilerledi; her test
`firmware/TEST_LOG.md`'de tarih ve ölçümle kayıtlı.

## Jüriden gelebilecek sorular

- **Neden laptop karar veriyor, Arduino değil?** Görüntü işleme modeli (MobileNetV3) Arduino'ya
  sığmaz; Arduino 2 KB RAM'li 8-bit bir işlemci. Arduino ise gerçek zamanlı, kesin zamanlamalı
  işler (servo, sensör) için uygundur. İş bölümü proje planında böyle kararlaştırıldı.
- **Laptop bağlantısı koparsa?** Metal ayrıştırma sensörle sürer; plastik/kağıt komutu
  gelmediği için ürün varsayılan (kağıt) yoluna gider. Backend porta otomatik yeniden bağlanır.
- **Yanlış pozitif metal?** Sensör çelikte 4 mm, alüminyumda ~2 mm menzilli; rampa üzerinde
  sensöre temas mesafesinde geçmesi gerekir. Cooldown ile çift sayım önlenir.
- **Doluluk ölçümü ne kadar hassas?** HC-SR04 ±1–2 cm; backend 3 ölçümün medyanını alır.
  Dashboard %85 üstünde "boşalt" uyarısı verir.
- **Neden MG996R, SG90 değil?** Kapak ağırlığı ve tork; MG996R ~10 kg·cm. Bu yüzden ayrı
  5 V hattı ve 1000 µF kondansatör gerekti.
