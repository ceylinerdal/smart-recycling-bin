# Akıllı Geri Dönüşüm Kutusu — Arduino Uno gömülü yazılımı

[English](README.md) | **Türkçe**

Arduino Uno R3 (CH340) sensörleri okur ve iki kapak servosunu sürer; cismin hangi kutuya
gideceğine laptop (`backend/`) karar verir. Kablolama, güç kuralları ve pin haritası
*"Akıllı Geri Dönüşüm Kutusu — Elektronik Yapım Planı"* (2 Aralık 2026) belgesinde.

## Sketch'ler

| Klasör | Plandaki adım | Ne test eder |
|---|---|---|
| `01_buzzer/` | 1 | D8'deki buzzer saniyede bir bip yapar (MH-FMD modülü **pasif** buzzer, `tone()` ile sürülüyor) |
| `02_ultrasonic/` | 2 | üç HC-SR04 cm yazar; boş kutu mesafesini not alın |
| `03_servo/` | 4 | bir MG996R gidip gelir; açı yazarak kapalı / açık açılarını bulun |
| `04_metal_sensor/` | 5 | D2'deki (diyotlu) LJ12A3 `METAL` / `clear` yazar |
| `smartbin/` | 6 | **asıl yazılım**: hepsi birlikte + seri protokol |

Bu sırayla, breadboard'da, her seferinde tek parça ekleyerek ilerleyin. Bir parça çalışmadan
sonraki bağlanmaz. Sonra `smartbin/smartbin.ino` dosyasını açın, `tuning` altındaki sabitleri
doldurun (kapak açıları adım 3'ten, `EMPTY_CM` / `FULL_CM` adım 2'den) ve yükleyin.

Gerçek donanımda şimdiye kadar denenenler: [TEST_LOG.md](TEST_LOG.md).

## Yükleme

1. Arduino IDE 2 (kurulu). Kart: **Tools → Board → Arduino Uno**. Port: **Tools → Port**
   (port yoksa CH340 sürücüsünü kurun, başka USB kablosu deneyin).
2. **Sketch → Include Library → Manage Libraries… → "Servo"** (Arduino) → Install.
3. **File → Open** → `.ino` dosyası → **Upload**. Serial Monitor **9600 baud**.

IDE'siz derleme kontrolü (IDE'nin içindeki CLI ile):
```powershell
& "$env:LOCALAPPDATA\Programs\Arduino IDE\resources\app\lib\backend\resources\arduino-cli.exe" compile --fqbn arduino:avr:uno firmware\smartbin
```

## Seri protokol (`backend/arduino_link.py` ile sözleşme)

9600 baud, her mesaj bir satır, `\n` ile biter.

| Yön | Satır | Anlamı |
|---|---|---|
| Arduino → laptop | `READY` | reset bitti |
| Arduino → laptop | `SENSOR,METAL` | endüktif sensör metal gördü; metal kapağı kendiliğinden açılır |
| Arduino → laptop | `DOLULUK,<m>,<p>,<k>` | metal / plastik / kağıt kutusu doluluğu, tam sayı yüzde 0–100, 2 sn'de bir |
| Arduino → laptop | `OK,<komut>` | komut kabul edildi (backend yok sayar, monitörde işe yarar) |
| laptop → Arduino | `P` | plastik kapağını aç |
| laptop → Arduino | `K` | kağıt: yalnızca bip, cisim rampanın sonuna düşer |
| laptop → Arduino | `M` | metal kapağını aç (yalnızca elle test; backend hiç göndermez) |

Backend `DOLULUK` değerlerini **tam sayı yüzde** olarak okur; bu yüzden cm'den yüzdeye
çevirmeyi firmware yapar (`EMPTY_CM` = %0, `FULL_CM` = %100). Plandaki taslak kod ham cm
gönderiyordu; bu sketch onun yerine geçer. Kapak zamanlaması bloklamaz: kapak açıkken gelen
komut kuyruğa alınır ve kapak kapanınca çalışır; iki kapak hiçbir zaman aynı anda hareket etmez.

## Laptopla test

Önce IDE'nin Serial Monitor'ünü kapatın (bir portu tek program kullanır).

```powershell
python firmware\tools\serial_console.py COM3
```
`P`, `K` ya da `M` + Enter yazın; `READY`, `DOLULUK,...` ve `SENSOR,METAL` satırlarını izleyin.
Ya da backend'in kendi seri sınıfı (`backend/arduino_link.py`, değiştirilmeden) kartla konuşsun,
kamera ve model gerekmez:
```powershell
python firmware	oolsackend_link_check.py COM3
```
Sonra tüm zincir (kamera → sınıflandırıcı → backend → Arduino):
```powershell
python -m backend.main --port COM3
```
