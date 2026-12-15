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
| `05_voltcheck/` | 3 | multimetre yokken LM2596 çıkışını A0 ile okur; 5,0 ± 0,2 V beklenir (yalnız 0–5 V, 12 V tarafı asla) |
| `smartbin/` | 6 | **asıl yazılım**: hepsi birlikte + seri protokol |

Bu sırayla, breadboard'da, her seferinde tek parça ekleyerek ilerleyin. Bir parça çalışmadan
sonraki bağlanmaz. Sonra `smartbin/smartbin.ino` dosyasını açın, `tuning` altındaki sabitleri
doldurun (kapak açıları adım 4'ten, `EMPTY_CM` / `FULL_CM` adım 2'den) ve yükleyin.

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

## Breadboard kablolaması (son montaj)

Üç güç hattı, tek ortak GND (yapım planı s. 3). Eldeki parçalar: LM2596 modülü **sabit
5 V / 3 A** (potansiyometre yok, ayar gerekmez), vidalı klemensli DC-005 jak modülü,
1N4007 diyot, 1000 µF / 25 V kondansatör, 830 delikli breadboard.

| Breadboard hattı | Ne taşır | Nereden beslenir |
|---|---|---|
| üst **+** (kırmızı çizgi) | servo 5 V | LM2596 **OUT+**; 1000 µF üst + / − arasına (uzun bacak +, şeritli taraf −) |
| üst **−** (mavi çizgi) | GND | LM2596 **OUT−** |
| alt **+** | Arduino 5 V | Arduino **5V** pini |
| alt **−** | GND | Arduino **GND** pini |
| yok | 12 V | vidalı klemenslerde kalır: jak **+** → LM2596 **IN+**, jak **−** → LM2596 **IN−** |

Üst − ile alt − arasına bir jumper (ortak GND). Hattın kırmızı/mavi çizgisi ortada kesikse
iki yarıyı köprüleyin. 12 V hiçbir hatta ve Arduino pinine değmez.

| Parça | Kablolar | Nereye |
|---|---|---|
| Servo 1, metal kapağı (MG996R) | kırmızı / kahverengi / turuncu | üst + / üst − / **D9** |
| Servo 2, plastik kapağı | kırmızı / kahverengi / turuncu | üst + / üst − / **D10** |
| LJ12A3 metal sensör | kahverengi / mavi | jak **+** klemensi (12 V, LM2596 kablosunun yanına) / üst − |
| LJ12A3 metal sensör | siyah (sinyal) | 1N4007'nin **çizgili ucu**; diyotun öbür ucu → **D2** |
| HC-SR04 #1, metal kutusu | Vcc / Gnd / Trig / Echo | alt + / alt − / **D4** / **D5** |
| HC-SR04 #2, plastik kutusu | Vcc / Gnd / Trig / Echo | alt + / alt − / **D6** / **D7** |
| HC-SR04 #3, kağıt kutusu | Vcc / Gnd / Trig / Echo | alt + / alt − / **D11** / **D12** |
| MH-FMD buzzer | VCC / GND / I/O | alt + / alt − / **D8** |

Önce USB, sonra 12 V adaptör takılır; bir kabloya dokunmadan önce ikisi de çekilir. 5 V
yarısı (alt hatlar: üç HC-SR04 + buzzer) `smartbin` ile tek başına çalışır ve tornavida
gerektirmez; 12 V yarısı (servolar, metal sensör) vidalı klemens ister.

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
Üç HC-SR04 her `loop()` geçişinde bir tane okunur (her biri ≤ 30 ms), bu yüzden bir komut hiçbir
zaman üçlü taramayı beklemez. Her kutunun kendi bip tonu var (metal 2500 Hz, plastik 1800 Hz, kağıt 1200 Hz).

29 Aralık sunumunun gömülü yazılım bölümü için slayt ve konuşma notları: [docs/sunum_firmware.tr.md](docs/sunum_firmware.tr.md).

## Laptopla test

Önce IDE'nin Serial Monitor'ünü kapatın (bir portu tek program kullanır).

```powershell
python firmware\tools\serial_console.py COM3
```
`P`, `K` ya da `M` + Enter yazın; `READY`, `DOLULUK,...` ve `SENSOR,METAL` satırlarını izleyin.
Ya da backend'in kendi seri sınıfı (`backend/arduino_link.py`, değiştirilmeden) kartla konuşsun,
kamera ve model gerekmez:
```powershell
python firmware\tools\backend_link_check.py COM3
```
Sonra tüm zincir (kamera → sınıflandırıcı → backend → Arduino):
```powershell
python -m backend.main --port COM3
```
