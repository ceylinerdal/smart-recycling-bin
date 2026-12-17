# smartbin-vision

[English](README.md) | **Türkçe**

**Akıllı Geri Dönüşüm Kutusu (P02)** projesinin görüntü işleme ve sınıflandırma (vision &
classification) alt sistemi. Tek bir soruyu cevaplar: *giriş bölmesindeki atık kâğıt mı,
plastik mi, metal mi?* **Windows** ve **macOS** üzerinde (Linux / Raspberry Pi'de de) aynı
şekilde çalışır. Takım reposunda bu klasörün adı `computer_vision/`.

```
kamera ─► gizlilik koruması ─► ROI kesimi ─► tetik ─► sınıflandırıcı ─► güven kontrolü ─► sonuç
 (USB)    (yüzlü kareyi at)    (bölme)    (eşya durdu)  (ONNX)        (≤2 tekrar çekim)  (JSON → backend)
```

Bu modülün **yapmadığı** işler: seri port, servolar, son ayrıştırma kararı, dashboard için
loglama, dashboard'un kendisi. Bunlar backend, elektronik ve arayüz (UI) ekiplerine ait.

> Proje bağlamı, kararlar ve yapay zekâ destekli çalışma kuralları: `CLAUDE.md`.

## 1. Takım için hızlı başlangıç: `classify()`

### Kurulum
Python 3.11 veya 3.12. Sadece çalışma zamanı kütüphaneleri (PyTorch gerekmez):
```bash
pip install -r computer_vision/requirements.txt
```

### Model dosyaları
Takım Drive'ındaki iki dosyayı `computer_vision/models/` içine koyun:
```
computer_vision/models/classifier.onnx   eğitilmiş model (git'e girmez, ~16 MB)
computer_vision/models/classifier.json   sınıf sırası, giriş boyutu, model sürümü
```
Dosyalar yoksa `classify()`, nereye konmaları gerektiğini söyleyen bir `FileNotFoundError` verir.
İki dosyayı **her zaman aynı export'tan** kopyalayın: `.json` kendi `.onnx` dosyasının SHA-256'sını
tutar; farklıysa `smartbin doctor` (veya başlangıçta bir uyarı) `MISMATCH` bildirir.

### Örnek
**Takım reposunun kökünden** çalıştırın (`computer_vision` böylece import edilebilir):
```python
import cv2
from computer_vision.classifier import classify

chamber = cv2.imread("chamber.jpg")      # bölmenin OpenCV BGR görüntüsü
result = classify(chamber)               # dosya yolu da olur: classify("chamber.jpg")
print(result["label"], result["confidence"])
```
Backend script'lerini kökten modül olarak başlatın (`python -m backend.main`) ya da kök
klasörü `PYTHONPATH`'e ekleyin. Model ilk çağrıda bir kez yüklenir; sonraki çağrılar laptop
CPU'sunda ~5 ms sürer.

### Girdi ve çıktı
| | Format |
|---|---|
| Girdi | OpenCV **BGR** `numpy` dizisi, şekli `(H, W, 3)`, `uint8` — ya da bir görüntü dosyasının yolu. RGB görüntüler (ör. PIL) önce dönüştürülmeli: `cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)`. |
| Ne verilmeli | Kutu bölmesinin içi (ROI kesiti), **içinde insan olan bir kare asla** (bkz. §7). |
| Çıktı | `{"label": "paper" \| "plastic" \| "metal", "confidence": float, "scores": {label: float}}` |

```python
{"label": "plastic", "confidence": 0.91,
 "scores": {"paper": 0.06, "plastic": 0.91, "metal": 0.03}}
```
`label` her zaman en yüksek skorlu sınıftır ve skorların toplamı 1'dir.
`classify()` **ham** sonucu döndürür: eşik (threshold) yok, `"uncertain"` yok. Kararı backend
verir (ör. metal sensörü vision'ı geçersiz kılar, düşük güven (confidence) → varsayılan kutu).

Kendi ayarlarınız için sınıfı kullanın:
`VisionClassifier(model_path=..., providers=...)`, ardından `.classify(image)`.

## 2. Canlı pipeline (kamerayı vision yönetir)

Tek tek görüntülerde `classify()` çağırmak yerine vision tüm akışı çalıştırabilir: kamerayı
izler, eşya hareketsiz kalana kadar bekler, yüz içeren kareleri atar, eşyayı sınıflandırır ve
her eşya için bir sonuç gönderir. Bu, `docs/backend_contract.md` içindeki sözleşmedir.

Aynı Python süreci:
```python
from smartbin_vision import build_pipeline, CallbackSink

def on_result(r):            # r bir ClassificationResult
    print(r.label, r.confidence)

build_pipeline(sink=CallbackSink(on_result)).run()
```
Ayrı program: `smartbin run --tcp --port 5055` her eşya için bir JSON satırı gönderir:
```json
{"item_id": 7, "label": "plastic", "confidence": 0.91,
 "probs": {"paper": 0.06, "plastic": 0.91, "metal": 0.03},
 "retakes": 0, "latency_ms": 180, "model_version": "mobilenet_v3_large-20261203-1410",
 "timestamp": "2026-12-03T11:10:42.120+00:00"}
```
Burada tekrar çekimlerden (retake) sonra güven eşiğin altında kalırsa `label` = `"uncertain"`
olur; backend o zaman metal sensörüne / varsayılan kurala güvenir. `scripts/fake_backend.py`
bu mesajları gerçek backend olmadan alır ve kontrol eder.

## 3. Geliştirme için kurulum

### macOS
```bash
bash scripts/setup_mac.sh          # çekirdek + testler + tahmin (inference)
bash scripts/setup_mac.sh train    # + eğitim kütüphaneleri
source .venv/bin/activate
```

### Windows (PowerShell)
```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup_windows.ps1          # çekirdek
powershell -ExecutionPolicy Bypass -File scripts\setup_windows.ps1 -Train   # + eğitim
.\.venv\Scripts\Activate.ps1
```
İki script de önce neyin kurulu olduğunu kontrol eder, `.venv` yoksa oluşturur, sadece
istenen ekleri kurar, sonra testleri ve `smartbin doctor`'ı çalıştırır.

### Bağımlılık dosyaları
| Dosya / ek | İçerik | Kimin işine yarar |
|---|---|---|
| `requirements.txt` | numpy, opencv-python 4.x, PyYAML, onnxruntime (test edilmiş tam sürümler) | kutuyu çalıştıran herkes |
| `requirements-train.txt` | + torch, torchvision, scikit-learn, matplotlib, onnx, pytest, ruff, pyright | modeli eğiten kişi |
| `pyproject.toml` ekleri `infer`, `train`, `dev` | aynıları, sürüm aralığı olarak (`pip install -e ".[dev,infer,train]"`) | geliştirme, `smartbin` komutu |

## 4. Komutlar (iki işletim sisteminde aynı)

**Bu klasörün içinde** çalıştırın (takım reposunda `cd computer_vision`): `models/` ve `configs/` gibi
yollar o anki klasörden bulunur.

| Komut | Ne yapar |
|---|---|
| `smartbin doctor` | Python, kütüphaneler, torch cihazı (CUDA / MPS / CPU), yüz koruması, model kontrolü |
| `smartbin cameras` | çalışan kamera indekslerini listeler (USB webcam genelde 1) |
| `smartbin preview` | ROI kutusu ve gizlilik durumuyla canlı görüntü; fareyle sürükleyerek (ya da `i`/`j`/`k`/`l` taşı, `+`/`-` boyut) yeni ROI ayarlanır, `s` onu `configs/local.yaml` dosyasına kaydeder, `r` geri alır; boş zemini kendisi öğrenir (`b` yeniden öğretir) ve her eşyayı otomatik işaretler (sarı ITEM kutusu), modelin canlı etiketiyle |
| `smartbin roi X Y W H` | ROI'yi terminalden ayarlar (görüntünün oranları; `preview`'daki ızgara bu sayıları gösterir); tek başına `smartbin roi` mevcut ROI'yi yazar |
| `smartbin roi --auto` | kutu **boşken** ve LED açıkken düz zemini bulur ve ROI olarak kaydeder (`--dry-run` sadece yazar); bkz. `docs/roi_setup.md` |
| `smartbin capture` | veri seti (dataset) fotoğrafı toplama: `b` boş tabanı öğren, `p` paper, `l` plastic, `m` metal, `o` other, `n` sonraki eşya |
| `smartbin prepare <klasörler>` | train/val/test listesi (manifest), tekrarlar atılır, eşyaya göre bölünür |
| `smartbin train` | transfer learning (varsayılan MobileNetV3-Large) |
| `smartbin evaluate` | doğruluk (accuracy), sınıf bazında rapor, karışıklık matrisi (confusion matrix), hata listesi |
| `smartbin export` | ONNX model + metadata, PyTorch ile karşılaştırılarak kontrol edilir |
| `smartbin livetest --items 20` | kutuda canlı test: her sonuçtan sonra doğru sınıfa basılır (`p`/`l`/`m`, `x` atla); doğruluk, `uncertain` oranı, gecikme ve geçme kriterlerini yazar; satırlar `runtime/livetest/*.csv` içinde (görüntü yok) |
| `smartbin livetest --resume` / `--report` | yarıda kalan teste `--items` toplamına kadar devam / kamera olmadan tüm test dosyalarının tek raporu |
| `smartbin purge` | tüm runtime görüntülerini hemen siler (`--results` ile `results.jsonl` da silinir); veri setine dokunmaz |
| `smartbin promote <klasör>` | eğitilip export edilmiş modeli canlıya alır; eski canlı model `models/<sürümü>/` klasörüne taşınır (aynı yolla geri dönülür) |
| `smartbin classify <fotoğraflar>` | sabit fotoğrafları etiketler, kamera gerekmez; sınıf klasörleri varsa sınıf bazında doğruluğu ve hangi eşyaların (capture eşya numarası ya da eşya klasörü) yanlış bilindiğini gösterir |
| `smartbin run` | canlı ayrıştırma; `--show` pencere, `--folder imgs/` fotoğrafları oynatır, `--tcp` backend'e gönderir |

`python -m smartbin_vision <komut>` da çalışır.

## 5. Veri toplama, eğitim, değerlendirme
```bash
smartbin cameras
smartbin preview --camera 1
smartbin capture --camera 1
smartbin prepare data/external/trashnet/dataset-resized data/external/realwaste/realwaste-main/RealWaste data/external/drinking_waste/DrinkingWaste data/external/taco/TACO data/own_dataset data/raw/own
smartbin train --epochs 25 --out models/exp_new
smartbin evaluate --checkpoint models/exp_new/classifier.pt --source own
smartbin export --checkpoint models/exp_new/classifier.pt --out models/exp_new/classifier.onnx
smartbin promote models/exp_new
smartbin run --camera 1 --show
```
- `preview`: ROI'yi (fare ya da `i`/`j`/`k`/`l`, `+`/`-`) sadece bölme tabanını kapsayacak şekilde ayarlayın, `s` ile kaydedin.
- `capture`: kutu **boşken** başlayın ve `b`'ye basın (tabanı öğrenir). Her fotoğraf, canlı
  pipeline'ın sınıflandırdığı eşya kesitinin aynısıdır (sarı kutu, üstünde modelin canlı etiketi);
  tabanda eşya yoksa kaydedilmez.
  Fotoğraflar kutunun içinde, LED açıkken; her yeni eşyadan önce `n`;
  `data/raw/own/<sınıf>/` içine kaydedilir. Sınıf başına 60+ fotoğraf hedefleyin.
- `evaluate`: sonuçlar `models/eval/` içinde (`report.json`, `confusion_matrix.png`, `mistakes.csv`).
- Veri setleri: TrashNet (MIT), RealWaste (CC BY-NC-SA 4.0) ve Drinking Waste (CC0; Dataset Ninja
  arşivini indirip `data/external/drinking_waste/raw` içine açın, sonra
  `python -I scripts/import_drinking_waste.py data/external/drinking_waste/raw --out data/external/drinking_waste/DrinkingWaste`)
  ve TACO (CC BY 4.0, ODbL etiketli fotoğraflar alınmaz; `scripts/import_taco.py`, açıklaması
  dosyanın başında) `data/external/` içinde (git dışı, takım Drive'ı). Kendi nesne fotoğraflarımız: `data/own_dataset/`
  (git'te: kontrol edilmiş telefon fotoğrafları, her nesne ayrı klasörde, kişi yok, EXIF silinmiş -
  README'sine bakın); kutu çekimleri `data/raw/own/` içinde (git dışı).

## 6. Ayarlar
Varsayılanlar paketin içinde gelir (`src/smartbin_vision/default.yaml`).
`configs/local.example.yaml` dosyasını `configs/local.yaml` olarak kopyalayın ve sadece kendi
bilgisayarınızda farklı olanı değiştirin (kamera indeksi, ROI). `local.yaml` git'e girmez.
`classify()` model yolunu ve ONNX provider'larını aynı dosyalardan okur.

## 7. Gizlilik (KVKK, 6698 sayılı Kanun)
Modül kişisel veri işlememelidir:
- Kamera sadece kutu bölmesinin içine bakar. ROI dışındaki her şey ilk adımda kesilip atılır.
- Yüz koruması (YuNet): bir yüzün ROI'ye ulaştığı kare atılır — asla sınıflandırılmaz, asla
  saklanmaz. `capture` sadece ROI içindeki eşya kesitini kaydeder ve yüz içeren kareleri reddeder.
- Ses yok, video kaydı yok, bulut API'si yok. Sonuçlar görüntü içermez.
- Çalışma zamanı görüntüleri `retention_days` (varsayılan 30) gün sonra silinir; `smartbin purge`
  hepsini hemen siler (eller veya oda göründüğü her testten sonra yapın).
- `classify()`'ın kendi yüz koruması yoktur: ona sadece bölme görüntüsü verin.

Ayrıntılar ve lisanslar: `docs/privacy.md`.

## 8. Klasör yapısı
```
computer_vision/         (bu repo)
├── classifier.py        takım reposu için classify() giriş noktası
├── __init__.py          klasörü `computer_vision` olarak import edilebilir yapar
├── requirements.txt     çalışma zamanı bağımlılıkları (sabit sürümler)
├── requirements-train.txt
├── src/smartbin_vision/
│   ├── default.yaml     paket varsayılanları (tüm eşik / zamanlamalar burada)
│   ├── config.py        katmanlı ayarlar: default.yaml → configs/local.yaml → --config
│   ├── types.py         ClassificationResult (backend'e giden JSON)
│   ├── platform.py      Windows / macOS farkları (kamera arka ucu, torch cihazı)
│   ├── io_utils.py      ASCII olmayan yollarla güvenli görüntü okuma/yazma (Windows)
│   ├── camera.py        OpenCVCamera, FolderCamera, list_cameras
│   ├── privacy.py       ROI kesimi, yüz koruması (KVKK), ROI çizme / tuşlar
│   ├── trigger.py       eşya var → hareketsiz → bir kez tetikle; eşya kutusu; erken karar
│   ├── preprocess.py    eğitim ve tahminde ortak
│   ├── classifier.py    ONNX Runtime sınıflandırıcı, eşikler, TTA, canlı etiket
│   ├── pipeline.py      tüm akış: yüz koruması → tetik → sınıflandır → tekrar → çıkış
│   ├── output.py        Callback / TCP / stdout çıkışları
│   ├── storage.py       results.jsonl, görüntüler, saklama süresi, silme
│   ├── viewer.py        OpenCV pencereleri: preview, run --show, livetest soruları
│   ├── capture.py       veri toplama aracı
│   ├── batch.py         `smartbin classify`: fotoğraflar, hatalı eşyalar
│   ├── livetest.py      canlı test CSV + rapor
│   ├── promote.py       eğitilen modeli canlıya al, eskisini sakla
│   ├── cli.py           `smartbin` komutu (ince: argümanları okur, modülleri çağırır)
│   ├── assets/          YuNet yüz modeli (MIT)
│   └── training/        prepare, data, models, train, evaluate, export
├── configs/             local.example.yaml (local.yaml olarak kopyalanır, git dışı)
├── scripts/             setup_mac.sh, setup_windows.ps1, fake_backend.py,
│                        import_drinking_waste.py, import_taco.py
├── tests/               pytest, donanımsız: her modül için bir test_<modül>.py
├── docs/                backend_contract, privacy, webcam, roi_setup, compute_platform,
│                        test_plan_vision, progress_report_vision, handover
├── data/own_dataset/   kendi nesne fotoğraflarımız (git'te, README'sine bakın)
├── data/  models/  runtime/   (diğer içerikler git dışı)
└── .github/workflows/ci.yml   Windows + macOS, Python 3.11 / 3.12 testleri
```

## 9. Kurallar
- Eşikler ve yollar YAML'da durur, koda sabit yazılmaz.
- Alt sistemden görüntü ve kişisel veri çıkmaz — bkz. `docs/privacy.md`.
- Her modülün testi vardır; tüm pipeline donanımsız çalışır (`FolderCamera`).
- Eğitim, çalışma anındaki **aynı ROI ve ışıkla kutunun içinde çekilmiş** fotoğraflarla yapılır.
- Kalite kontrolü: `ruff format`, `ruff check src tests classifier.py __init__.py`,
  `pyright src tests classifier.py __init__.py`, `pytest -q`.
