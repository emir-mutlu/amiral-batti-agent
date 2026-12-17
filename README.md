# Amiral Battı: Olasılıksal Çıkarım ve Pekiştirmeli Öğrenme Tabanlı Gemi Bulma Ajanları

*Yapay Zekâ dersi projesi · Grup 2 · Emir Mutlu, Toprak Gürsoy, Furkan Aydın, Recep Eray Genç, Bertuğ Has*

> **Bu depo hakkında:** Beş kişilik bir takım projesidir. Bu depo, takım deposunun
> ([toprak426/amiral-batti-agent](https://github.com/toprak426/amiral-batti-agent)) tüm commit geçmişiyle
> birlikte kişisel kopyasıdır. Görev dağılımı [Ekip ve görevler](#ekip-ve-görevler) bölümündedir.
>
> **Katkım (Emir Mutlu):** CSP modeli, geri izlemeli çözücü ve MRV sezgisi, Monte Carlo örnekleyici,
> tam sayım ile örneklemenin karşılaştırılması ve örnek sayısı deneyi, DataGenetics karşılaştırması,
> arama kuralı denemeleri.

**Canlı Demo:** https://amiral-batti-agent.streamlit.app

Amaç, gizli filoyu mümkün olduğunca az atışla batırmak. Ajanlar 6×6, 8×8 ve 10×10 tahtalarda aynı oyun
kurallarıyla çalışır. Açık gözlem atış sonuçlarını ve batan gemileri içerir. Oracle, ilk isabette geminin
tamamı açıklanan ayrıcalıklı bir deney referansıdır. Matematiksel optimum bilinmiyor.

| Yöntem | Atış kararı |
|---|---|
| Rastgele ve Hunt-target | Yasal rastgele seçim, isabet sonrası arama, dama deseni ve batan gemi varyantları. |
| DataGenetics | Gemileri ayrı sayarak kalan yerleşimlerden hücre yoğunluğu çıkarır. |
| Klasik CSP | Gözleme uyan yerleşimleri tam sayım veya Monte Carlo ile değerlendirir. Gerekirse yaklaşık yoğunluk kullanır. |
| Masked DQN | Açık gözlemden yasal atışların beklenen toplam ödülünü öğrenir. |
| CSP + Masked DQN | Aynı girdiye hücre başına bir CSP özelliği ekler ve atışı maskelenmiş Q değerleriyle seçer. |

Normal modelin giriş genişliği `4N² + N`, hibrit modelinki `5N² + N`, her iki modelin çıkışı `N²`.
Ödül yasal atış başına −1. Eğitim experience replay, Adam, hedef ağ ve maskelenmiş Bellman hedefi kullanır.
Validation ve demo açgözlü seçimle çalışır. Phase 11 testinde ağırlıklar sabittir. Öğrenen ajanlar Streamlit’te
seçilebilir. [Normal DQN deneyleri](reports/rl/README.md) · [Hibrit DQN deneyleri](reports/rl/hybrid/README.md)

## Hızlı başlangıç

```bash
python -m venv .venv
.venv\Scripts\activate                 # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

python -m pytest                       # klasik ve varsa RL testleri
streamlit run app/streamlit_app.py     # demo: canlı oyun, ajana karşı, ajan yarışı, kayıt izleme, sonuçlar
```

Komut satırı:

```bash
python -m amiral_batti play --config 10x10 --agent probabilistic --board-seed 7 --steps
python -m amiral_batti play --config 10x10 --agent oracle --board-seed 7 --steps
python -m amiral_batti csp --config 6x6 --hit D4 --miss C4 D3            # CSP + olasılık haritası
python -m amiral_batti match --config 10x10 --a probabilistic --b hunt_target_plus --seed 3
python -m amiral_batti replay results/sample_games/10x10_probabilistic_oyun0000.json --all
```

Deneyler ve grafikler (çok çekirdekli makinede paralel çalışır):

```bash
python experiments/run_main_experiment.py      # ANA DENEY: 6 ajan x 3 tahta x 1.000 oyun -> results/main_*
python experiments/plot_main_results.py        # results/figures/ana_*.png
python experiments/analyze_hard_boards.py      # en çok zorlanılan tahtalar -> results/hard_boards.md
python experiments/sample_size_study.py        # Monte Carlo örnek sayısının etkisi
python experiments/compare_exact_vs_sampling.py  # 6x6'da Monte Carlo ile tam sayımın karşılaştırması
python experiments/compare_samplers.py         # Monte Carlo örnekleyicisi: eski ve yeni yöntem
python experiments/datagenetics_comparison.py  # DataGenetics olasılık yoğunluğu ile aynı ortamda
python experiments/search_rule_trials.py       # açgözlü kurala denenen iyileştirmeler (benimsenmedi)
python experiments/adversarial_experiment.py   # ek deney: zor rakip -> results/adversarial_*
python experiments/plot_game_walkthrough.py    # bir oyun adım adım -> results/game_walkthrough.md
python experiments/solver_timing.py            # çözücünün tahta boyutuna göre süresi
python experiments/run_baselines.py            # baseline'lar (6.–8. hafta)
python experiments/count_layouts.py            # tutarlı yerleşim sayıları
python tools/build_report.py                   # final raporunun PDF'i (pandoc + Chromium gerekir)
```

## Sonuçlar

### Klasik ana deney

Ana deney: oyunu bitirmek için ortalama atış (1.000 oyun, bütün ajanlar aynı tahtalarda; düşük daha iyi):

| Tahta | Rastgele | Hunt-target (klasik) | + dama deseni | + dama + batan gemi | **Olasılıksal ajan** | Oracle (referans) |
|---|---:|---:|---:|---:|---:|---:|
| 6×6 (3, 2, 2) | 32,3 | 24,0 | 22,2 | 20,2 | **18,0** | 16,5 |
| 8×8 (4, 3, 3, 2) | 60,0 | 42,2 | 39,7 | 35,5 | **29,1** | 27,4 |
| 10×10 (5, 4, 3, 3, 2) | 95,3 | 66,2 | 60,5 | 53,7 | **45,0** | 42,5 |

- Olasılıksal ajan en güçlü baseline'dan 6×6'da %10,8, 8×8'de %18,1, 10×10'da %16,2 daha az atış
  yapıyor; en güçlü baseline ile oracle arasındaki farkın %60 / %79 / %78'ini kapatıyor.
- Maçlarda (iki ajan ayrı tahtalarda sırayla, rövanşlı) en güçlü baseline'ı %65 / %78 / %75 oranında yeniyor.
- 10×10'da rastgele ajanın medyanı 97; DataGenetics analiziyle aynı. Boş tahtada tutarlı yerleşim
  sayısı 6×6'da 56.824, 8×8'de 19.999.324, 10×10'da ≈ 15 milyar; bu yüzden büyük tahtada Monte Carlo.
- DataGenetics'in olasılık yoğunluğu yöntemi (gemiler ayrı sayılır) aynı tahtalarda oynatıldığında atış
  sayısı ajanımızla neredeyse aynı: 10×10'da 44,87'ye karşı 44,92, yalnızca 8×8'de ajanımız 0,3 atış
  iyi. Ajanımızın farkı olasılıkların doğruluğunda ([docs/04 §7](docs/04_olasilik_yontemi.md)).
- **Zor rakip** (gemiler ajanın boş tahtada en az olası bulduğu kenar hücrelerine yerleştirilir): ajanın
  "her yerleşim eşit olası" varsayımı bozulunca olasılıksal ajan ~4,5 atış kötüleşiyor, baseline
  etkilenmiyor. Ajanın en güçlü baseline'a üstünlüğü 10×10'da 8,7'den 3,8 atışa iniyor, 6×6'da tersine
  dönüyor ([results/adversarial_summary.md](results/adversarial_summary.md), final raporu §8.4).

Ayrıntı: [final raporu](docs/09_final_rapor.md) · [docs/08_ana_deney_sonuclari.md](docs/08_ana_deney_sonuclari.md) ·
tablolar: [results/main_summary.md](results/main_summary.md)

![Ortalama atış](results/figures/ana_ortalama_atis.png)

### Eğitilmiş DQN ve klasik ajanlar · bağımsız test

Seed 14226 ile her boyutta 1.000 uniform tahta çekilişi yapıldı. Ajanlar aynı boyutta aynı tahtaları oynadı.
Toplam 29.000 oyun kaydedildi. Daha az atış daha iyidir.

| Ajan | 6×6 | 8×8 | 10×10 |
|---|---:|---:|---:|
| Olasılıksal ajan | 17,95 | 29,70 | 44,35 |
| DataGenetics | 18,07 | 29,61 | 44,95 |
| CSP + Masked DQN | 20,11 | 36,49 | 55,41 |
| Hunt-target Plus | 20,29 | 35,00 | 54,44 |
| Masked DQN | 20,39 | 38,62 | 67,43 |
| Hunt-target + dama | 22,29 | 39,27 | 61,26 |
| Hunt-target | 24,10 | 42,53 | 66,66 |
| Rastgele | 32,36 | 59,98 | 95,21 |

Oracle referans ortalamaları 16,46 / 27,29 / 42,62. 10×10’da hibrit, yayımlanmış normal DQN’e göre
%17,83, eşleşen eğitim seed’i 2026 karşılaştırmasında %14,37 daha az atış yaptı. Klasik CSP her üç boyutta daha
düşük ortalamaya ulaştı. [Tam metrikler, dağılımlar ve eşleştirilmiş farklar](reports/rl/evaluation/README.md)

![Bağımsız testte ortalama atışlar](reports/rl/evaluation/means.png)

Normal DQN üç eğitim seed’i, hibrit tek eğitim seed’iyle değerlendirildi. Validation seed’i 9126 olan 100
tahta model seçiminde kullanıldı. Test bu seçimden sonra çalıştı. Farklı seed’ler aynı fiziksel yerleşimi
üretebilir. 6×6’da 430 kayıtlı eğitim eşleşmesi, 3 validation eşleşmesi ve 7 test içi tekrar bulundu. Tarama
mevcut tarihsel kayıtlarla sınırlı. RL ajanları zor rakip dağılımında değerlendirilmedi.

### Validation sonuçları

Yayımlanan checkpoint’lerin seed 9126 ile üretilen 100 validation tahtasındaki ortalama atış sayısı.

| Tahta | Masked DQN | CSP + Masked DQN |
|---|---:|---:|
| 6×6 | 19,39 | 19,89 |
| 8×8 | 37,02 | 35,36 |
| 10×10 | 65,30 | 53,45 |

### Eğitimde seçilen ayarlar

| Tahta | Gizli katmanlar | Learning rate | Epsilon decay (adım) | Eğitim bütçesi |
|---|---:|---:|---:|---:|
| 6×6 | 64 / 64 | 0,0005 | 20.000 | 240.000 |
| 8×8 | 128 / 128 | 0,00025 | 20.000 | 960.000 |
| 10×10 | 256 / 256 | 0,0001 | 80.000 | 960.000 |

6×6 taraması learning rate ve batch size ile başladı. Ardından replay kapasitesi, eğitim sıklığı ve hedef ağ
eşitleme aralığı denendi. Seçili modeller batch 64 ve replay 20.000 kullanır. Warm-up 512 geçiş, optimizer güncellemesi 4 ortam adımında bir, hedef ağ eşitlemesi 500 optimizer adımında bir yapılır. 8×8 ve 10×10 deneyleri
ağ genişliği ve öğrenme hızını yeniden ölçtü. 10×10’da daha uzun keşif süresi seed 2026 validation
sonucunu iyileştirdi. Model seçimi tamamlanma oranını, ardından daha düşük ortalama atışı önceliklendirir.
[6×6 tuning](reports/rl/README.md) · [8×8 raporu](reports/rl/8x8/README.md) · [10×10 raporu](reports/rl/10x10/README.md)

## Geliştirme ortamı ve deneyleri çalıştırma

VS Code **Dev Containers: Reopen in Container** ile `Amiral Battı (CPU)` profilini seç. NVIDIA erişimi
yapılandırılmış Docker Desktop/WSL2 ortamında `Amiral Battı (GPU)` profili açık CUDA erişimi ve CUDA PyTorch
wheel’i kullanır. Her iki profil aynı [Dockerfile](.devcontainer/Dockerfile) ile `/opt/venv` oluşturur ve
8501’i yönlendirir. WSL2’deki kaynak dizini bind mount ile container’a bağlanır. Dockerfile belge dışa aktarımı için Writer ve Impress paketlerini içerir. Dockerfile değiştiğinde
**Dev Containers: Rebuild Container** komutuyla seçili profili yeniden oluştur.

CPU Dev Container içinde çalıştır ve Windows tarayıcısında `http://localhost:8501` adresini aç.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m streamlit run app/streamlit_app.py --server.address 0.0.0.0 --server.port 8501
```

Canlı Oyun, Ajana Karşı ve Ajan Yarışı boyuta uygun final ağırlıklarını CPU’da yükler. Model cache’i
ağırlıkları yeniden kullanır. Oyun durumu tarayıcı oturumuna aittir. Klasik ajanlar Torch olmadan çalışır.
Canlı oyunda bir atıştan sonra Q ve hibrit modelin CSP haritasını açabilirsin. Kayıt İzleme, eski örnekleri,
JSON dosyalarını ve oturumdaki son tamamlanan oyunu destekler.

Hazır modeller [Masked DQN](models/masked_dqn) ve [CSP + Masked DQN](models/hybrid_dqn) dizinlerinde boyuta
göre yer alır. Her klasörde `final-best.pt` ve SHA-256 içeren `manifest.json` bulunur. Yayımlanmış sonuçları
incelemek için eğitime gerek yoktur.

Aşağıdaki komut yeni bir 6×6 eğitim çalıştırır. Hibrit eğitim için `--encoder observation-csp-v1` seç.
Adım tabanlı validation aralığını yeniden üretmek için `experiments.tune_dqn` komutundaki
`--validation-every-steps` seçeneğini kullan. Ayrıntılı son konfigürasyonlar manifestlerdedir.

```bash
python -m experiments.train_dqn --board-size 6x6 --device cpu --threads 4 \
  --encoder observation-v1 --seed 2026 --eval-seed 9126 --eval-episodes 100 \
  --learning-rate 0.0005 --hidden-sizes 64 64 --batch-size 64 --replay-capacity 20000 \
  --replay-warmup 512 --train-every 4 --target-sync-interval 500 --gamma 1 \
  --epsilon-start 1 --epsilon-end 0.05 --epsilon-decay-steps 20000 \
  --episodes 240000 --max-env-steps 240000 --output-dir artifacts/rl
```

Yayımlanan bağımsız testin kaynak revizyonu `27a6c3f` olarak kaydedildi. İncelenen Windows kopyasının kaynak SHA-256 özeti, arşiv protokolündeki değerle eşleşmedi. Aşağıdaki komutlar mevcut kaynakla yeni bir protokol oluşturur. Yeni değerlendirme için henüz oluşturulmamış bir dizin yolu kullan. `prepare` güncel kaynak özeti ve manifesti sabitler, `evaluate` bunları doğrular ve eksik parçaları
çalıştırır. Arşivle karşılaştırırken Python/PyTorch sürümü, seed ve model hash’lerini kontrol et. Geçmiş
yerleşim eşleşmeleri erişilebilen yerel eğitim günlüklerine bağlıdır.

```bash
run=artifacts/rl/phase11/reproduction
python -m experiments.compare_rl_agents prepare --configs 6x6 8x8 10x10 \
  --games 1000 --test-seed 14226 --placement uniform --output-dir "$run"
python -m experiments.compare_rl_agents evaluate --run-dir "$run" --device cpu \
  --workers 8 --torch-threads 1 --chunk-size 2
python -m experiments.compare_rl_agents report --run-dir "$run" \
  --output-dir artifacts/rl/phase11/reproduction-report
```

6×6 eğitim benchmark’ında CPU 1.543,27, CUDA 587,87 ortam adımı/sn medyan hız verdi. Bu ölçüm dört CPU
thread, 1.000 warm-up adımı ve üç 8.000 adımlık tekrara dayanır. Çalışma yükünün büyük bölümü CPU’da kalır.
Hibrit modelin CSP hesabı eğitim maliyetini artırır. [CPU/CUDA benchmark](reports/rl/benchmark/comparison.csv)
· [Hibrit eğitim süreleri](reports/rl/hybrid/README.md#method-and-computational-cost)

580 oyunluk geliştirme pilotunda 1, 2, 4 ve 8 worker sırasıyla 115,42, 61,60, 33,96 ve 27,39 saniyede aynı skorları verdi. Sekiz worker ile yaklaşık 4,21 kat hızlanma ölçüldü. Runner tamamlanan parçaları saklar ve aynı ayarlarla eksik parçalardan devam edebilir.

CPU regresyon kaydında 400 test geçti, 3 CUDA testi atlandı ve klasik multiprocessing yolundan 4 fork
uyarısı geldi. Son replay ve arayüz değişikliklerinden sonra 35 Streamlit testi geçti. Altı final checkpoint
CPU smoke oyunlarını tamamladı. Windows tarayıcı kontrolü ekip tarafından tamamlandı.

## Klasör yapısı

```
amiral_batti/        Python paketi (klasik motor ve RL)
  board.py config.py observation.py game.py generator.py
  agents/            ortak ajan arayüzü; rastgele, hunt-target, olasılıksal ajan, oracle
  rl/                encoder, DQN ağları, replay, eğitim ve checkpoint
  csp/               CSP modeli ve geri izlemeli çözücü
  sampling.py        tutarlı yerleşimlerden düzgün Monte Carlo örnekleme
  probability.py     hücre olasılıkları
  match.py           iki ajanın sırayla yarıştığı maç modu
  recording.py       oyun kaydı ve tekrar oynatma
  experiment.py      deney altyapısı (paralel), metrikler
  cli.py             python -m amiral_batti ...
app/                 Streamlit demo arayüzü
  streamlit_app.py   giriş noktası: tema, yan menü, sayfa gezintisi
  ui/                tema, SVG tahta çizici, ortak bileşenler, oturum durumu
  views/             sayfalar: canlı oyun, ajana karşı, ajan yarışı, kayıt izleme, sonuçlar, hakkında
experiments/         deney ve grafik betikleri
tools/               final raporunun PDF'ini derleyen betik ve stil dosyası
results/             deney çıktıları, grafikler, örnek oyun kayıtları
reports/rl/          eğitim, benchmark ve bağımsız test raporları
models/              yayımlanan ağırlıklar ve SHA-256 manifestleri
tests/               pytest testleri
docs/                proje belgeleri
```

## Belgeler

| Belge | İçerik |
|---|---|
| [00 İlerleme özeti](docs/00_ilerleme_ozeti.md) | Görev → çıktı eşlemesi, öne çıkan sonuçlar, sunum akışı |
| [01 İlgili çalışmalar](docs/01_ilgili_calismalar.md) | Stanford Go, Trip Planner, DataGenetics |
| [02 PEAS ve ortam](docs/02_peas_ve_ortam.md) | PEAS, ortam özellikleri, varsayımlar |
| [03 CSP modeli](docs/03_csp_modeli.md) | Kısıtlar, model, örnek, geri izlemeli çözücü |
| [04 Olasılık yöntemi](docs/04_olasilik_yontemi.md) | Olasılık tanımı, Monte Carlo, elle hesaplanan örnekler, olasılıksal ajan |
| [05 Değerlendirme](docs/05_degerlendirme_metrikleri.md) | Deney protokolü ve metrikler |
| [06 Rapor taslağı](docs/06_rapor_taslagi.md) | 9. hafta taslağı (final sürümü: 09) |
| [07 Mimari ve kullanım](docs/07_mimari_ve_kullanim.md) | Modüller, ajan arayüzü, kayıt formatı, demo |
| [08 Ana deney sonuçları](docs/08_ana_deney_sonuclari.md) | 6 ajan x 3 tahta x 1.000 oyun, oracle'a uzaklık, kazanma oranları, zor tahtalar, zor rakip |
| [09 Klasik yöntem raporu](docs/09_final_rapor.md) | Yöntem, adım adım oyun, sonuçlar, hata analizi, etik, ekler ([PDF](Amiral_Batti_Ajani_Final_Rapor.pdf)) |

## Sunum ve öneri belgeleri

| Dosya | İçerik |
|---|---|
| [Amiral_Batti_Ajani_Proje_Onerisi.pdf](Amiral_Batti_Ajani_Proje_Onerisi.pdf) | Proje önerisi |
| [Amiral_Batti_Agenti_Tek_Sayfa.pdf](Amiral_Batti_Agenti_Tek_Sayfa.pdf) | Tek sayfalık özet |
| [Amiral_Batti_Ajani_Ara_Sunum_v2.pdf](Amiral_Batti_Ajani_Ara_Sunum_v2.pdf) | Ara sunum |
| [Amiral_Batti_Ajani_Final_Rapor.pdf](Amiral_Batti_Ajani_Final_Rapor.pdf) | Klasik yöntem raporu (`python tools/build_report.py` ile `docs/09_final_rapor.md`'den) |

## Ekip ve görevler

| Üye | Çalışmalar |
|---|---|
| Emir Mutlu | CSP modeli, geri izlemeli çözücü, MRV, Monte Carlo örnekleyici, DataGenetics karşılaştırması. |
| Toprak Gürsoy | Python oyun ortamı, ajan arayüzü, oyun kayıtları, klasik Streamlit demosu. |
| Furkan Aydın | Hücre olasılıkları, olasılıksal ajan, Monte Carlo entegrasyonu ve örnekleme deneyleri. |
| Recep Eray Genç | Uniform tahta, baseline ajanları, maç modu, klasik ana deney ve sonuç yorumu. |
| Bertuğ Has | İlgili çalışmalar, PEAS, Oracle ve klasik sonuç analizi. RL ortamı, Masked DQN ve hibrit DQN, eğitim, tuning, container ortamı, benchmark, paralel held-out değerlendirme, deney raporları, Streamlit RL entegrasyonu ve testler. |

## Kaynaklar

1. Stanford CS221 örnek projeleri: github.com/stanford-cs221/sample-projects
2. S. Benjamin, C. Jevning, *Go*, CS221 final raporu, 2013.
3. *Trip Planner Final Report*, CS221, 2013.
4. N. Berry, "Battleship", DataGenetics, 2011.
5. S. Russell, P. Norvig, *Artificial Intelligence: A Modern Approach*, 4. baskı, 2020.

6. C. J. C. H. Watkins ve P. Dayan, [Q-learning](https://doi.org/10.1007/BF00992698), 1992.
7. V. Mnih ve ark., [Human-level control through deep reinforcement learning](https://www.nature.com/articles/nature14236), 2015.
8. D. P. Kingma ve J. Ba, [Adam: A Method for Stochastic Optimization](https://arxiv.org/abs/1412.6980), 2015.
